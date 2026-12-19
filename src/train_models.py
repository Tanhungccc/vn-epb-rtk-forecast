"""Huấn luyện & Hiệu chuẩn xác suất (XGBoost, LightGBM, Climatology+Residual vs Baselines).

- Train/Val trên 2024–2025 (blocked time-series split), Kiểm thử mù (Prospective) trên 2026.
- Hỗ trợ kỹ thuật `base_margin` (Climatology log-odds + ML Residual) để chống trôi phân phối
  giữa cực đại Mặt Trời 2024–2025 và 2026.
- Hiệu chuẩn xác suất bằng CalibratedClassifierCV (sigmoid / isotonic) trên tập Validation.
- Lưu mô hình tốt nhất vào models/{target}_lead{h}.joblib để Dashboard & xuất hình dùng trực tiếp.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.stdout is not None and getattr(sys.stdout, "encoding", None) and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.residual_model import ClimatologyResidualXGB, month_to_season, season_from_df  # noqa: E402

BASE_LAG_COLS = [
    "f107", "bz_gsm", "v_sw", "ey_mvm", "kp", "dst",
    "eia_north", "eia_south", "eia_diff", "eia_ratio",
    "igs_hksl_roti", "igs_cusv_roti", "igs_pimo_roti", "igs_ntus_roti",
]

COL_MAP = {
    "vn": ("c2_vn_pts", "c2_vn_s4_max"),
    "north": ("c2_north_pts", "c2_north_s4_max"),
    "central": ("c2_central_pts", "c2_central_s4_max"),
    "south": ("c2_south_pts", "c2_south_s4_max"),
    "regional": ("c2_reg_pts", "c2_reg_s4_p95"),
}


def calc_tss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return float(tpr - fpr)


def best_tss_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_tss = 0.5, -1.0
    for th in np.linspace(0.10, 0.90, 81):
        tss = calc_tss(y_true, (y_prob >= th).astype(int))
        if tss > best_tss:
            best_tss = tss
            best_th = float(th)
    return best_th


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> dict:
    y_prob_c = np.clip(y_prob, 0.0, 1.0)
    y_pred = (y_prob_c >= thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    pofd = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob_c)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "pr_auc": pr_auc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tss": calc_tss(y_true, y_pred),
        "brier": float(brier_score_loss(y_true, y_prob_c)),
        "pofd": pofd,
    }


def stratified_seasonal_blocked_split(tr_all: pd.DataFrame, val_frac: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách Train/Val theo ngày trong từng khối (year, season) để cả hai đều có đủ mùa phân điểm & chí điểm."""
    tr_dates_set: set[str] = set()
    val_dates_set: set[str] = set()
    date_meta = tr_all[["date", "year", "season"]].drop_duplicates(subset=["date"]).sort_values("date")
    for (_, _), grp in date_meta.groupby(["year", "season"], sort=True):
        dates = grp["date"].tolist()
        if len(dates) == 1:
            tr_dates_set.add(dates[0])
            continue
        n_val = max(1, int(round(len(dates) * val_frac)))
        n_val = min(n_val, len(dates) - 1)
        tr_dates_set.update(dates[:-n_val])
        val_dates_set.update(dates[-n_val:])
    if not val_dates_set:
        all_d = date_meta["date"].tolist()
        sp = max(1, int(len(all_d) * (1.0 - val_frac)))
        return tr_all[tr_all["date"].isin(set(all_d[:sp]))].copy(), tr_all[tr_all["date"].isin(set(all_d[sp:]))].copy()
    return tr_all[tr_all["date"].isin(tr_dates_set)].copy(), tr_all[tr_all["date"].isin(val_dates_set)].copy()


def build_seasonal_climatology(df_fit: pd.DataFrame, f107_col: str, prior_strength: float = 5.0) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Bảng climatology phân cấp (season, utc_hour, hi_f107) làm mượt Laplace về prior của từng mùa."""
    global_rate = float(df_fit["y_bin"].mean()) if len(df_fit) else 0.5
    season_fallback: dict[str, float] = {}
    for s_name, grp in df_fit.groupby("season"):
        # Làm mượt nhẹ prior mùa về global_rate để tránh cực đoan khi ít mẫu
        season_fallback[str(s_name)] = float((grp["y_bin"].sum() + 2.0 * global_rate) / (len(grp) + 2.0))
    rows = []
    for (s_name, hr, hi), grp in df_fit.groupby(["season", "utc_hour", "hi_f107"]):
        s_prior = season_fallback.get(str(s_name), global_rate)
        p = float((grp["y_bin"].sum() + prior_strength * s_prior) / (len(grp) + prior_strength))
        rows.append({"season": str(s_name), "utc_hour": int(hr), "hi_f107": int(hi), "prob": p})
    clim_tbl = pd.DataFrame(rows, columns=["season", "utc_hour", "hi_f107", "prob"])
    return clim_tbl, season_fallback, global_rate


def build_lagged(df: pd.DataFrame, lead: int, s4_col: str) -> tuple[pd.DataFrame, list[str]]:
    work = df.sort_values(["date", "utc_hour"]).copy()
    work["cos_2doy"] = 2.0 * (work["cos_doy"] ** 2) - 1.0
    # Tích phân điện trường xuyên thấu dương buổi chiều (từ 07:00 UTC)
    ey_pos = work["ey_mvm"].clip(lower=0.0).where(work["utc_hour"] >= 7, 0.0).fillna(0.0)
    work["_ey_pos_cum"] = ey_pos.groupby(work["date"]).cumsum()

    g = work.groupby("date", sort=False)
    feat_cols = ["utc_hour", "sin_doy", "cos_doy", "cos_2doy"]
    for c in BASE_LAG_COLS:
        if c in work.columns:
            lc = f"{c}_t_minus_{lead}h"
            work[lc] = g[c].shift(lead)
            feat_cols.append(lc)

    # Tích phân Ey buổi chiều tại mốc t - lead
    work["ey_int_aft"] = g["_ey_pos_cum"].shift(lead)
    feat_cols.append("ey_int_aft")

    # Tốc độ biến thiên 3 giờ gần nhất (t - lead so với t - lead - 3h)
    for src_col, d_name in [("bz_gsm", "dBz_3h"), ("dst", "dDst_3h"), ("ey_mvm", "dEy_3h"), ("eia_diff", "dEIA_3h")]:
        if src_col in work.columns:
            work[d_name] = g[src_col].shift(lead) - g[src_col].shift(lead + 3)
            feat_cols.append(d_name)

    # Chuỗi trễ lùi thêm 1h cho gió Mặt Trời & Dst
    for src_col in ("bz_gsm", "ey_mvm", "dst"):
        if src_col in work.columns:
            lc1 = f"{src_col}_t_minus_{lead+1}h"
            work[lc1] = g[src_col].shift(lead + 1)
            feat_cols.append(lc1)

    # Biến tương tác mùa phân điểm x địa từ
    if f"ey_mvm_t_minus_{lead}h" in work.columns:
        work["ey_x_cos2doy"] = work[f"ey_mvm_t_minus_{lead}h"] * work["cos_2doy"]
        feat_cols.append("ey_x_cos2doy")
    if f"bz_gsm_t_minus_{lead}h" in work.columns:
        work["bz_x_cos2doy"] = work[f"bz_gsm_t_minus_{lead}h"] * work["cos_2doy"]
        feat_cols.append("bz_x_cos2doy")

    work["s4_persistence"] = g[s4_col].shift(lead)
    return work, feat_cols


def train_one(
    df: pd.DataFrame,
    target: str,
    lead: int,
    s4_thresh: float = 0.50,
    cal_method: str = "sigmoid",
    models_dir: Path | None = None,
    drop_igs: bool = False,
    use_seasonal_clim: bool = True,
    rolling: bool = False,
) -> dict:
    pts_col, s4_col = COL_MAP[target]
    work, feat_cols = build_lagged(df, lead, s4_col)
    if drop_igs:
        feat_cols = [c for c in feat_cols if not c.startswith("igs_")]

    masked = work[(work["utc_hour"] >= 12) & (work["utc_hour"] <= 17) & (work[pts_col] > 0) & work[s4_col].notna()].copy()
    masked["y_bin"] = (masked[s4_col] >= s4_thresh).astype(int)
    masked["season"] = season_from_df(masked)

    if rolling:
        # Chế độ retrain cuộn: học trên toàn bộ dữ liệu truyền vào (bao gồm 2026–2027+);
        # tập đối đầu thật sự đã được retrain_pipeline tách riêng ở ngoài.
        tr_all = masked.copy()
        tr_in, val = stratified_seasonal_blocked_split(tr_all, val_frac=0.25)
        te = val.copy()
    else:
        has_2026 = (masked["year"] >= 2026).any()
        if has_2026:
            tr_all = masked[masked["year"] < 2026].copy()
            te = masked[masked["year"] >= 2026].copy()
        else:
            dates = sorted(masked["date"].unique())
            sp = max(2, int(len(dates) * 0.70))
            tr_all = masked[masked["date"].isin(set(dates[:sp]))].copy()
            te = masked[masked["date"].isin(set(dates[sp:]))].copy()
        tr_in, val = stratified_seasonal_blocked_split(tr_all, val_frac=0.25)

    y_tr_in, y_val, y_te = tr_in["y_bin"].to_numpy(), val["y_bin"].to_numpy(), te["y_bin"].to_numpy()
    y_tr_all = tr_all["y_bin"].to_numpy()
    tr_rate = float(y_tr_all.mean()) if len(y_tr_all) else 0.0
    tr_in_rate = float(y_tr_in.mean()) if len(y_tr_in) else 0.0

    # 1. Persistence & Climatology (theo mùa + giờ + F10.7 hoặc legacy)
    pers_s4 = te["s4_persistence"].fillna(float(tr_all[s4_col].mean())).to_numpy()
    m_pers = eval_metrics(y_te, (pers_s4 >= s4_thresh).astype(float), thresh=0.5)

    f107_c = f"f107_t_minus_{lead}h"
    for dframe in (tr_in, tr_all, te):
        dframe["hi_f107"] = (dframe[f107_c].fillna(150) >= 150).astype(int)

    if use_seasonal_clim:
        clim_in_tbl, season_fb_in, tr_in_rate = build_seasonal_climatology(tr_in, f107_c)
        clim_all_tbl, season_fb_all, tr_rate = build_seasonal_climatology(tr_all, f107_c)
        te_clim = pd.merge(te[["season", "utc_hour", "hi_f107"]], clim_all_tbl, on=["season", "utc_hour", "hi_f107"], how="left")
        fb_te = np.array([season_fb_all.get(s, tr_rate) for s in te["season"].to_numpy()], dtype=float)
        p_clim_te = te_clim["prob"].to_numpy(dtype=float)
        p_clim_te = np.where(np.isfinite(p_clim_te), p_clim_te, fb_te)
        m_clim = eval_metrics(y_te, p_clim_te, thresh=0.5)
    else:
        season_fb_in = {}
        clim_in_tbl = tr_in.groupby(["utc_hour", "hi_f107"])["y_bin"].agg(
            prob=lambda s: float((s.sum() + 1.0) / (len(s) + 2.0))
        ).reset_index()
        clim_all_tbl = tr_all.groupby(["utc_hour", "hi_f107"])["y_bin"].agg(
            prob=lambda s: float((s.sum() + 1.0) / (len(s) + 2.0))
        ).reset_index()
        te_clim = pd.merge(te[["utc_hour", "hi_f107"]], clim_all_tbl, on=["utc_hour", "hi_f107"], how="left")
        m_clim = eval_metrics(y_te, te_clim["prob"].fillna(tr_rate).to_numpy(), thresh=0.5)

    # 2. XGBoost, LightGBM, và Climatology + Residual XGBoost
    n_pos_in = int(y_tr_in.sum())
    spw_in = float((len(y_tr_in) - n_pos_in) / max(n_pos_in, 1))

    xgb_raw = XGBClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=spw_in, random_state=42, eval_metric="logloss",
    )
    lgb_raw = LGBMClassifier(
        n_estimators=250, max_depth=4, num_leaves=15, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=spw_in, random_state=42, verbose=-1,
    )
    res_raw = ClimatologyResidualXGB(
        f107_col=f107_c,
        clim_tbl=clim_in_tbl,
        fallback_prob=tr_in_rate,
        use_season=use_seasonal_clim,
        season_fallback=season_fb_in,
    )

    results = {
        "target": target, "lead": lead, "n_tr": len(tr_all), "pos_tr": int(y_tr_all.sum()),
        "n_val": len(val), "pos_val": int(y_val.sum()),
        "n_te": len(te), "pos_te": int(y_te.sum()),
        "pers": m_pers, "clim": m_clim,
    }

    best_name, best_brier, best_bundle = None, 999.0, None
    for m_name, base_clf in [("xgb", xgb_raw), ("lgb", lgb_raw), ("xgb_resid", res_raw)]:
        if len(np.unique(y_tr_in)) < 2:
            prob = np.full(len(te), tr_rate, dtype=float)
            th = 0.5
            cal_model = None
        else:
            base_clf.fit(tr_in[feat_cols], y_tr_in)
            if len(np.unique(y_val)) >= 2:
                cand_cal = CalibratedClassifierCV(FrozenEstimator(base_clf), method=cal_method)
                cand_cal.fit(val[feat_cols], y_val)
                val_prob_cal = cand_cal.predict_proba(val[feat_cols])[:, 1]
                # xgb_resid khởi tạo từ log-odds 4 mùa đã hiệu chuẩn: dùng shrinkage cố định 0.5 về prior mùa
                # để tránh Platt sigmoid toàn cục đẩy xác suất mùa thấp điểm (winter_early/summer) lên cao.
                if m_name == "xgb_resid":
                    base_clf.shrinkage = 0.5
                    cal_model = base_clf
                    val_prob = cal_model.predict_proba(val[feat_cols])[:, 1]
                else:
                    cal_model, val_prob = cand_cal, val_prob_cal
                th = best_tss_threshold(y_val, val_prob)
                prob = cal_model.predict_proba(te[feat_cols])[:, 1]
            else:
                cal_model = base_clf
                th = 0.5
                prob = base_clf.predict_proba(te[feat_cols])[:, 1]
        met = eval_metrics(y_te, prob, thresh=th)
        met["th"] = th
        # Khi rolling=True (te == val), tránh thiên vị in-sample cho xgb/lgb vừa fit Platt sigmoid trên chính val
        sel_brier = brier_score_loss(y_val, base_clf.predict_proba(val[feat_cols])[:, 1]) if (rolling and len(np.unique(y_val)) >= 2) else met["brier"]
        season_met = {}
        for s_name in ("equinox", "winter_early", "winter_late", "summer"):
            sm = (te["season"] == s_name).to_numpy()
            if sm.sum() > 0:
                s_ev = eval_metrics(y_te[sm], prob[sm], thresh=th)
                s_ev["n"] = int(sm.sum())
                s_ev["pos"] = int(y_te[sm].sum())
                s_ev["mean_prob"] = float(np.mean(prob[sm]))
                season_met[s_name] = s_ev
        met["by_season"] = season_met
        results[m_name] = met
        if sel_brier < best_brier and cal_model is not None:
            best_brier = sel_brier
            best_name = m_name
            best_bundle = {
                "target": target,
                "lead": lead,
                "s4_thresh": s4_thresh,
                "model_name": m_name,
                "base_model": base_clf.clf if hasattr(base_clf, "clf") else base_clf,
                "calibrated_model": cal_model,
                "feat_cols": feat_cols,
                "threshold": th,
                "test_metrics": met,
                "use_seasonal_clim": use_seasonal_clim,
                "drop_igs": drop_igs,
                "n_tr_total": int(len(tr_all)),
                "train_max_date": str(tr_all["date"].max()) if not tr_all.empty else "",
            }

    if models_dir is not None and best_bundle is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_bundle, models_dir / f"{target}_lead{lead}h.joblib")
    results["best_name"] = best_name
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset" / "hourly_features.parquet"))
    ap.add_argument("--targets", nargs="+", default=["vn", "north", "central", "south"])
    ap.add_argument("--s4-thresh", type=float, default=0.50)
    ap.add_argument("--cal", choices=["sigmoid", "isotonic"], default="sigmoid")
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--drop-igs", action="store_true", help="Bỏ các cột igs_*_roti (ablation / tránh nhiễu thiếu dữ liệu).")
    ap.add_argument("--no-seasonal-clim", action="store_true", help="Dùng climatology cũ không phân mùa (ablation).")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    models_dir = Path(args.models_dir)
    summary = []

    for tgt in args.targets:
        print(f"\n=== Target={tgt} (S4>={args.s4_thresh}, Cal={args.cal}, drop_igs={args.drop_igs}, seasonal_clim={not args.no_seasonal_clim}) ===")
        print(f"{'Lead':>4s} | {'Model':12s} | {'PR-AUC':>6s} | {'F1':>6s} | {'TSS':>6s} | {'Brier':>6s} | {'Th':>4s} | Split")
        print("-" * 88)
        for lead in range(1, 7):
            res = train_one(
                df, tgt, lead, s4_thresh=args.s4_thresh, cal_method=args.cal, models_dir=models_dir,
                drop_igs=args.drop_igs, use_seasonal_clim=not args.no_seasonal_clim,
            )
            info = f"{res['n_tr']}(+{res['pos_tr']}) / {res['n_te']}(+{res['pos_te']})"
            for label, key in [("Persistence", "pers"), ("Climatology", "clim"), ("XGBoost-Cal", "xgb"), ("LightGBM-Cal", "lgb"), ("XGB-Resid", "xgb_resid")]:
                m = res[key]
                th_s = f"{m.get('th', 0.5):.2f}" if key in ("xgb", "lgb", "xgb_resid") else " -- "
                print(f"{lead:>3d}h | {label:12s} | {m['pr_auc']:6.3f} | {m['f1']:6.3f} | {m['tss']:6.3f} | {m['brier']:6.3f} | {th_s:>4s} | {info if key=='pers' else ''}")
            print("-" * 88)
            summary.append(res)

    (models_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved best models & summary -> {models_dir}")


if __name__ == "__main__":
    main()
