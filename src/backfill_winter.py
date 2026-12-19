"""Tải bù dữ liệu mùa đông (tháng 11, 12, 1, 2) đa luồng cho hourly_features.parquet.

Chỉ tải OMNI2 + ESA IONEX + COSMIC-2 scnLv2_rapid (bỏ qua IGS 30s chậm trừ khi bật --with-igs).
File thô tạm lưu trong D:\\tmp\\epb_backfill và xóa ngay sau khi parse.
"""
import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.stdout and getattr(sys.stdout, "encoding", None) and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import batch_ingest, precursors, scnlv2  # noqa: E402

TMP_ROOT = Path(r"D:\tmp\epb_backfill")
OMNI_BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
_PRINT_LOCK = threading.Lock()
_NC_LOCK = threading.Lock()  # libnetcdf/HDF5 không thread-safe khi gọi song song trong cùng process


def _refresh_omni_year(year: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"omni2_{year}.dat"
    url = f"{OMNI_BASE_URL}/omni2_{year}.dat"
    tmp = TMP_ROOT / f"omni2_{year}.dat.part"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    tmp.write_bytes(r.content)
    dest.write_bytes(r.content)
    tmp.unlink(missing_ok=True)
    return dest


def _month_dates(spec: str, max_date: date) -> list[date]:
    y, m = (int(x) for x in spec.strip().split("-"))
    d = date(y, m, 1)
    out = []
    while d.month == m and d <= max_date:
        out.append(d)
        d += timedelta(days=1)
    return out


def _process_day_fast(d: date, om_day: pd.DataFrame, with_igs: bool = False) -> pd.DataFrame:
    """Tải & trích xuất 1 ngày (06–17 UTC) với file tạm tại D:\\tmp\\epb_backfill."""
    doy = d.timetuple().tm_yday
    ds_str = d.isoformat()
    day_tmp = TMP_ROOT / ds_str
    day_tmp.mkdir(parents=True, exist_ok=True)

    inx_dir = TMP_ROOT / "ionex"
    c2_dir = day_tmp / "cosmic2"
    inx_dir.mkdir(parents=True, exist_ok=True)
    c2_dir.mkdir(parents=True, exist_ok=True)

    df_inx_h = pd.DataFrame()
    try:
        inx_path = precursors.fetch_esa_ionex(d, inx_dir)
        df_inx = precursors.parse_ionex_eia_gradient(inx_path)
        df_inx_h = df_inx.groupby("utc_hour")[["tec_eia_north", "tec_trough_south", "eia_diff_ns", "eia_ratio_ns"]].mean()
        df_inx_h = df_inx_h.reindex(range(0, 24)).interpolate(method="linear", limit_direction="both")
    except Exception as exc:  # noqa: BLE001
        with _PRINT_LOCK:
            print(f"  [backfill] IONEX {ds_str} skipped: {exc}", flush=True)

    igs_piv = {}
    if with_igs:
        try:
            igs_paths = batch_ingest.fetch_igs_day(d, day_tmp / "igs")
            igs_rows = []
            for fp in igs_paths:
                try:
                    meta, df_ph = batch_ingest.igs_roti.parse_rinex3_gps_phase(fp)
                    df_r = batch_ingest.igs_roti.compute_igs_roti(df_ph)
                    sub = df_r[(df_r.utc_hour >= 6) & (df_r.utc_hour <= 17) & df_r.roti.notna()]
                    if sub.empty:
                        continue
                    g = sub.groupby("utc_hour")["roti"].agg(p95=lambda s: float(s.quantile(0.95)))
                    for hr, r_row in g.iterrows():
                        igs_rows.append({"station": meta["station"], "utc_hour": int(hr), "roti_p95": float(r_row["p95"])})
                finally:
                    fp.unlink(missing_ok=True)
            df_igs = pd.DataFrame(igs_rows)
            if not df_igs.empty:
                for st in ("HKSL", "CUSV", "PIMO", "NTUS"):
                    igs_piv[st] = df_igs[df_igs.station == st].set_index("utc_hour")
        except Exception as exc:  # noqa: BLE001
            with _PRINT_LOCK:
                print(f"  [backfill] IGS {ds_str} skipped: {exc}", flush=True)

    c2_tar = None
    for att in range(3):
        try:
            c2_tar = scnlv2.fetch_scnlv2(d.year, doy, c2_dir)
            break
        except Exception:
            if att == 2:
                raise
            time.sleep(2 * (att + 1))
    try:
        with _NC_LOCK:
            df_c2, _ = scnlv2.parse_scnlv2_tar(
                c2_tar, lat_min=0.0, lat_max=28.0, lon_min=95.0, lon_max=122.0, min_occheight_km=200.0
            )
    finally:
        if c2_tar is not None:
            c2_tar.unlink(missing_ok=True)
        try:
            c2_dir.rmdir()
            day_tmp.rmdir()
        except OSError:
            pass

    rows = []
    for hr in range(6, 18):
        om_r = om_day.loc[hr] if (not om_day.empty and hr in om_day.index) else None
        inx_r = df_inx_h.loc[hr] if (not df_inx_h.empty and hr in df_inx_h.index) else None
        c2_h = df_c2[df_c2.utc_hour == hr] if not df_c2.empty else pd.DataFrame()
        c2_vn = c2_h[c2_h.lat.between(6, 24) & c2_h.lon.between(101, 116)] if not c2_h.empty else pd.DataFrame()

        sin_doy = float(om_r["sin_doy"]) if om_r is not None else float(np.sin(2.0 * np.pi * doy / 365.25))
        cos_doy = float(om_r["cos_doy"]) if om_r is not None else float(np.cos(2.0 * np.pi * doy / 365.25))
        row = {
            "date": ds_str,
            "year": d.year,
            "month": d.month,
            "doy": doy,
            "utc_hour": hr,
            "lt_hour": (hr + 7) % 24,
            "sin_doy": sin_doy,
            "cos_doy": cos_doy,
            "f107": float(om_r["f107"]) if om_r is not None else np.nan,
            "bz_gsm": float(om_r["bz_gsm"]) if om_r is not None else np.nan,
            "v_sw": float(om_r["v_sw"]) if om_r is not None else np.nan,
            "ey_mvm": float(om_r["ey_mvm"]) if om_r is not None else np.nan,
            "kp": float(om_r["kp"]) if om_r is not None else np.nan,
            "dst": float(om_r["dst"]) if om_r is not None else np.nan,
            "eia_north": float(inx_r["tec_eia_north"]) if inx_r is not None else np.nan,
            "eia_south": float(inx_r["tec_trough_south"]) if inx_r is not None else np.nan,
            "eia_diff": float(inx_r["eia_diff_ns"]) if inx_r is not None else np.nan,
            "eia_ratio": float(inx_r["eia_ratio_ns"]) if inx_r is not None else np.nan,
            "c2_reg_pts": int(len(c2_h)),
            "c2_reg_s4_p95": float(c2_h["s4_L1"].quantile(0.95)) if not c2_h.empty else np.nan,
            "c2_reg_s4_max": float(c2_h["s4_L1"].max()) if not c2_h.empty else np.nan,
            "c2_vn_pts": int(len(c2_vn)),
            "c2_vn_s4_p95": float(c2_vn["s4_L1"].quantile(0.95)) if not c2_vn.empty else np.nan,
            "c2_vn_s4_max": float(c2_vn["s4_L1"].max()) if not c2_vn.empty else np.nan,
        }
        for b_name, (lo, hi, inc) in batch_ingest.VN_BANDS.items():
            bs = batch_ingest._band_stats(c2_vn, lo, hi, inc)
            row[f"c2_{b_name}_pts"] = bs["pts"]
            row[f"c2_{b_name}_s4_p95"] = bs["s4_p95"]
            row[f"c2_{b_name}_s4_max"] = bs["s4_max"]
            row[f"c2_{b_name}_epb"] = bs["epb_flag"]
        for st in ("HKSL", "CUSV", "PIMO", "NTUS"):
            s_df = igs_piv.get(st)
            row[f"igs_{st.lower()}_roti"] = float(s_df.loc[hr, "roti_p95"]) if (s_df is not None and hr in s_df.index) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _save_state(feat_pq: Path, ckpt_path: Path, base_df: pd.DataFrame, new_frames: list[pd.DataFrame], done_days: set[str]) -> pd.DataFrame:
    merged = pd.concat([base_df, *new_frames], ignore_index=True) if new_frames else base_df
    merged = merged.drop_duplicates(subset=["date", "utc_hour"], keep="last").sort_values(["date", "utc_hour"]).reset_index(drop=True)
    merged.to_parquet(feat_pq, index=False)
    ckpt_path.write_text(json.dumps(sorted(done_days), indent=2))
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--months",
        default="2024-11,2024-12,2025-01,2025-02,2025-11,2025-12,2026-01,2026-02,2026-11,2026-12",
    )
    ap.add_argument("--max-date", default="2026-12-16")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stride", type=int, default=1, help="Lấy mỗi N ngày trong mỗi tháng (1 = đầy đủ).")
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--refresh-omni", action="store_true")
    ap.add_argument("--with-igs", action="store_true")
    args = ap.parse_args()

    max_d = datetime.strptime(args.max_date, "%Y-%m-%d").date()
    ds_dir = ROOT / "data" / "dataset"
    omni_dir = ROOT / "data" / "raw" / "omni"
    feat_pq = ds_dir / "hourly_features.parquet"
    ckpt_path = ds_dir / "checkpoint.json"

    base_df = pd.read_parquet(feat_pq)
    done_days = set(json.loads(ckpt_path.read_text())) if ckpt_path.exists() else set(base_df["date"].unique())

    month_specs = [s.strip() for s in args.months.split(",") if s.strip()]
    buckets: list[list[date]] = []
    for ms in month_specs:
        ds = _month_dates(ms, max_d)[:: max(1, args.stride)]
        pend = [d for d in ds if d.isoformat() not in done_days]
        if pend:
            buckets.append(pend)
    # Xen kẽ đều giữa các tháng (round-robin) để mỗi tháng đều có dữ liệu ngay từ sớm
    target_days: list[date] = []
    max_len = max((len(b) for b in buckets), default=0)
    for idx in range(max_len):
        for b in buckets:
            if idx < len(b):
                target_days.append(b[idx])

    if not target_days:
        print("Không còn ngày mùa đông nào cần tải bù.")
        return

    years = sorted({d.year for d in target_days})
    omni_frames = []
    for y in years:
        p = omni_dir / f"omni2_{y}.dat"
        if args.refresh_omni or not p.exists():
            try:
                p = _refresh_omni_year(y, omni_dir)
                print(f"Refreshed OMNI2 {y}: {p.stat().st_size // 1024} KB", flush=True)
            except Exception as e:
                print(f"Warn refresh OMNI2 {y}: {e} (using cached)", flush=True)
        omni_frames.append(precursors.load_omni2_hourly(p))
    df_omni = pd.concat(omni_frames, ignore_index=True)
    omni_by_date = {d: g.set_index("hour") for d, g in df_omni.groupby(df_omni["time"].dt.date)}

    print(f"Backfill {len(target_days)} winter days (workers={args.workers}, with_igs={args.with_igs})...", flush=True)
    t0 = time.time()
    new_frames: list[pd.DataFrame] = []
    ok = err = c2_days = 0

    def _run_one(d: date) -> tuple[date, pd.DataFrame]:
        return d, _process_day_fast(d, omni_by_date.get(d, pd.DataFrame()), with_igs=args.with_igs)

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, d): d for d in target_days}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            d = futs[fut]
            try:
                _, df_h = fut.result()
                new_frames.append(df_h)
                done_days.add(d.isoformat())
                ok += 1
                vn_eve = int(((df_h["utc_hour"] >= 12) & (df_h["utc_hour"] <= 17) & (df_h["c2_vn_pts"] > 0)).sum())
                if vn_eve > 0:
                    c2_days += 1
                with _PRINT_LOCK:
                    print(f"  [{i}/{len(target_days)}] OK {d} | C2_VN_eve_hrs={vn_eve} | elapsed={time.time()-t0:.0f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                err += 1
                with _PRINT_LOCK:
                    print(f"  [{i}/{len(target_days)}] ERR {d}: {e}", flush=True)

            if len(new_frames) >= args.save_every:
                base_df = _save_state(feat_pq, ckpt_path, base_df, new_frames, done_days)
                new_frames.clear()

    if new_frames:
        base_df = _save_state(feat_pq, ckpt_path, base_df, new_frames, done_days)

    print(f"DONE in {time.time()-t0:.1f}s: ok={ok}, err={err}, days_with_c2_eve={c2_days}, total_days={base_df['date'].nunique()}", flush=True)


if __name__ == "__main__":
    main()
