"""Wrapper sklearn cho mô hình lai Climatology base_margin (theo mùa + giờ + F10.7) + XGBoost học phần dư."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_c / (1.0 - p_c))


def month_to_season(month: int) -> str:
    """Phân nhóm mùa vật lý EPB vĩ độ thấp VN dựa trên số liệu COSMIC-2 2024–2025:
    equinox (3,4,9,10: cao điểm), winter_late (1,2: chuyển mùa tăng),
    winter_early (11,12: thấp điểm chí đông), summer (5–8: thấp điểm chí hạ).
    """
    m = int(month)
    if m in (3, 4, 9, 10):
        return "equinox"
    if m in (1, 2):
        return "winter_late"
    if m in (11, 12):
        return "winter_early"
    return "summer"


def season_from_df(X: pd.DataFrame) -> np.ndarray:
    if "season" in X.columns:
        return X["season"].astype(str).to_numpy()
    if "month" in X.columns:
        return np.array([month_to_season(m) for m in X["month"].to_numpy()], dtype=object)
    if "sin_doy" in X.columns and "cos_doy" in X.columns:
        ang = np.arctan2(X["sin_doy"].to_numpy(), X["cos_doy"].to_numpy())
        doy = np.mod(ang, 2.0 * np.pi) / (2.0 * np.pi) * 365.25
        # xấp xỉ tháng 1..12 từ DOY
        month = np.clip(np.floor(doy / 30.44).astype(int) + 1, 1, 12)
        return np.array([month_to_season(m) for m in month], dtype=object)
    return np.full(len(X), "equinox", dtype=object)


class ClimatologyResidualXGB(BaseEstimator, ClassifierMixin):
    classes_ = np.array([0, 1])

    def __init__(
        self,
        f107_col: str,
        clim_tbl: pd.DataFrame,
        fallback_prob: float,
        use_season: bool = True,
        season_fallback: dict[str, float] | None = None,
        shrinkage: float = 1.0,
        n_estimators: int = 200,
        reg_lambda: float = 5.0,
        learning_rate: float = 0.03,
        max_depth: int = 2,
    ):
        self.f107_col = f107_col
        self.clim_tbl = clim_tbl
        self.fallback_prob = fallback_prob
        self.use_season = use_season
        self.season_fallback = season_fallback or {}
        self.shrinkage = float(shrinkage)
        self.n_estimators = int(n_estimators)
        self.reg_lambda = float(reg_lambda)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.clf = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=self.reg_lambda,
            random_state=42, eval_metric="logloss",
        )

    def _margins(self, X: pd.DataFrame) -> np.ndarray:
        use_season = getattr(self, "use_season", False) and ("season" in self.clim_tbl.columns)
        hi_f107 = (X[self.f107_col].fillna(150) >= 150).astype(int).to_numpy()
        if use_season:
            seasons = season_from_df(X)
            key = pd.DataFrame({
                "season": seasons,
                "utc_hour": X["utc_hour"].to_numpy(),
                "hi_f107": hi_f107,
            })
            merged = pd.merge(key, self.clim_tbl, on=["season", "utc_hour", "hi_f107"], how="left")["prob"]
            s_fb = getattr(self, "season_fallback", {}) or {}
            fb = np.array([s_fb.get(s, self.fallback_prob) for s in seasons], dtype=float)
            p = merged.to_numpy(dtype=float)
            p = np.where(np.isfinite(p), p, fb)
        else:
            key = pd.DataFrame({
                "utc_hour": X["utc_hour"].to_numpy(),
                "hi_f107": hi_f107,
            })
            p = pd.merge(key, self.clim_tbl, on=["utc_hour", "hi_f107"], how="left")["prob"].fillna(self.fallback_prob).to_numpy()
        return _logit(p)

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.clf.fit(X, y, base_margin=self._margins(X))
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        bm = self._margins(X)
        raw_p1 = self.clf.predict_proba(X, base_margin=bm)[:, 1]
        alpha = float(getattr(self, "shrinkage", 1.0))
        if alpha == 1.0:
            p1 = raw_p1
        else:
            delta = _logit(raw_p1) - bm
            logits = bm + alpha * delta
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return np.column_stack([1.0 - p1, p1])

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        """Trả về log-odds 1D của lớp 1 để sklearn 1.9 CalibratedClassifierCV không lấy nhầm cột p0."""
        p1 = self.predict_proba(X)[:, 1]
        return _logit(p1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
