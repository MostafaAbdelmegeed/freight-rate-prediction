"""Candidate models. Each predicts rate per mile; dollars = rpm * distance."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from features import EQUIPMENT, FEATURES

LGB_PARAMS = dict(
    objective="l1",
    n_estimators=900,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    random_state=7,
)


class NaiveBaseline:
    """Median rate per mile by equipment and distance decile, times distance."""

    def fit(self, df: pd.DataFrame):
        self.bins = np.unique(np.quantile(df["distance"], np.linspace(0, 1, 11)))
        keys = self._keys(df)
        self.table = df.groupby(keys, observed=True)["rpm"].median()
        self.fallback = df["rpm"].median()
        return self

    def _keys(self, df):
        band = np.clip(np.searchsorted(self.bins, df["distance"]) - 1, 0, len(self.bins) - 2)
        return [df["equipment"].astype(str).values, band]

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays(self._keys(df))
        return self.table.reindex(idx).fillna(self.fallback).to_numpy()


class LinearModel:
    """Ridge on log rate per mile with log distance, equipment, weight, market index, trend."""

    numeric = ["log_distance", "inv_distance", "weight", "market_index", "t_days"]

    def _frame(self, df):
        out = df[["equipment", "dow", "weight", "market_index", "t_days"]].copy()
        out["log_distance"] = np.log(df["distance"])
        out["inv_distance"] = 100.0 / df["distance"]
        out["weight"] = out["weight"].fillna(31_000)
        out["equipment"] = out["equipment"].astype(str)
        return out

    def fit(self, df: pd.DataFrame):
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), self.numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment", "dow"]),
            ]
        )
        self.model = make_pipeline(pre, Ridge(alpha=1.0)).fit(self._frame(df), np.log(df["rpm"]))
        return self

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(self._frame(df)))


class GBM:
    """LightGBM with an L1 objective on rate per mile."""

    def __init__(self, features=None, **overrides):
        self.features = features or FEATURES
        self.params = {**LGB_PARAMS, **overrides}

    def fit(self, df: pd.DataFrame):
        self.model = lgb.LGBMRegressor(**self.params).fit(df[self.features], df["rpm"])
        return self

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[self.features])


NO_TIME = [f for f in FEATURES if f != "t_days"]


def trend_per_day(df: pd.DataFrame) -> float:
    """Log-linear drift in rate per mile, net of market index, distance and equipment.

    Trees extrapolate flat past the last date they saw, so the drift is estimated here and
    extrapolated linearly instead. It is only identifiable once market_index has moved
    both up and down inside the training window (true from about August on).
    """
    X = np.c_[
        np.ones(len(df)),
        df["t_days"],
        np.log(df["market_index"]),
        np.log(df["distance"]),
        100.0 / df["distance"],
        pd.get_dummies(df["equipment"], drop_first=True).to_numpy(float),
    ]
    coef, *_ = np.linalg.lstsq(X, np.log(df["rpm"].to_numpy()), rcond=None)
    return float(coef[1])


class TrendGBM:
    """LightGBM on a detrended target, with the linear drift added back at prediction time."""

    def __init__(self, features=None, **overrides):
        self.features, self.overrides = features or NO_TIME, overrides

    def fit(self, df: pd.DataFrame):
        self.beta = trend_per_day(df)
        detrended = df.assign(rpm=df["rpm"] / np.exp(self.beta * df["t_days"]))
        self.gbm = GBM(self.features, **self.overrides).fit(detrended)
        return self

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return self.gbm.predict_rpm(df) * np.exp(self.beta * df["t_days"].to_numpy())


class SplineGAM:
    """Additive model on log rate per mile: smooth curves for distance, weight and coordinates,
    straight lines for log market_index and time, one offset per equipment type.

    The market and time terms are linear, so it extrapolates the trend with no extra step.
    quarter_end_ramp adds one straight line per equipment type for the climb through the last
    month of each quarter. within_month_market estimates the market sensitivity first, from
    movement within each month (one offset per month absorbs the level), and holds it fixed
    while the rest is fitted, so the trend and the market cannot trade off against each other.
    """

    curves = ["log_distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    lines = ["log_market_index", "t_days"]
    ramps = [f"quarter_end_ramp {e}" for e in EQUIPMENT]

    def __init__(self, n_knots=8, alpha=1e-3, quarter_end_ramp=False, within_month_market=False):
        self.n_knots, self.alpha = n_knots, alpha
        self.quarter_end_ramp, self.within_month_market = quarter_end_ramp, within_month_market

    def _frame(self, df):
        out = pd.DataFrame(
            {
                "log_distance": np.log(df["distance"]),
                "weight": df["weight"].fillna(31_500),
                "pickup_lat": df["pickup_lat"],
                "pickup_lon": df["pickup_lon"],
                "delivery_lat": df["delivery_lat"],
                "delivery_lon": df["delivery_lon"],
                "log_market_index": np.log(df["market_index"]),
                "t_days": df["t_days"],
                "equipment": df["equipment"].astype(str),
                "month": df["date"].dt.to_period("M").astype(str),
            },
            index=df.index,
        )
        for e in EQUIPMENT:
            out[f"quarter_end_ramp {e}"] = df["quarter_end_ramp"] * (df["equipment"] == e)
        return out

    def _ridge(self, frame, y, lines, offsets):
        pre = ColumnTransformer(
            [
                ("curve", SplineTransformer(n_knots=self.n_knots, degree=3), self.curves),
                ("line", StandardScaler(), lines),
                ("offset", OneHotEncoder(), offsets),
            ]
        )
        return make_pipeline(pre, Ridge(alpha=self.alpha)).fit(frame, y)

    def fit(self, df: pd.DataFrame):
        frame, y = self._frame(df), np.log(df["rpm"].to_numpy())
        extra = self.ramps if self.quarter_end_ramp else []
        self.elasticity = 0.0
        self.fitted_lines = self.lines + extra
        if self.within_month_market:
            first = self._ridge(frame, y, ["log_market_index"] + extra, ["equipment", "month"])
            self.elasticity = line_coefficient(first, "log_market_index")
            self.fitted_lines = [c for c in self.lines if c != "log_market_index"] + extra
        y = y - self.elasticity * frame["log_market_index"].to_numpy()
        self.model = self._ridge(frame, y, self.fitted_lines, ["equipment"])
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        frame = self._frame(df)
        return self.model.predict(frame) + self.elasticity * frame["log_market_index"].to_numpy()

    def line_effects(self) -> dict:
        """Straight-line terms in raw units: log rpm per day (or per unit of ramp), and the market elasticity."""
        effects = {c: line_coefficient(self.model, c) for c in self.fitted_lines}
        if self.within_month_market:
            effects["log_market_index"] = self.elasticity
        return effects

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df))


def line_coefficient(pipeline, name: str) -> float:
    pre, ridge = pipeline.named_steps["columntransformer"], pipeline.named_steps["ridge"]
    scaler = pre.named_transformers_["line"]
    scale = scaler.scale_[list(scaler.feature_names_in_).index(name)]
    return ridge.coef_[list(pre.get_feature_names_out()).index(f"line__{name}")] / scale


class HybridGAM:
    """SplineGAM for the smooth and time-dependent part, then a small LightGBM on what is left.

    residual_weight scales the LightGBM correction (1 = full, 0 = GAM alone). Options named in
    GAM_OPTIONS go to the GAM, everything else to LightGBM.
    """

    GAM_OPTIONS = ("n_knots", "alpha", "quarter_end_ramp", "within_month_market")

    def __init__(self, residual_weight=1.0, gam=SplineGAM, gbm_features=NO_TIME, **options):
        self.gam_class, self.residual_weight, self.gbm_features = gam, residual_weight, gbm_features
        self.gam_params = {k: options.pop(k) for k in self.GAM_OPTIONS if k in options}
        self.gbm_params = {**LGB_PARAMS, "n_estimators": 300, "num_leaves": 15, "learning_rate": 0.05, **options}

    def fit(self, df: pd.DataFrame):
        self.gam = self.gam_class(**self.gam_params).fit(df)
        residual = np.log(df["rpm"]) - self.gam.predict_log(df)
        self.gbm = lgb.LGBMRegressor(**self.gbm_params).fit(df[self.gbm_features], residual)
        return self

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        correction = self.residual_weight * self.gbm.predict(df[self.gbm_features])
        return np.exp(self.gam.predict_log(df) + correction)


# The submitted model (docs/decision_log.md, M9).
FINAL = dict(quarter_end_ramp=True, within_month_market=True)


def final_model() -> HybridGAM:
    return HybridGAM(**FINAL)


def readable_effects(gam: SplineGAM) -> dict:
    """The GAM's straight-line terms in report units."""
    out = {}
    for name, value in gam.line_effects().items():
        if name == "t_days":
            out["trend % per month"] = 3000 * value
        elif name == "log_market_index":
            out["market sensitivity"] = value
        else:
            out[f"quarter-end climb % {name.removeprefix('quarter_end_ramp ')}"] = 100 * value
    return out


class Blend:
    """Equal average of the detrended model and the no-time model (a hedge on the trend)."""

    def fit(self, df: pd.DataFrame):
        self.parts = [TrendGBM().fit(df), GBM(NO_TIME).fit(df)]
        return self

    def predict_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return np.mean([p.predict_rpm(df) for p in self.parts], axis=0)


def candidates() -> dict:
    return {
        "naive (equipment x distance median)": NaiveBaseline,
        "ridge (log rpm)": LinearModel,
        "lightgbm, no time index": lambda: GBM(NO_TIME),
        "lightgbm + time index": GBM,
        "lightgbm + time index + quote_signal": lambda: GBM(FEATURES + ["quote_signal"]),
        "blend: trend + no time": Blend,
        "lightgbm + linear trend": TrendGBM,
        "spline GAM": SplineGAM,
        "spline GAM + small lightgbm": HybridGAM,
        "ramp + within-month GAM (no trees)": lambda: SplineGAM(**FINAL),
        "final: ramp + within-month GAM + small lightgbm (chosen)": final_model,
    }
