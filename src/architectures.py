"""Compare model architectures on the forward folds and the unseen-city test.

Run: python src/architectures.py   (about 5 minutes; writes reports/architecture_comparison.csv)
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import REPORTS, cross_validate
from features import FEATURES, daily_market_index, load, prepare
from models import LGB_PARAMS, Blend, HybridGAM, SplineGAM, TrendGBM, final_model, trend_per_day


class LinearTreeGBM:
    """LightGBM with linear models in the leaves, so the time index can extrapolate."""

    def fit(self, df):
        params = {**LGB_PARAMS, "objective": "l2", "linear_tree": True, "linear_lambda": 1.0}
        self.model = lgb.LGBMRegressor(**params).fit(df[FEATURES], np.log(df["rpm"]))
        return self

    def predict_rpm(self, df):
        return np.exp(self.model.predict(df[FEATURES]))


class NeuralNet:
    """Small MLP on log rate per mile. Detrended like TrendGBM unless with_time=True."""

    def __init__(self, with_time=False, size=(64, 32)):
        self.with_time, self.size = with_time, size

    def _x(self, df):
        cols = [np.log(df["distance"]), 100.0 / df["distance"], df["pickup_lat"], df["pickup_lon"],
                df["delivery_lat"], df["delivery_lon"], df["weight"].fillna(31_500),
                df["weight"].isna().astype(float), np.log(df["market_index"])]
        if self.with_time:
            cols.append(df["t_days"])
        return np.c_[np.column_stack(cols), pd.get_dummies(df["equipment"]).to_numpy(float)]

    def fit(self, df):
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler

        self.beta = 0.0 if self.with_time else trend_per_day(df)
        y = np.log(df["rpm"].to_numpy()) - self.beta * df["t_days"].to_numpy()
        self.scaler = StandardScaler().fit(self._x(df))
        self.model = MLPRegressor(hidden_layer_sizes=self.size, alpha=1e-4, max_iter=300, early_stopping=True,
                                  n_iter_no_change=15, random_state=7).fit(self.scaler.transform(self._x(df)), y)
        return self

    def predict_rpm(self, df):
        log_rpm = self.model.predict(self.scaler.transform(self._x(df)))
        return np.exp(log_rpm + self.beta * df["t_days"].to_numpy())


ARCHITECTURES = {
    "final: hybrid with quarter-end ramp + within-month market": final_model,
    "detrended LightGBM (first choice)": TrendGBM,
    "detrended LightGBM, small (300 trees, 15 leaves)": lambda: TrendGBM(n_estimators=300, num_leaves=15,
                                                                         learning_rate=0.05),
    "detrended LightGBM, no coordinates": lambda: TrendGBM(["distance", "equipment", "weight", "market_index"]),
    "blend: detrended + no-time LightGBM": Blend,
    "spline GAM (linear, no trees)": SplineGAM,
    "hybrid: spline GAM + small LightGBM": HybridGAM,
    "hybrid: spline GAM + full LightGBM": lambda: HybridGAM(n_estimators=900, num_leaves=63, learning_rate=0.03),
    "LightGBM linear_tree + time index": LinearTreeGBM,
    "neural net (64-32), detrended": NeuralNet,
    "neural net (128-64-32), detrended": lambda: NeuralNet(size=(128, 64, 32)),
    "neural net (64-32), raw time input": lambda: NeuralNet(with_time=True),
}


def main() -> None:
    raw_train, raw_valid = load()
    train = prepare(raw_train, daily_market_index(raw_train, raw_valid))

    rows = []
    for name, make in ARCHITECTURES.items():
        start_time = time.time()
        rows.append({"model": name, **cross_validate(make, train), "seconds": time.time() - start_time})
        print(f"{name}: mean MAE {rows[-1]['mean MAE']:.2f}", flush=True)

    result = pd.DataFrame(rows).set_index("model")
    REPORTS.mkdir(exist_ok=True)
    result.round(2).to_csv(REPORTS / "architecture_comparison.csv")
    print(result.round(1).to_string())


if __name__ == "__main__":
    main()
