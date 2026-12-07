"""Feature and preprocessing ablations, run on the detrended LightGBM (the model before the final hybrid).

Each variant changes one thing and runs the same forward folds and unseen-city test.
Run: python src/ablation.py   (about 4 minutes; writes reports/feature_ablation.csv)
"""
import numpy as np
import pandas as pd

from evaluate import REPORTS, clean_rows, cross_validate, score
from features import daily_market_index, load, prepare
from models import GBM, NO_TIME, trend_per_day


def add_candidate_columns(train, valid, raw_train, raw_valid, mi):
    loads = pd.concat([raw_train, raw_valid])
    balance = np.log(loads["pickup"].value_counts() / loads["delivery"].value_counts())
    mi_7d = mi.sort_index().rolling(7, min_periods=1).mean()
    median_weight = train["weight"].median()
    cities = sorted(set(loads["pickup"]) | set(loads["delivery"]))
    for df, raw in ((train, raw_train), (valid, raw_valid)):
        df["weight_neg_missing"] = raw["weight"].where(raw["weight"] >= 0).to_numpy()
        df["pickup_city"] = pd.Categorical(df["pickup"], categories=cities)
        df["delivery_city"] = pd.Categorical(df["delivery"], categories=cities)
    for df in (train, valid):
        df["mi_day"] = df["date"].map(mi)
        df["mi_7d"] = df["date"].map(mi_7d)
        df["weight_med"] = df["weight"].fillna(median_weight)
        df["pick_bal"] = df["pickup"].map(balance)
        df["del_bal"] = df["delivery"].map(balance)


def equipment_trends(df) -> dict:
    eq = pd.get_dummies(df["equipment"]).to_numpy(float)
    X = np.c_[
        np.ones(len(df)),
        np.log(df["market_index"]),
        np.log(df["distance"]),
        100.0 / df["distance"],
        eq[:, 1:],
        eq * df["t_days"].to_numpy()[:, None],
    ]
    coef, *_ = np.linalg.lstsq(X, np.log(df["rpm"].to_numpy()), rcond=None)
    return dict(zip(["Dry Van", "Flatbed", "Reefer"], coef[-3:]))


class Variant:
    def __init__(self, features, target="rpm", seed=7, per_equipment_trend=False):
        self.features, self.target, self.seed = features, target, seed
        self.per_equipment_trend = per_equipment_trend

    def _trend(self, df):
        if self.per_equipment_trend:
            beta = df["equipment"].astype(str).map(self.beta).to_numpy()
        else:
            beta = self.beta
        return np.exp(beta * df["t_days"].to_numpy())

    def fit(self, df):
        self.beta = equipment_trends(df) if self.per_equipment_trend else trend_per_day(df)
        y = df["rpm"] if self.target == "rpm" else df["posted_rate"]
        self.gbm = GBM(self.features, random_state=self.seed).fit(df.assign(rpm=y / self._trend(df)))
        return self

    def predict_rpm(self, df):
        pred = self.gbm.predict_rpm(df) * self._trend(df)
        return pred if self.target == "rpm" else pred / df["distance"].to_numpy()


def swap(old, new):
    return [new if f == old else f for f in NO_TIME]


VARIANTS = {
    "A current": (NO_TIME, {}, False),
    "A current, other seed": (NO_TIME, {"seed": 99}, False),
    "B weight: median fill": (swap("weight", "weight_med"), {}, False),
    "C mi: daily median only": (swap("market_index", "mi_day"), {}, False),
    "D mi: raw + daily median": (NO_TIME + ["mi_day"], {}, False),
    "E mi: + 7-day average": (NO_TIME + ["mi_7d"], {}, False),
    "F add day-of-week back": (NO_TIME + ["dow"], {}, False),
    "G add haversine+circuity back": (NO_TIME + ["haversine", "circuity"], {}, False),
    "H + market balance": (NO_TIME + ["pick_bal", "del_bal"], {}, False),
    "I target dollars (not rpm)": (NO_TIME, {"target": "dollars"}, False),
    "J keep label outliers": (NO_TIME, {}, True),
    "K trend per equipment": (NO_TIME, {"per_equipment_trend": True}, False),
    "L negative weight -> missing": (swap("weight", "weight_neg_missing"), {}, False),
    "M + city names (categorical)": (NO_TIME + ["pickup_city", "delivery_city"], {}, False),
    "N drop weight": ([f for f in NO_TIME if f != "weight"], {}, False),
}


def random_split_check(train) -> pd.DataFrame:
    """What a shuffled 5-fold split would have reported, with and without quote_signal."""
    from sklearn.model_selection import KFold

    from features import FEATURES

    rows = []
    for name, features in {"without quote_signal": FEATURES, "with quote_signal": FEATURES + ["quote_signal"]}.items():
        maes = []
        for fit_idx, test_idx in KFold(5, shuffle=True, random_state=3).split(train):
            fit, test = train.iloc[fit_idx], train.iloc[test_idx]
            model = GBM(features).fit(fit[fit["clean_label"]])
            maes.append(score(model, test)["MAE (clean)"])
        rows.append({"split": "random 5-fold", "model": f"lightgbm + time index, {name}", "mean MAE": np.mean(maes)})
    return pd.DataFrame(rows)


def main() -> None:
    raw_train, raw_valid = load()
    mi = daily_market_index(raw_train, raw_valid)
    train, valid = prepare(raw_train, mi), prepare(raw_valid, mi)
    add_candidate_columns(train, valid, raw_train, raw_valid, mi)

    rows = []
    for name, (features, options, keep_outliers) in VARIANTS.items():
        result = cross_validate(lambda: Variant(features, **options), train,
                                rows=(lambda d: d) if keep_outliers else clean_rows)
        rows.append({"variant": name, **result})
        print(f"{name}: mean MAE {result['mean MAE']:.2f}", flush=True)

    result = pd.DataFrame(rows).set_index("variant")
    REPORTS.mkdir(exist_ok=True)
    result.round(2).to_csv(REPORTS / "feature_ablation.csv")
    print(result.round(1).to_string())

    split = random_split_check(train)
    split.round(2).to_csv(REPORTS / "random_split_check.csv", index=False)
    print("\n", split.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
