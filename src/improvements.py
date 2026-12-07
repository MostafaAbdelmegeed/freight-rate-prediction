"""Tests of three improvement ideas on the M7 hybrid (docs/decision_log.md), with the protocol from src/tuning.py.

1. F8: a 7-day average of market_index.
2. Trend stability: estimate the market sensitivity from movement within each month, where it
   is not tied to the time trend, then fit the trend with that sensitivity held fixed.
3. Quarter-end ramp: prices climb through the last month of each quarter, most for Flatbed.
   This explains the Flatbed under-prediction in E1, and December is a quarter-end month.

Decisions use the tuning windows (all before 1 September). September-October and the
unseen-city test are scored only for the baseline and the variants that pass, but they are not
a clean holdout here: I found the quarter-end ramp by looking at residuals from all ten months.
Run: python src/improvements.py   (about 1 minute; writes reports/improvements.csv)
"""
import numpy as np
import pandas as pd

from evaluate import FOLDS, REPORTS, cross_validate
from features import DATA, daily_market_index, prepare
from models import NO_TIME, HybridGAM, SplineGAM
from tuning import CONFIRM_FOLDS, NOISE, TUNE_FOLDS


def add_columns(df: pd.DataFrame, market_index: pd.Series) -> None:
    df["market_index_7d"] = df["date"].map(market_index.sort_index().rolling(7, min_periods=1).mean())
    df["day_of_quarter"] = (df["date"] - df["date"].dt.to_period("Q").dt.start_time).dt.days


class MarketWeekGAM(SplineGAM):
    lines = SplineGAM.lines + ["log_market_index_7d"]

    def _frame(self, df):
        return super()._frame(df).assign(log_market_index_7d=np.log(df["market_index_7d"]))


VARIANTS = {
    "F8: 7-day market average in the LightGBM stage": dict(gbm_features=NO_TIME + ["market_index_7d"]),
    "F8: 7-day market average as a GAM line": dict(gam=MarketWeekGAM),
    "trend: market sensitivity from within-month movement": dict(within_month_market=True),
    "quarter-end ramp per equipment in the GAM": dict(quarter_end_ramp=True),
    "day of quarter in the LightGBM stage": dict(gbm_features=NO_TIME + ["day_of_quarter"]),
    "quarter-end ramp in the GAM + day of quarter in the LightGBM stage":
        dict(quarter_end_ramp=True, gbm_features=NO_TIME + ["day_of_quarter"]),
    "quarter-end ramp + market sensitivity from within-month movement":
        dict(quarter_end_ramp=True, within_month_market=True),
}


def main() -> None:
    raw_train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    market_index = daily_market_index(raw_train)
    train = prepare(raw_train, market_index)
    add_columns(train, market_index)

    def tune(settings):
        return cross_validate(lambda: HybridGAM(**settings), train, folds=TUNE_FOLDS, cities=False)

    base = tune({})
    rows = [{"stage": "tuning windows", "variant": "M7 hybrid, no changes", **base}]
    passed = {"M7 hybrid, no changes": {}}
    for name, settings in VARIANTS.items():
        result = tune(settings)
        rows.append({"stage": "tuning windows", "variant": name, **result})
        print(f"{name}: {result['mean MAE']:.2f} (M7 hybrid {base['mean MAE']:.2f})", flush=True)
        if base["mean MAE"] - result["mean MAE"] > NOISE:
            passed[name] = settings

    for name, settings in passed.items():
        make = lambda: HybridGAM(**settings)
        rows.append({"stage": "confirm Sep-Oct", "variant": name, **cross_validate(make, train, folds=CONFIRM_FOLDS)})
        rows.append({"stage": "all 5 folds", "variant": name, **cross_validate(make, train, folds=FOLDS, cities=False)})

    result = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    result.round(2).to_csv(REPORTS / "improvements.csv", index=False)
    pd.set_option("display.width", 250)
    print(result.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
