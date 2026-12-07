"""Hand-tuning of the final model (models.FINAL), using training labels only.

Each setting changes one knob from the defaults and is scored on three forward windows that
all end before 1 September. Changes that beat the defaults by more than NOISE are combined.
September-October is scored only for the defaults and the final settings.

Run: python src/tuning.py   (about 30 seconds; writes reports/tuning.csv)
"""
import pandas as pd

from evaluate import FOLDS, REPORTS, cross_validate
from features import DATA, daily_market_index, prepare
from models import FINAL, HybridGAM

TUNE_FOLDS = [("2025-05-01", "2025-07-01"), ("2025-06-01", "2025-08-01"), ("2025-07-01", "2025-09-01")]
CONFIRM_FOLDS = [("2025-09-01", "2025-11-01")]
NOISE = 0.30  # one reseed moved the 5-fold mean by about $0.10

SWEEP = {
    "spline knots 5": {"n_knots": 5},
    "spline knots 12": {"n_knots": 12},
    "spline knots 16": {"n_knots": 16},
    "ridge alpha 1": {"alpha": 1.0},
    "ridge alpha 10": {"alpha": 10.0},
    "trees 150": {"n_estimators": 150},
    "trees 600": {"n_estimators": 600},
    "leaves 7": {"num_leaves": 7},
    "leaves 31": {"num_leaves": 31},
    "min rows per leaf 100": {"min_child_samples": 100},
    "min rows per leaf 300": {"min_child_samples": 300},
    "residual weight 0.5": {"residual_weight": 0.5},
    "residual weight 0.75": {"residual_weight": 0.75},
    "residual loss l2": {"objective": "l2"},
}


def tune_score(train, settings) -> dict:
    return cross_validate(lambda: HybridGAM(**FINAL, **settings), train, folds=TUNE_FOLDS, cities=False)


def main() -> None:
    # Only the labelled file is read, so nothing from validation.csv can reach the choice.
    raw_train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    train = prepare(raw_train, daily_market_index(raw_train))

    base = tune_score(train, {})
    rows = [{"stage": "sweep", "setting": "defaults", **base}]
    best_per_knob = {}
    for name, change in SWEEP.items():
        result = tune_score(train, change)
        rows.append({"stage": "sweep", "setting": name, **result})
        print(f"{name}: {result['mean MAE']:.2f} (defaults {base['mean MAE']:.2f})", flush=True)
        gain = base["mean MAE"] - result["mean MAE"]
        knob = next(iter(change))
        if gain > NOISE and gain > best_per_knob.get(knob, (0, None))[0]:
            best_per_knob[knob] = (gain, change)

    final = {k: v for _, change in best_per_knob.values() for k, v in change.items()}
    if len(best_per_knob) > 1:
        combined = tune_score(train, final)
        rows.append({"stage": "combined", "setting": str(final), **combined})
        best_gain, best_single = max(best_per_knob.values(), key=lambda g: g[0])
        if base["mean MAE"] - combined["mean MAE"] < best_gain:
            final = best_single
    print(f"final settings: {final or 'defaults'}")

    for name, settings in {"defaults": {}, **({f"final {final}": final} if final else {})}.items():
        held_back = cross_validate(lambda: HybridGAM(**FINAL, **settings), train, folds=CONFIRM_FOLDS)
        all_folds = cross_validate(lambda: HybridGAM(**FINAL, **settings), train, folds=FOLDS, cities=False)
        rows.append({"stage": "confirm Sep-Oct", "setting": name, **held_back})
        rows.append({"stage": "all 5 folds", "setting": name, **all_folds})

    result = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    result.round(2).to_csv(REPORTS / "tuning.csv", index=False)
    pd.set_option("display.width", 200)
    print(result.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
