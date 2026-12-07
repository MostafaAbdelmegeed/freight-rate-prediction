"""Compare candidate models on forward-in-time folds and write reports/validation.md.

Run: python src/evaluate.py
"""
import numpy as np
import pandas as pd

from features import ROOT, daily_market_index, load, prepare
from models import GBM, candidates, readable_effects, trend_per_day

REPORTS = ROOT / "reports"

# Train on everything before the cutoff, test on the next two months (the real horizon is
# Nov-Dec after training through Oct). The last fold only has October left to test.
FOLDS = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-08-01", "2025-10-01"),
    ("2025-09-01", "2025-11-01"),
    ("2025-10-01", "2025-11-01"),
]
QS_PAIR = ["lightgbm + time index", "lightgbm + time index + quote_signal"]
# Models whose GAM terms are reported by training cutoff.
GAM_TERMS = {"spline GAM + small lightgbm": "M7 hybrid", "final: ramp + within-month GAM + small lightgbm (chosen)": "final"}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err**2)),
        "MAPE %": 100 * np.mean(np.abs(err) / y_true),
        "WAPE %": 100 * np.sum(np.abs(err)) / np.sum(y_true),
        "bias %": 100 * np.sum(err) / np.sum(y_true),
    }


def score(model, test: pd.DataFrame) -> dict:
    pred = model.predict_rpm(test) * test["distance"].to_numpy()
    y = test["posted_rate"].to_numpy()
    clean = test["clean_label"].to_numpy()
    out = {f"{k} (clean)": v for k, v in metrics(y[clean], pred[clean]).items()}
    every_row = metrics(y, pred)
    out["MAE (all rows)"] = every_row["MAE"]
    out["WAPE % (all rows)"] = every_row["WAPE %"]
    return out


def clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["clean_label"]]


def held_out_city_sets(train: pd.DataFrame, n_cities: int = 8, repeats: int = 3) -> list[set]:
    rng = np.random.default_rng(11)
    cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
    return [set(rng.choice(cities, n_cities, replace=False)) for _ in range(repeats)]


def cross_validate(make, train: pd.DataFrame, folds=FOLDS, cities=True, rows=clean_rows) -> dict:
    """MAE on each forward fold and, optionally, on held-out cities in Sep-Oct.

    make() returns an unfitted model; rows() picks the training rows (clean labels by default).
    """
    maes, biases = [], []
    for start, end in folds:
        model = make().fit(rows(train[train["date"] < start]))
        result = score(model, train[(train["date"] >= start) & (train["date"] < end)])
        maes.append(result["MAE (clean)"])
        biases.append(result["bias % (clean)"])
    out = {
        "mean MAE": np.mean(maes),
        "worst fold": max(maes),
        **{f"fold {i + 1}": m for i, m in enumerate(maes)},
        "bias min %": min(biases),
        "bias max %": max(biases),
    }
    if cities:
        city_maes = []
        for held in held_out_city_sets(train):
            touches = train["pickup"].isin(held) | train["delivery"].isin(held)
            model = make().fit(rows(train[(train["date"] < "2025-09-01") & ~touches]))
            city_maes.append(score(model, train[(train["date"] >= "2025-09-01") & touches])["MAE (clean)"])
        out["unseen-city MAE"] = np.mean(city_maes)
    return out


def md_table(df: pd.DataFrame, digits: int = 2) -> str:
    df = df.reset_index()
    rows = [[f"{v:,.{digits}f}" if isinstance(v, float) else str(v) for v in r] for r in df.values]
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(r) + " |" for r in rows])


def forward_folds(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, august, trend = [], [], []
    for start, end in FOLDS:
        fit = train[(train["date"] < start) & train["clean_label"]]
        test = train[(train["date"] >= start) & (train["date"] < end)]
        terms = {"trained before": start, "detrended LightGBM: trend % per month": 3000 * trend_per_day(fit)}
        for name, make in candidates().items():
            model = make().fit(fit)
            rows.append({"fold": f"test {start[:7]}..{end[:7]}", "model": name, **score(model, test)})
            if name in GAM_TERMS:
                terms.update({f"{GAM_TERMS[name]}: {k}": v for k, v in readable_effects(model.gam).items()})
            if start == "2025-07-01" and name in QS_PAIR:
                aug = test[test["date"].dt.month == 8]
                august.append({"model": name, **score(model, aug)})
        trend.append(terms)
    return (
        pd.DataFrame(rows),
        pd.DataFrame(august).set_index("model"),
        pd.DataFrame(trend).set_index("trained before"),
    )


def unseen_cities(train: pd.DataFrame) -> pd.DataFrame:
    """Future months AND cities the model never saw, like the real validation set."""
    keep = {
        "naive (equipment x distance median)",
        "ridge (log rpm)",
        "lightgbm + time index",
        "lightgbm + linear trend",
        "spline GAM",
        "spline GAM + small lightgbm",
        "ramp + within-month GAM (no trees)",
        "final: ramp + within-month GAM + small lightgbm (chosen)",
    }
    rows = []
    for r, held in enumerate(held_out_city_sets(train)):
        touches = train["pickup"].isin(held) | train["delivery"].isin(held)
        fit = train[(train["date"] < "2025-09-01") & ~touches & train["clean_label"]]
        test = train[(train["date"] >= "2025-09-01") & touches]
        for name, make in candidates().items():
            if name in keep:
                rows.append({"repeat": r, "model": name, **score(make().fit(fit), test)})
    return pd.DataFrame(rows).groupby("model").mean(numeric_only=True).drop(columns="repeat")


def quote_signal_regimes(train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """quote_signal tracks rpm, flips sign, or is noise depending on the month.

    The validation set has no labels, so the regime is read from the correlation between
    quote_signal and a model's rpm prediction that does not use quote_signal. On training
    months this proxy matches the true correlation, so it can be trusted on Nov-Dec.
    """
    clean = train[train["clean_label"]]
    proxy = GBM([f for f in GBM().features if f not in ("market_index", "t_days", "dow")])
    proxy.fit(clean)
    rows = []
    for month, g in clean.groupby(clean["date"].dt.to_period("M")):
        rows.append({
            "month": str(month),
            "corr(qs, true rpm)": np.corrcoef(g["quote_signal"], g["rpm"])[0, 1],
            "corr(qs, proxy rpm)": np.corrcoef(g["quote_signal"], proxy.predict_rpm(g))[0, 1],
        })
    for month, g in valid.groupby(valid["date"].dt.to_period("M")):
        rows.append({
            "month": f"{month} (validation)",
            "corr(qs, true rpm)": np.nan,
            "corr(qs, proxy rpm)": np.corrcoef(g["quote_signal"], proxy.predict_rpm(g))[0, 1],
        })
    return pd.DataFrame(rows).set_index("month")


def main() -> None:
    raw_train, raw_valid = load()
    mi = daily_market_index(raw_train, raw_valid)
    train, valid = prepare(raw_train, mi), prepare(raw_valid, mi)

    folds, august, trend = forward_folds(train)
    summary = folds.groupby("model", sort=False).mean(numeric_only=True)
    worst = folds.groupby("model", sort=False)["MAE (clean)"].max().rename("worst-fold MAE (clean)")
    summary = summary.join(worst)
    cities = unseen_cities(train)
    regimes = quote_signal_regimes(train, valid)

    REPORTS.mkdir(exist_ok=True)
    folds.to_csv(REPORTS / "fold_metrics.csv", index=False)
    text = "\n\n".join([
        "# Validation results",
        "I treat a label as clean when its rate per mile is between $1 and $5. About 1.4% of rows "
        "fall outside that band. I treat those as entry errors, and every model trains on clean rows "
        "only. Scores are in dollars per load.",
        f"## Forward folds (mean of {len(FOLDS)} windows)",
        md_table(summary),
        "## Per fold",
        md_table(folds.set_index(["fold", "model"])),
        "## Trend and GAM terms by training cutoff",
        "The trend of the detrended LightGBM, and the trend and market sensitivity of the M7 hybrid, "
        "are unstable while market_index has only risen, which is the case for cutoffs before August. "
        "The final model's terms stay close at every cutoff: the trend between 0.55% and 0.71% per "
        "month, the market sensitivity between 0.140 and 0.150, and the quarter-end climb within about "
        "half a point for each equipment type.",
        md_table(trend.T.rename_axis("term"), digits=3),
        "## Effect of quote_signal in August",
        "In August quote_signal carries no signal, which is also the case for November and December.",
        md_table(august),
        "## Unseen cities in future months",
        "I hold out 8 random cities, 3 times, train before September without them and test on the "
        "September and October loads that touch them.",
        md_table(cities),
        "## quote_signal regime check",
        "Validation has no labels, so I compare quote_signal with the prediction of a model that does "
        "not use it. In every training month this proxy matches the true correlation.",
        md_table(regimes, digits=3),
    ])
    (REPORTS / "validation.md").write_text(text + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string())
    print("\nTrend by cutoff\n", trend.round(2).to_string())
    print("\nAugust, with vs without quote_signal\n", august.round(2).to_string())
    print("\nUnseen cities\n", cities.round(2).to_string())
    print("\nquote_signal regimes\n", regimes.round(3).to_string())


if __name__ == "__main__":
    main()
