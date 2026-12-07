"""Data checks behind the cleaning and feature decisions in docs/decision_log.md.

Run: python src/diagnostics.py   (about 10 seconds; prints only)
"""
import numpy as np
import pandas as pd

from evaluate import FOLDS
from features import daily_market_index, load, prepare
from models import FINAL, HybridGAM, SplineGAM, TrendGBM, final_model


def structural_residual(df: pd.DataFrame) -> pd.Series:
    """log(rpm / median rpm for the same equipment and distance decile)."""
    band = pd.qcut(df["distance"], 10, labels=False)
    median = df.groupby([df["equipment"], band], observed=True)["rpm"].transform("median")
    return np.log(df["rpm"] / median)


def main() -> None:
    raw_train, raw_valid = load()
    mi = daily_market_index(raw_train, raw_valid)
    train = prepare(raw_train, mi)
    clean = train[train["clean_label"]].copy()
    clean["res"] = structural_residual(clean)

    print("== Labels")
    print(f"rpm < 1: {(train['rpm'] < 1).sum()}, rpm > 5: {(train['rpm'] > 5).sum()} of {len(train):,}")

    print("\n== Weight")
    raw_w = raw_train.loc[clean.index, "weight"]
    print(f"missing: train {raw_train['weight'].isna().sum()}, validation {raw_valid['weight'].isna().sum()}")
    print("missing share by equipment:",
          raw_train.groupby("equipment")["weight"].apply(lambda s: round(s.isna().mean(), 4)).to_dict())
    print(f"residual, missing vs present: {clean['res'][raw_w.isna()].mean():.4f} vs {clean['res'][raw_w.notna()].mean():.4f}")
    neg = raw_train["weight"] < 0
    print(f"negative: {neg.sum()} rows, median {raw_train.loc[neg, 'weight'].median():,.0f} "
          f"(positive median {raw_train.loc[~neg, 'weight'].median():,.0f})")
    w = clean.dropna(subset=["weight"])
    print(f"corr(weight, distance) {np.corrcoef(w['weight'], w['distance'])[0, 1]:.3f}; "
          f"std overall {w['weight'].std():,.0f} vs within route {w.groupby(['pickup', 'delivery'])['weight'].std().mean():,.0f}")
    bands = pd.cut(w["weight"], [0, 10_000, 20_000, 30_000, 40_000, 47_499, 47_500])
    print("residual by weight band:", w.groupby(bands, observed=True)["res"].mean().round(4).tolist())
    print(f"rows at the 47,500 cap: {(w['weight'] == 47_500).sum()}")

    print("\n== market_index")
    dev = raw_train.loc[clean.index, "market_index"] - clean["date"].map(mi)
    ok = dev.notna()
    print(f"missing: train {raw_train['market_index'].isna().sum()}, validation {raw_valid['market_index'].isna().sum()}")
    print(f"within-day std {dev.std():.4f}; corr(within-day deviation, residual) {np.corrcoef(dev[ok], clean['res'][ok])[0, 1]:.3f}; "
          f"corr(daily median, residual) {np.corrcoef(clean['date'].map(mi), clean['res'])[0, 1]:.3f}")
    print("daily median by day of week:", mi.groupby(mi.index.dayofweek).mean().round(3).to_dict())
    print(f"rows per date, minimum: {train.groupby('date').size().min()}")

    print("\n== Distance and coordinates")
    print("distance / haversine quantiles:", clean["circuity"].quantile([0.01, 0.5, 0.99]).round(3).to_dict())
    print(f"rows at the 70-mile floor: train {(train['distance'] == 70).sum()}, validation {(raw_valid['distance'] == 70).sum()}")
    city_res = clean.groupby("pickup")["res"].mean()
    lat = clean.groupby("pickup")["pickup_lat"].first()
    print(f"pickup-city residual spread {city_res.std():.4f}; corr with latitude {np.corrcoef(city_res, lat)[0, 1]:.3f}")
    unseen = (set(raw_valid["pickup"]) | set(raw_valid["delivery"])) - (set(raw_train["pickup"]) | set(raw_train["delivery"]))
    print(f"validation cities never seen in training: {sorted(unseen)}")

    print("\n== Holidays (mean daily residual, 4 days either side)")
    daily = clean.groupby("date")["res"].mean()
    for day in ["2025-05-26", "2025-07-04", "2025-09-01"]:
        d = pd.Timestamp(day)
        print(day, daily.loc[d - pd.Timedelta(days=4): d + pd.Timedelta(days=4)].round(3).tolist())
    print(f"daily residual std {daily.std():.4f}")

    print("\n== Quarter-end pattern (residuals of the spline GAM without the ramp, fitted on all clean rows)")
    gam = clean.assign(res_gam=100 * (np.log(clean["rpm"]) - SplineGAM().fit(clean).predict_log(clean)))
    by_month = gam.groupby([gam["date"].dt.month, "equipment"], observed=True)["res_gam"].median().unstack()
    print("median residual % by month:\n", by_month.round(2).T.to_string())
    quarter_end = gam[gam["date"].dt.month.isin([3, 6, 9])]
    week = pd.cut(quarter_end["date"].dt.day, [0, 7, 14, 21, 31], labels=["days 1-7", "8-14", "15-21", "22-31"])
    gap = quarter_end.groupby([week, "equipment"], observed=True)["res_gam"].median().unstack()
    print("Flatbed minus Dry Van inside Mar, Jun, Sep:", (gap["Flatbed"] - gap["Dry Van"]).round(2).to_dict())
    for start in ["2025-04-01", "2025-07-01", "2025-10-01"]:
        s = pd.Timestamp(start)
        around = gam[(gam["date"] >= s - pd.Timedelta(days=7)) & (gam["date"] < s + pd.Timedelta(days=7))]
        side = np.where(around["date"] < s, "last week of quarter", "first week of next")
        g = around.groupby([side, "equipment"], observed=True)["res_gam"].median().unstack()
        print(start, (g["Flatbed"] - g["Dry Van"]).round(2).to_dict())
    after = 100 * (np.log(clean["rpm"]) - SplineGAM(**FINAL).fit(clean).predict_log(clean))
    by_month = after.groupby([clean["date"].dt.month, clean["equipment"]], observed=True).median().unstack()
    print("after the ramp (final GAM), median residual % by month:\n", by_month.round(2).T.to_string())

    print("\n== MAE by test month, M7 hybrid against the final model (forward folds)")
    print("with the final model's median log error (points) in held-out quarter-end months, last week minus first week")
    for start, end in FOLDS:
        fit = train[(train["date"] < start) & train["clean_label"]]
        test = train[(train["date"] >= start) & (train["date"] < end) & train["clean_label"]]
        pred = {name: make().fit(fit).predict_rpm(test) * test["distance"]
                for name, make in {"M7 hybrid": HybridGAM, "final": final_model}.items()}
        err = pd.DataFrame({name: (p - test["posted_rate"]).abs() for name, p in pred.items()})
        print(f"trained before {start}:", err.groupby(test["date"].dt.month).mean().round(2).to_dict("index"))
        quarter_end = test["quarter_end_ramp"] > 0
        if quarter_end.any():
            log_err = 100 * np.log(test["posted_rate"] / pred["final"])[quarter_end]
            day = test.loc[quarter_end, "date"].dt.day
            first = log_err[day <= 7].groupby(test["equipment"], observed=True).median()
            last = log_err[day >= 22].groupby(test["equipment"], observed=True).median()
            print("  quarter-end ramp shape, last week minus first:", (last - first).round(2).to_dict())

    print("\n== Where the remaining error is")
    for name, make in {"detrended LightGBM": TrendGBM, "final model": final_model}.items():
        for start, end in [("2025-08-01", "2025-10-01"), ("2025-09-01", "2025-11-01")]:
            model = make().fit(train[(train["date"] < start) & train["clean_label"]])
            test = train[(train["date"] >= start) & (train["date"] < end) & train["clean_label"]].copy()
            pred = model.predict_rpm(test) * test["distance"]
            log_err = np.log(test["posted_rate"] / pred)
            day_part = log_err.groupby(test["date"]).transform("mean")
            mae = np.abs(test["posted_rate"] - pred).mean()
            mae_fixed = np.abs(test["posted_rate"] - pred * np.exp(day_part)).mean()
            under = (100 * log_err.groupby(test["equipment"], observed=True).median()).round(2).to_dict()
            print(f"{name}, test {start[:7]}..{end[:7]}: log-error std {log_err.std():.4f}, daily part "
                  f"{100 * day_part.var() / log_err.var():.1f}% of variance; MAE {mae:.1f} -> {mae_fixed:.1f} "
                  f"with a perfect daily level; median under-prediction % by equipment {under}")


if __name__ == "__main__":
    main()
