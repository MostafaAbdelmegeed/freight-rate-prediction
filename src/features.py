"""Loading, cleaning and feature engineering shared by evaluation and training."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START = pd.Timestamp("2025-01-01")
EARTH_RADIUS_MILES = 3958.8

# quote_signal is left out on purpose: see src/evaluate.py (regime check).
# City names are left out because 8 validation cities never appear in training.
# dow, haversine and circuity are still computed (diagnostics and ablation use them) but are
# not model inputs: they added nothing measurable (docs/decision_log.md, F5 and F6).
FEATURES = [
    "distance",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "equipment",
    "weight",
    "market_index",
    "t_days",
]

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# Labels with a rate per mile outside this band are entry errors (about 1.4% of rows).
RPM_BAND = (1.0, 5.0)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    return train, valid


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """market_index is a daily series (within-day std ~0.025), so the per-date median recovers it."""
    pooled = pd.concat([f[["date", "market_index"]] for f in frames])
    return pooled.groupby("date")["market_index"].median()


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """Each city has exactly one coordinate pair, so pickup and delivery columns give a lookup."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            parts.append(
                f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            )
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def prepare(df: pd.DataFrame, market_index: pd.Series) -> pd.DataFrame:
    out = df.copy()
    # Negative weights mirror the positive distribution and carry the same rate: a sign error.
    out["weight"] = out["weight"].abs()
    out["market_index"] = out["market_index"].fillna(out["date"].map(market_index))
    out["haversine"] = haversine(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["circuity"] = out["distance"] / out["haversine"]
    out["dow"] = out["date"].dt.dayofweek
    out["t_days"] = (out["date"] - START).dt.days
    # Prices climb through the last month of each quarter (docs/decision_log.md, F10): 0 outside
    # those months, then day of month / days in month, so 1 on the last day of the quarter.
    quarter_end = out["date"].dt.month % 3 == 0
    out["quarter_end_ramp"] = np.where(quarter_end, out["date"].dt.day / out["date"].dt.days_in_month, 0.0)
    out["equipment"] = pd.Categorical(out["equipment"], categories=EQUIPMENT)
    if "posted_rate" in out:
        out["rpm"] = out["posted_rate"] / out["distance"]
        out["clean_label"] = out["rpm"].between(*RPM_BAND)
    return out
