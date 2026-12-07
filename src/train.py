"""Fit the final model (models.final_model) on all clean labels and write both submission files.

Run: python src/train.py
Writes validation_predictions.csv and fills predicted_rate in data/december_chart_inputs.csv.
"""
import numpy as np
import pandas as pd

from features import DATA, ROOT, city_coordinates, daily_market_index, load, prepare
from models import final_model, readable_effects

DECEMBER = DATA / "december_chart_inputs.csv"


def december_frame(raw_train, raw_valid, market_index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The chart file has no coordinates or market index, so both are looked up.

    Coordinates come from the city table. market_index comes from the per-date median in
    validation.csv, which covers every December date.
    """
    original = pd.read_csv(DECEMBER)
    df = original.copy()
    df["date"] = pd.to_datetime(df["date"])
    coords = city_coordinates(raw_train, raw_valid)
    for side in ("pickup", "delivery"):
        df[f"{side}_lat"] = df[side].map(coords["lat"])
        df[f"{side}_lon"] = df[side].map(coords["lon"])
    df["market_index"] = df["date"].map(market_index)
    if df[["pickup_lat", "delivery_lat", "market_index"]].isna().any().any():
        raise SystemExit("December inputs could not be completed (missing city or date).")
    return original, prepare(df, market_index)


def main() -> None:
    raw_train, raw_valid = load()
    mi = daily_market_index(raw_train, raw_valid)
    train, valid = prepare(raw_train, mi), prepare(raw_valid, mi)

    model = final_model().fit(train[train["clean_label"]])
    print(", ".join(f"{k} {v:.3f}" for k, v in readable_effects(model.gam).items()))

    valid["predicted_rate"] = (model.predict_rpm(valid) * valid["distance"]).round(2)
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left")
    if out["predicted_rate"].isna().any() or len(out) != len(template):
        raise SystemExit("Some validation loads did not get a prediction.")
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"Wrote {len(out):,} predictions to validation_predictions.csv")

    original, december = december_frame(raw_train, raw_valid, mi)
    original["predicted_rate"] = np.round(model.predict_rpm(december) * december["distance"], 2)
    original.to_csv(DECEMBER, index=False)
    print(
        "Filled December chart inputs: "
        f"${original['predicted_rate'].min():,.0f} to ${original['predicted_rate'].max():,.0f}"
    )


if __name__ == "__main__":
    main()
