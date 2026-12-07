# Freight rate prediction

This repository predicts the posted rate of truckload freight. The model trains on 48,000 labelled loads from January to October 2025 and predicts the 12,000 loads of November and December 2025 in `data/validation.csv`, plus the fixed December chart. It is my solution to Spotter's Machine Learning Engineer assessment, and the brief is in `docs/Freight_Rate_ML_Assessment.pdf`.

The final model is a spline GAM on log rate per mile, followed by a small LightGBM trained on what the GAM gets wrong. On five forward-in-time folds it misses by $37.56 per load on average, which is 1.6% of the price.

- `docs/report.pdf` covers the validation approach, the results and the December chart.
- `docs/decision_log.md` records every decision, the evidence behind it and the script that produces that evidence.
- `validation_predictions.csv` holds the 12,000 predictions.

## Results

| Model | Mean MAE, 5 folds | Worst fold | New cities | WAPE |
|---|---|---|---|---|
| Naive: median rate per mile by equipment and distance band | $95.80 | $151.05 | $87.09 | 4.03% |
| LightGBM with a linear trend outside the trees | $56.26 | $103.96 | $52.67 | 2.38% |
| Final model | $37.56 | $38.12 | $39.72 | 1.59% |

MAE is in dollars per load, on loads with a plausible label (a rate per mile between $1 and $5). The new-city test trains without 8 random cities and scores the loads that touch them. WAPE is the total absolute error as a share of the total price.

## Run it

The code was tested with Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python src/train.py             # fits the final model and writes both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`train.py` writes `validation_predictions.csv` and fills the `predicted_rate` column of `data/december_chart_inputs.csv`. `score.py` is Spotter's scorer, unchanged. It checks both files and draws the December chart in `scorer_results/candidate_december.png`.

To rerun the comparison behind the results table, run `python src/evaluate.py`. It takes about 80 seconds and writes `reports/validation.md` and `reports/fold_metrics.csv`.

## How it works

### Validation

The task is a forecast, so I never shuffle the data. Each fold trains on every load before a cutoff and tests on the next two months, with cutoffs on 1 May, 1 July, 1 August, 1 September and 1 October 2025. A random split would have halved the error and made quote_signal look useful, when it makes the model 44% worse. Eight validation cities never appear in training, so a second test holds out random cities. I tuned settings only on windows that end before 1 September.

### Model

Price per mile is much steadier than price per load, so the model predicts rate per mile and multiplies it by distance. It has two stages:

1. A spline GAM on log rate per mile, with smooth curves for distance, weight and the pickup and delivery coordinates, straight lines for time and market_index, a quarter-end climb for each equipment type, and one offset per equipment type. Straight lines extrapolate into November and December, which trees cannot do.
2. A small LightGBM (300 trees, 15 leaves, L1 loss) trained on the GAM's log errors.

Two findings carry most of the accuracy. Prices climb through the last month of every quarter and drop when the next quarter starts, by about 2.5% for Dry Van, 8% for Flatbed and 5% for Reefer, and December is a quarter-end month. The market sensitivity is estimated only from movement inside each calendar month, so the time trend and the market cannot trade off against each other.

### Data cleaning

- Labels below $1 or above $5 per mile (646 rows, 1.35%) are treated as entry errors and left out of training.
- Negative weights (292 rows) mirror the positive ones, so the model uses the absolute value.
- Missing market_index values get the median of all loads on the same date.
- quote_signal is dropped, because its relationship with price flips direction from month to month.
- City names are not used. Coordinates let the model price the 8 validation cities that training never saw.

## Code

The pipeline:

| File | What it does |
|---|---|
| `src/features.py` | Loading, cleaning and features, including the quarter-end ramp |
| `src/models.py` | The baseline, the candidate models, the spline GAM and the final model (`final_model()`) |
| `src/evaluate.py` | Forward folds, the new-city test and the model comparison |
| `src/train.py` | Final fit and both prediction files |

The experiments behind the report and the decision log:

| File | What it checks | Time |
|---|---|---|
| `src/diagnostics.py` | Data checks behind the cleaning, the quarter-end pattern and the error breakdown (prints only) | ~10 s |
| `src/ablation.py` | One-change-at-a-time feature tests and the random-split check | ~4 min |
| `src/architectures.py` | Model architectures, including neural nets | ~5 min |
| `src/tuning.py` | Hand-tuning on training windows only | ~30 s |
| `src/improvements.py` | The quarter-end ramp, the within-month market sensitivity and a 7-day market average | ~50 s |

The experiments write their tables to `reports/`. The data files in `data/` and `score.py` come with the assessment.
