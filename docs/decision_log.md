# Decision log

This log records every setup, data and modelling decision in this repo, why I made it, and the evidence behind it. I add a row whenever something changes.

The status column uses four values:

- Tested: I compared it against at least one alternative on the forward folds (or, for V1, on a second split), and the numbers are in the entry.
- Checked: a data diagnostic backs it, but I did not run a head-to-head model comparison.
- Assumed: a judgement call I have not benchmarked yet.
- Open: I tested it, the result is mixed, and I have not decided.

Unless I say otherwise, scores are mean MAE in dollars over the 5 forward folds, on rows with a plausible label (see C5). Re-running the detrended LightGBM with a different random seed moved this score by about $0.10. That comes from a single reseed, so I treat differences under about $0.30 as noise.

To reproduce the evidence:

| Script | What it produces | Time |
|---|---|---|
| `python src/diagnostics.py` | data checks (missing values, weights, coordinates, holidays, the quarter-end pattern, error breakdown) | ~10 s |
| `python src/evaluate.py` | model comparison, writes `reports/validation.md` | ~70 s |
| `python src/ablation.py` | one-change-at-a-time tests and the random-split check, writes `reports/feature_ablation.csv` and `reports/random_split_check.csv` | ~4 min |
| `python src/architectures.py` | model architecture comparison, including neural nets, writes `reports/architecture_comparison.csv` | ~5 min |
| `python src/tuning.py` | hand-tuning of the final model on training data only, writes `reports/tuning.csv` | ~30 s |
| `python src/improvements.py` | tests of the 7-day market average, the quarter-end ramp and the within-month market sensitivity, writes `reports/improvements.csv` | ~50 s |

The final model (M9) is a spline GAM with a quarter-end ramp and a market sensitivity estimated from movement within each month, plus a small LightGBM trained on what the GAM gets wrong. I reached it in three steps. The first model was a detrended LightGBM, and the feature ablations (C1 to C5, F5 to F9) ran on it. Its numbers below come from the 6-input version (after F5 and F6), which scores $56.26, and entries dated before that change say so. The second was the plain hybrid in M7, which scores $54.68. The third added F10 and M8, and it scores $37.56.

## Index

| ID | Decision | Status |
|---|---|---|
| P1 | Move the attachments into `data/` and `docs/` with the names the readme expects | Checked |
| P2 | Add scikit-learn and LightGBM to the scorer's `requirements.txt` | Assumed |
| P3 | Rewrite `readme.md` around the solution | Assumed |
| V1 | Validate with forward-in-time folds, not a random split | Tested |
| V2 | Also test on cities the model never saw | Checked |
| V3 | Report MAE on plausible labels as the main score, plus RMSE, MAPE and bias | Assumed |
| C1 | Negative weights are sign errors: take the absolute value | Tested |
| C2 | Leave missing weights empty and let LightGBM route them | Tested |
| C3 | Keep weights capped at 47,500 lb as they are | Checked |
| C4 | Fill missing market_index with that day's median | Tested |
| C5 | Drop labels outside $1 to $5 per mile from training | Tested (thresholds Assumed) |
| C6 | Use distance as given, including the 70-mile floor | Checked |
| F1 | Drop quote_signal | Tested |
| F2 | Use coordinates instead of city names | Tested |
| F3 | No month or day-of-year features (F10 is the exception) | Assumed |
| F4 | No holiday features | Checked |
| F5 | Drop day of week | Tested |
| F6 | Drop haversine distance and circuity | Tested |
| F7 | Do not add city load-balance features | Tested |
| F8 | Do not add a 7-day average of market_index | Tested |
| F9 | Keep weight and equipment as features | Tested |
| F10 | Add a quarter-end ramp per equipment type | Tested |
| M1 | Predict rate per mile, then multiply by distance | Tested |
| M2 | L1 (median) objective | Tested |
| M3 | Handle the upward drift with a linear trend outside the trees | Tested |
| M4 | One shared trend for all equipment types | Tested |
| M5 | Hand-tune inside the time folds, and keep the defaults | Tested |
| M6 | Pick the detrended model over the blend | Superseded by M7 |
| M7 | Architecture: spline GAM + small LightGBM | Tested |
| M8 | Estimate the market sensitivity from movement within each month | Tested |
| M9 | Final model: M7 with F10 and M8 | Tested |
| S1 | Build the December inputs from lookups | Checked |
| E1 | Where the remaining error is, before and after F10 | Checked |

## Project setup

### P1. File layout

- Decision: the email attachments arrived with hyphenated names in one folder. I moved them to `data/train_test.csv`, `data/validation.csv`, `data/validation_predictions_template.csv`, `data/december_chart_inputs.csv` and `docs/Freight_Rate_ML_Assessment.pdf`.
- Why: Spotter's readme, the assessment PDF and `score.py` all refer to those paths.

### P2. Dependencies

- Decision: I kept the scorer's three pinned packages (matplotlib, numpy, pandas) and added scikit-learn and LightGBM with version ranges, so one `requirements.txt` covers both the scorer and my code.

### P3. Readme

- Decision: I replaced Spotter's readme with one that gives the results, the run commands, how the solution works and what each file does, so a reviewer can start from one file. Spotter's brief stays in `docs/Freight_Rate_ML_Assessment.pdf`.

## Validation

### V1. Forward-in-time folds

- Decision: train on everything before a cutoff and test on the next two months. There are five cutoffs, in May, July, August, September and October, and the October cutoff tests October only.
- Why: the labelled data runs from January to October 2025, and the loads I have to price are in November and December.
- Evidence: a shuffled 5-fold split gives a different and misleading picture.

| Split | Model | Mean MAE |
|---|---|---|
| Random 5-fold | LightGBM + time index | 35.4 |
| Random 5-fold | same, plus quote_signal | 27.0 |
| Forward folds | LightGBM + time index | 67.9 |
| Forward folds | same, plus quote_signal | 97.7 |

  A random split halves the apparent error and says quote_signal helps by 24%, while forward folds show that it makes things 44% worse. The random split lets the model learn each month's quote_signal pattern from that same month, which it cannot do for November and December.

### V2. Unseen-city test

- Decision: hold out 8 random cities, 3 times. I train before September without any load that touches those cities, then test on the September and October loads that touch them.
- Why: 8 validation cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) never appear in training, and about 1,450 validation loads touch one of them.
- Evidence: the final model scores $39.7 here against $87 for the naive baseline. This is an extra check, so I did not compare it against a different design.

### V3. Metric

- Decision: MAE on plausible labels is the headline number. I also report RMSE, MAPE, WAPE, bias, and MAE and WAPE on all rows.
- Why: Spotter computes the final metric after submission and has not said which one it uses. MAE in dollars is the easiest to explain. MAE on all rows sits about $50 higher because of the label errors in C5.
- WAPE is the total absolute error divided by the total price, so within a fold it ranks models exactly as MAE does. I report it because it reads as a share of the price. The final model scores 1.59% on plausible labels, 3.76% on all rows and 1.67% on new cities, against 4.03% for the naive baseline (`reports/validation.md`).

## Cleaning

### C1. Negative weights

- Decision: take the absolute value.
- Evidence: 292 training rows have a negative weight. Their median is -31,822 lb against +31,494 lb for the rest, which is the same size distribution with the sign flipped.
- Alternatives: treating negatives as missing scored $56.4 against $56.3 for the absolute value. That is close to noise, but it points the same way as the distribution check.

### C2. Missing weight (300 train, 165 validation)

- Decision: leave them empty, and let LightGBM learn which side of each split the missing values should go to. In the final model only the LightGBM stage sees them empty. The GAM fills them with 31,500 lb, close to the median, because a linear model cannot take a missing value.
- Evidence: the values are missing at random. The share is 0.6% for every equipment type, and price residuals on those rows match the rest (-0.0014 against -0.0001 in log terms). No smarter fill exists, because nothing else predicts weight. Its correlation with distance is 0.003, and the spread within one route (7,683 lb) is almost the spread overall (7,992 lb), so a model-based fill would return the average.
- Alternatives: median fill scored $56.2 against $56.3, so the fill makes no difference.

### C3. Weight cap at 47,500 lb

- Decision: leave the 1,190 capped rows as they are.
- Evidence: the cap looks like a legal-limit clip. Capped loads price the same as loads between 40,000 and 47,499 lb (log residual +0.032 against +0.031), so the cap hides no extra effect.

### C4. Missing market_index (374 train, 249 validation)

- Decision: fill each gap with the median market_index of all loads on the same date, pooled across train and validation. The pool uses no labels.
- Evidence: market_index is close to a single daily number. Its spread within a day is only 0.025, and every date has at least 115 loads to take the median from. Rows with a missing value price like the rest.
- Alternatives: I tried replacing every row with its daily median to remove noise. It scored worse ($58.2), and so did keeping both values ($57.8). The small row-level deviation carries a little signal (correlation 0.06 with price), so I keep the raw value wherever it exists.

### C5. Implausible labels

- Decision: drop training rows priced below $1 or above $5 per mile. That is 329 low and 317 high, 1.35% of rows.
- Where the band comes from: price per mile has its 1st and 99th percentiles at $1.67 and $3.18, while the 0.1% and 99.9% points jump to $0.44 and $10.07, so the tails are a separate population. I picked $1 and $5 by eye inside that gap, which is why the exact thresholds are Assumed.
- Evidence for dropping: training on them scored $60.0 against $56.3, and the worst fold rose from $104 to $120. One result goes the other way. On the unseen-city test, keeping them scored $50.4 against $52.7. I went with the time folds because they match the real task more closely.
- Note: I cannot tell whether Spotter's own labels for November and December contain the same errors. If they do, no model can predict those rows.

### C6. Distance

- Decision: use the stated distance as given. I first added haversine distance as a separate feature and later dropped it (F6).
- Evidence: the coordinates are not real geography (Los Angeles sits at 28.6, -116.7), but they are self-consistent. Stated distance divided by the straight-line distance between the coordinates has a median of 1.18, and 98% of rows fall between 1.13 and 1.40. 48 training rows sit at exactly 70 miles, which looks like a floor. I inspected the 22 of them where the ratio exceeds 2. Their price per mile ($2.8 to $3.4) is normal for short hauls at the stated distance, so the labels follow the stated number.

## Features

### F1. quote_signal is dropped

- Decision: leave it out of the model.
- Evidence: it tracks price per mile almost perfectly, but its direction changes by month. The correlation is about +0.95 in January, February, March, June and September, about -0.98 in April, May, July and October, and zero in August. November and December have no labels, so I checked quote_signal against the prediction of a model that does not use it. That check reproduces the true correlation in every training month, and it reads 0.00 for November and -0.01 for December. In the months I have to predict, quote_signal is noise.
- Alternatives: adding it to the time-index model raised MAE from $67.9 to $97.7 (see V1 for what a random split would have said).

### F2. Coordinates instead of city names

- Decision: feed latitude and longitude for pickup and delivery, without city names.
- Evidence: adding city names as categories on top of the coordinates is a trade-off. It helps on known cities (forward folds $55.5 against $56.3) and hurts on new ones (unseen-city test $61.2 against $52.7). About 12% of validation loads touch a new city, so the two effects roughly cancel, and coordinates alone are simpler and degrade gracefully. They also matter a lot, since removing them raised MAE from $56.3 to $70.5 (see M7). They carry the city effect too, because the average price residual of a pickup city correlates -0.83 with its latitude.

### F3. No month or day-of-year features

- Decision: leave them out.
- Why: November and December never appear in training, so a tree would treat them like October. The drift goes through the trend in M3 instead.
- Exception: the quarter-end ramp in F10 is a calendar feature that does extrapolate, because December repeats a pattern the model has already seen in March, June and September.

### F4. No holiday features

- Decision: none.
- Evidence: daily price residuals around Memorial Day, July 4 and Labor Day show no bump beyond normal day-to-day movement (daily standard deviation 3.1%). Thanksgiving and Christmas are not in the training data, so the model could not learn them anyway.

### F5. Day of week (dropped on 2026-12-06)

- Decision: I removed it from the model inputs. The column is still computed, so the ablation can add it back.
- Evidence (9-input model): dropping it alone scored $56.15 against $56.34, which is within noise, and the unseen-city score improved from $54.2 to $53.0. market_index already has a strong weekly cycle (Monday 0.97, Thursday 1.16), so day of week was mostly redundant.

### F6. Haversine and circuity (dropped on 2026-12-06)

- Decision: I removed both from the model inputs. They are still computed for the diagnostics and the ablation.
- Evidence (9-input model): removing both alone scored $56.4, with no measurable change.
- Check after the change: adding day of week back scores $56.4, and adding haversine and circuity back scores $56.1, both within noise.
- After dropping F5 and F6 together and retraining, the detrended model scored $56.26 against $56.34 before. It runs on 6 inputs instead of 9 at the same accuracy. The inputs are distance, the four coordinates, equipment, weight and market_index, plus the day counter, which is used only for the trend.

### F7. City load balance

- Decision: not added.
- Idea: cities that ship out more than they receive usually charge more for outbound loads. I computed the log ratio of outbound to inbound load counts per city, using no labels.
- Evidence: the correlation with the price residual is about 0.04, and the score was $56.1, so there is no real gain.

### F8. 7-day average of market_index (rejected on 2026-12-07)

- Decision: not added.
- Evidence on the detrended LightGBM: the mean was $56.0 against $56.3, and the worst fold improved from $104.0 to $98.5. The October fold got worse, though, from $34.4 to $38.2.
- Evidence on the M7 hybrid, with the protocol from M5: as an input to the LightGBM stage it passed the tuning windows ($63.19 against $64.60), then did worse on September to October ($53.47 against $51.20) and on new cities ($55.35 against $53.16). As a straight line in the GAM it scored $92.41 on the tuning windows, with a worst window of $180.

### F9. Weight and equipment

- Decision: keep both.
- Evidence: dropping weight raised MAE from $56.3 to $77.1, the largest effect of any single feature I tested. Price per mile rises steadily with weight, from about 5% below average under 10,000 lb to about 3% above average over 40,000 lb. Equipment sets the base price per mile, with medians of $2.05 for Dry Van, $2.22 for Flatbed and $2.31 for Reefer.

### F10. Quarter-end ramp (added on 2026-12-07)

- Decision: add a feature that is 0 outside the last month of each quarter and climbs from about 0 to 1 through March, June, September and December (day of month divided by days in the month). The GAM gives it one straight line per equipment type.
- How I found it: E1 showed Flatbed under-predicted in both folds I checked, so I looked at the GAM's residuals by month and equipment type. Flatbed sits 1.6 to 2.2 points above Dry Van in March, June and September, and 0.6 to 1.0 points below it in every other month. Inside those three months the gap grows week by week (0.1, 1.0, 2.2 and 3.9 points), and it resets when the next quarter starts. In the last week of each quarter it is +4.1, +4.2 and +4.2 points, and in the first week of the next quarter it is -0.9, -1.1 and -0.9. All three equipment types climb, and Flatbed climbs the most.
- What the model learns: from the first to the last day of a quarter-end month, prices climb about 2.5% for Dry Van, 7.7% for Flatbed and 4.8% for Reefer in the final fit. The estimates barely move across cutoffs. A model trained before May, which has only seen March, already learns 2.2%, 7.4% and 4.5%, and across the five cutoffs each estimate stays within about half a point (`reports/validation.md`, terms by training cutoff).
- Shape check on held-out data: I compared the final model's median error in the last week of each held-out quarter-end month with the first week (`src/diagnostics.py`). The difference is +0.3 to +0.6 points in June and -0.3 to 0.0 points in September, so the straight line fits the held-out climb to within 0.6 points, with no consistent bend to correct.
- Evidence on the M7 hybrid: the 5-fold mean fell from $54.68 to $38.66, the worst fold from $98.3 to $43.4, and new cities from $53.16 to $40.47. Folds 1 and 3 match the real task most closely, because each one tests a quarter-end month (June, September) that its training data never contained. With F10 and M8 together they score $37.05 and $37.20, against $43.82 and $46.07 before.
- It also explains the July-cutoff weak spot in M3. That model trained right up to the late-June climb, and the M7 hybrid's trend absorbed the spike at 1.30% per month. The final model puts the July-cutoff trend at 0.71%, and the fold falls from $98.3 to $43.4 with the ramp alone and to $37.8 with M8.
- Day of quarter as an extra LightGBM input added nothing on top of the ramp ($38.59 against $38.66). As the only quarter feature, in the LightGBM stage, it scored $47.85, so a straight line in the GAM captures the climb better than trees do.
- Caveats:
  - I found the pattern by looking at residuals from all ten months, so the folds are not a blind test of the idea. What they do show is that a ramp learned from earlier quarters predicts a later one.
  - The October-only fold got worse, from $34.00 to $38.47 with the ramp alone and $38.12 with M8, and the final model under-predicts it by 1.0%. In the final GAM's residuals, October sits 0.3 to 0.4 points above the fit for every equipment type, and other months swing between -0.8 and +0.7 points in the same way, so it looks like month-to-month market movement rather than a pattern. Split by test month, the ordinary months May, August and October (fold 4) are no worse than with the M7 hybrid, so the cost is limited to this one fold.
  - December is a single quarter-end that the model has not seen. If the climb does not repeat, December is over-predicted by about half the climb on average, which is about 1.3% for Dry Van, 4.0% for Flatbed and 2.5% for Reefer.

## Model

### M1. Target is rate per mile

- Decision: predict price per mile, then multiply by distance to get dollars.
- Evidence: distance alone correlates 0.91 with price, so per-mile prices are much more stable. Predicting dollars directly scored $60.6 against $56.3, and $74.3 against $52.7 on new cities.

### M2. L1 objective

- Decision: LightGBM with an L1 (median) loss, in both the detrended model and the residual stage of the final model.
- Why: it is robust to the label errors that survive C5.
- Evidence: Huber loss scored about the same in an early three-fold test ($67.8 against $66.9). In the final model, switching the residual stage to L2 loss cost $1.15 on the tuning windows (M5).

### M3. Linear trend outside the trees

- Decision: estimate a log-linear drift in price per mile, net of market_index, distance and equipment. I divide it out before training LightGBM and multiply it back in when predicting. In the GAM models a straight line for time does the same job (M7).
- Why: prices drift up about 0.6% a month beyond what market_index explains, and trees cannot extrapolate. With no time feature, the model under-predicts recent months by 3% to 5%. With a raw time index, it repeats the last level it saw, which helps some folds and badly hurts others.
- Evidence (mean / worst fold):

| Model | Mean | Worst |
|---|---|---|
| LightGBM, no time feature | 81.5 | 111.6 |
| LightGBM + time index | 67.9 | 106.5 |
| Blend of detrended and no-time | 55.2 | 77.2 |
| LightGBM + linear trend (first choice) | 56.3 | 104.0 |
| Spline GAM + small LightGBM (M7) | 54.7 | 98.3 |
| Final model (M9) | 37.6 | 38.1 |

- Trend estimate by training cutoff: 1.13% (May), 1.34% (July), 0.69% (August), 0.50% (September) and 0.67% (October) per month. The detrended model, trained through October, uses 0.64%. The M7 hybrid's time line, trained on the same rows, comes out at 0.63%, and the final model's at 0.58%.
- Weak spot: the July-cutoff fold scored $104. A steep trend alone does not explain it, since the May cutoff was also steep (1.13%) and was the best fold. Up to June, market_index and time both only rose, so the regression credited the time trend with most of the climb. It estimated the price sensitivity to market_index at 0.09, against 0.15 to 0.18 at the September and final cutoffs. Then the market fell in July and August, and a model that under-weights market_index cannot follow it down. F10 and M8 fixed this fold, which the final model scores at $37.8.

### M4. One shared trend

- Decision: a single trend for all equipment.
- Evidence: separate trends come out almost identical (Dry Van 0.62%, Flatbed 0.69%, Reefer 0.65% per month) and scored $56.4.

### M5. Hand-tuning inside the time folds (2026-12-07)

- Decision: keep the default settings. The GAM uses 8 spline knots and a ridge penalty of 0.001. The LightGBM stage uses 300 trees, a learning rate of 0.05, 15 leaves, at least 40 rows per leaf, 80% row and column sampling, L1 loss and full weight on its correction.
- How I avoided leakage: `src/tuning.py` reads `train_test.csv` only, so the validation file is never opened, and the daily market_index medians come from training dates alone. I tune on three forward windows that all end before 1 September, with training cutoffs in May, June and July, each tested on the next two months. September and October are scored only for the defaults and the final settings. That window is not a clean holdout, though, because it is fold 4 of the comparisons in M7 and F10, which I had already seen.
- What I tried: 14 changes, one knob at a time. They cover spline knots (5, 12, 16), the ridge penalty (1, 10), the number of trees (150, 600), leaves (7, 31), minimum rows per leaf (100, 300), the weight on the LightGBM correction (0.5, 0.75) and L2 loss for the residual stage. Before running it, I set the bar at a gain of more than $0.30 on the tuning windows.
- Result on the M7 hybrid (`reports/tuning_m7_hybrid.csv`, saved from an earlier version of `src/tuning.py` that tuned the M7 hybrid; the current script no longer writes it): nothing cleared the bar. The defaults scored $64.60 on the tuning windows, and the best change (31 leaves) scored $64.49, a gain of $0.11. Halving the LightGBM correction cost $0.60, and L2 loss cost $1.76.
- Result on the final model (`reports/tuning.csv`): nothing cleared the bar either. The defaults score $37.42, and the best changes (600 trees, or 31 leaves) score $37.22, a gain of $0.20. Halving the correction costs $0.70, and L2 loss costs $1.15.
- Reading: the settings sit on a flat optimum. The large gains came from structure I found in the data (F10, M8), not from settings.
- The detrended LightGBM was never tuned (900 trees, learning rate 0.03, 63 leaves, at least 40 rows per leaf). A much smaller version (300 trees, 15 leaves) scored $57.3 against $56.3.

### M6. Detrended model over the blend (superseded by M7)

- Decision at the time: ship the detrended model.
- Evidence (9-input model, before F5 and F6): the detrended model won 4 of 5 folds, including both later cutoffs (August: $46 against $61; October: $35 against $49), with near-zero bias on recent folds.
- Update with the 6-input model: the blend now has the better mean ($55.2 against $56.3) and the better worst fold ($77 against $104). I still preferred the detrended model for two reasons. The blend scores $77.2 on new cities against $52.7, and it under-predicts the three most recent folds by 1.6% to 3.2%. Both point at its no-time half, which cannot follow the drift.

### M7. Architecture: spline GAM + small LightGBM (2026-12-07)

- Question: is detrended LightGBM the best architecture, and can a simpler one match it?
- Candidates, all scored on the same 5 forward folds and the unseen-city test. The time column covers all 8 fits (5 folds and 3 city repeats). Only the first row has F10 and M8.

| Model | Mean | Worst | New cities | Seconds for 8 fits |
|---|---|---|---|---|
| Final model (M9): the small hybrid with F10 and M8 | 37.6 | 38.1 | 39.7 | 4.4 |
| Hybrid: spline GAM + full LightGBM (900 trees) | 54.4 | 98.1 | 53.6 | 13.5 |
| Hybrid: spline GAM + small LightGBM (300 trees, 15 leaves) | 54.7 | 98.3 | 53.2 | 3.7 |
| Blend: detrended + no-time LightGBM | 55.2 | 77.2 | 77.2 | 30.6 |
| Detrended LightGBM (first choice) | 56.3 | 104.0 | 52.7 | 12.2 |
| Spline GAM alone (no trees) | 56.9 | 102.3 | 53.5 | 0.9 |
| Detrended LightGBM, small | 57.3 | 104.0 | 53.7 | 2.5 |
| Neural net (64-32), detrended | 58.6 | 98.9 | 55.0 | 64.0 |
| Neural net (128-64-32), detrended | 61.0 | 103.8 | 56.2 | 79.0 |
| Detrended LightGBM, no coordinates | 70.5 | 109.7 | 71.2 | 12.3 |
| Neural net (64-32), raw time input | 138.0 | 318.8 | 84.2 | 74.7 |
| LightGBM with linear leaves + time index | 156.9 | 208.5 | 166.7 | 24.1 |

- What the spline GAM is: a linear model on log price per mile. It fits smooth curves for distance, weight and the four coordinates, straight lines for log market_index and time, and one offset per equipment type. Because time is a straight line, it extrapolates the drift with no extra step. Trained on all clean labels, its coefficients come out at 0.63% per month for the trend and 0.15 for market sensitivity, which matches M3.
- What the hybrid is: the same GAM, followed by a small LightGBM trained on what the GAM gets wrong. The GAM carries the smooth and time-dependent part, and the trees pick up interactions. It has the same two-stage shape as the detrended model, with a richer first stage and a smaller second stage.
- Reading the table:
  - The small hybrid beats the detrended model on 4 of 5 folds and cuts the worst fold from $104 to $98. It loses fold 4 by $0.27 and the unseen-city test by $0.50 ($53.2 against $52.7), and about 12% of validation loads touch a new city. It also trains about 3 times faster.
  - The GAM alone gets within $0.60 of the detrended model with no trees at all. It is the simplest model that holds up and the easiest to explain in a presentation.
  - LightGBM with linear leaves fails badly, so letting trees extrapolate time is not a fix.
  - Neural nets do not earn their cost. The best one ($58.6) loses to the GAM alone ($56.9), and the bigger one is worse ($61.0). None of these models had an input that could express the quarter-end climb (F10), so extra capacity had nothing to work with. Given the raw time as an input, a neural net extrapolates wildly (worst fold $319). They are also slower, need input scaling and tuning, and are harder to explain, so I count them as overkill here.
  - Before F10 and M8, every time-aware model struggled on the July-cutoff fold (M3 weak spot). The blend was the only exception, and it paid for that on new cities.
- Decision: I switched to the small hybrid, and M9 builds on it. In a one-off check, its validation predictions correlated 0.99994 with those of the detrended model and differed by $10.80 per load on average.

### M8. Market sensitivity from movement within each month (added on 2026-12-07)

- Decision: estimate the market sensitivity first, in a GAM that has one offset per calendar month, so only movement inside each month (such as market_index's weekly cycle) identifies it. I then hold it fixed and fit the rest of the GAM, including the trend.
- Why: in M3, the trend and the market sensitivity trade off against each other when the training window is short. Up to June both only rose, and the July-cutoff model put the market sensitivity at 0.097, against 0.15 to 0.18 later. Month offsets remove the slow movement that the two share.
- Evidence: in the final model the estimate stays between 0.140 and 0.150 across the five cutoffs, and it is 0.138 in the final fit, while the M7 hybrid's ranged from 0.097 to 0.175. Alone on the M7 hybrid it cut the mean from $54.68 to $46.63 and the worst fold from $98.3 to $57.9. On top of the ramp it passed the tuning windows ($37.42 against $39.33) and helped on September to October ($37.67 against $38.27) and on new cities ($39.72 against $40.47).
- What it buys: stability more than accuracy. Fold by fold against the ramp alone it changes the error by +$0.52, -$5.64, +$0.58, -$0.60 and -$0.35. Almost all of the gain is the July-cutoff fold, which is the case it was built for, and the 5 folds now sit between $37.05 and $38.12.

### M9. Final model (2026-12-07)

- What it is: the small hybrid from M7 with F10 and M8 switched on. The GAM has smooth curves for distance, weight and the four coordinates, a straight line for time (0.58% per month in the final fit), the market sensitivity from M8 (0.138), the quarter-end ramp per equipment type and one offset per equipment type. A small LightGBM (300 trees, 15 leaves) then learns what the GAM gets wrong. In code it is `models.final_model()`.
- Scores: $37.56 mean over the 5 folds (WAPE 1.59%), $38.12 on the worst fold and $39.72 on new cities, with a bias between -1.0% and +0.8%. That is 31% below the M7 hybrid and 33% below the detrended LightGBM.
- The GAM alone, with the same terms and no trees, scores $38.43, $39.84 and $39.05. The trees earn $0.87 on the folds and cost $0.67 on new cities. About 88% of validation loads touch only known cities, so I keep the trees, and I use the GAM alone as the explainable reference in the report.
- Tuning (M5) left its settings unchanged.
- In a one-off check against the M7 hybrid, its validation predictions move by less than 1% in November and climb through December, with median changes of +1.5% for Dry Van, +5.4% for Flatbed and +3.1% for Reefer over the last eleven days, as F10 says they should.

## Submission

### S1. December chart inputs

- Decision: the chart file only has city names, distance, equipment, weight and date. I add coordinates from the city table and market_index from the daily median in validation.csv, which covers every December date.
- Result: the final model predicts $830 to $874. The M7 hybrid predicted $834 to $858, and the detrended model $836 to $864 after F5 and F6. The weekly wiggle comes from market_index's own weekly cycle, since day of week is no longer an input, and the upward slope comes from the trend and the quarter-end climb. The line rises from $830 on 1 December to $874 on 31 December. For comparison, Dry Van loads from Lexington to Fort Wayne cost $778 to $864 in September and October.

## Error analysis

### E1. Where the remaining error is

- Before F10, on the detrended LightGBM: on the September to October fold the typical load-level error was about 3.2%. The part shared by all loads on the same day was 11% to 15% of the error variance, and a perfect daily level would have cut MAE from $50.9 to $39.2 on that fold and from $47.3 to $39.0 on the August to September fold. Flatbed was under-predicted by about 0.9% and Dry Van over-predicted by about 0.3% in both folds, and a separate trend per equipment type (M4) did not fix it. None of the 13 one-change variants improved the score by more than $1.
- I concluded then that the remaining error was mostly noise and that extra features were unlikely to help much. That was wrong. The equipment pattern was the quarter-end climb (F10), and I found it only when I looked at residuals by month and equipment type.
- After F10 and M8, on the final model: the typical error is about 3.0%. The shared daily part is down to 0.7% to 4.6% of the error variance, and a perfect daily level would cut MAE only from $37.7 to $35.0 (September to October) and from $37.2 to $34.6 (August to September). The gap between equipment types is within 0.3 points. The final model already scores below what a perfect daily level would have given the old one.
- Conclusion: what is left is mostly load-to-load variation within a day, and I have not found structure in it. Given how F10 turned up, I treat that as a statement about what I have checked, not proof that nothing is left. With December labels, I would look for calendar patterns at the level of weeks and holidays first.

## Open questions

1. Does Spotter's metric include the implausible labels? That decides whether C5 matters for the final score.
2. December is a single quarter-end the model has not seen (F10), and it includes Christmas and New Year, which the training data does not contain.
3. The final model under-predicts the October-only fold by 1.0% (F10).
4. The ablations (C1 to C5, F5 to F9) ran on the detrended LightGBM, and I have not re-run them on the final model.
