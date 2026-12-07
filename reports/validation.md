# Validation results

I treat a label as clean when its rate per mile is between $1 and $5. About 1.4% of rows fall outside that band. I treat those as entry errors, and every model trains on clean rows only. Scores are in dollars per load.

## Forward folds (mean of 5 windows)

| model | MAE (clean) | RMSE (clean) | MAPE % (clean) | WAPE % (clean) | bias % (clean) | MAE (all rows) | WAPE % (all rows) | worst-fold MAE (clean) |
|---|---|---|---|---|---|---|---|---|
| naive (equipment x distance median) | 95.80 | 168.74 | 4.25 | 4.03 | -1.56 | 147.67 | 6.15 | 151.05 |
| ridge (log rpm) | 82.61 | 159.38 | 3.71 | 3.50 | 0.96 | 134.58 | 5.62 | 163.72 |
| lightgbm, no time index | 81.48 | 154.44 | 3.38 | 3.45 | -3.20 | 133.41 | 5.57 | 111.58 |
| lightgbm + time index | 67.92 | 149.19 | 2.81 | 2.87 | 0.26 | 120.05 | 5.01 | 106.54 |
| lightgbm + time index + quote_signal | 97.71 | 181.82 | 4.09 | 4.13 | 0.15 | 149.38 | 6.24 | 128.49 |
| blend: trend + no time | 55.20 | 132.99 | 2.27 | 2.33 | -1.32 | 107.50 | 4.49 | 77.16 |
| lightgbm + linear trend | 56.26 | 136.36 | 2.35 | 2.38 | 0.56 | 108.54 | 4.53 | 103.96 |
| spline GAM | 56.87 | 137.02 | 2.37 | 2.41 | 0.65 | 109.12 | 4.56 | 102.27 |
| spline GAM + small lightgbm | 54.68 | 135.11 | 2.28 | 2.31 | 0.42 | 106.96 | 4.47 | 98.32 |
| ramp + within-month GAM (no trees) | 38.43 | 119.97 | 1.58 | 1.62 | 0.00 | 90.92 | 3.80 | 39.84 |
| final: ramp + within-month GAM + small lightgbm (chosen) | 37.56 | 119.34 | 1.56 | 1.59 | -0.10 | 90.07 | 3.76 | 38.12 |

## Per fold

| fold | model | MAE (clean) | RMSE (clean) | MAPE % (clean) | WAPE % (clean) | bias % (clean) | MAE (all rows) | WAPE % (all rows) |
|---|---|---|---|---|---|---|---|---|
| test 2025-05..2025-07 | naive (equipment x distance median) | 151.05 | 239.96 | 6.22 | 6.22 | -5.92 | 201.07 | 8.18 |
| test 2025-05..2025-07 | ridge (log rpm) | 61.00 | 152.44 | 2.74 | 2.51 | -0.19 | 112.14 | 4.56 |
| test 2025-05..2025-07 | lightgbm, no time index | 62.79 | 160.02 | 2.55 | 2.59 | -2.04 | 113.90 | 4.63 |
| test 2025-05..2025-07 | lightgbm + time index | 59.62 | 157.68 | 2.43 | 2.45 | -1.80 | 110.79 | 4.51 |
| test 2025-05..2025-07 | lightgbm + time index + quote_signal | 101.89 | 204.75 | 4.21 | 4.20 | -1.81 | 152.43 | 6.20 |
| test 2025-05..2025-07 | blend: trend + no time | 51.18 | 150.67 | 2.07 | 2.11 | -1.23 | 102.42 | 4.17 |
| test 2025-05..2025-07 | lightgbm + linear trend | 44.75 | 145.28 | 1.80 | 1.84 | -0.42 | 96.06 | 3.91 |
| test 2025-05..2025-07 | spline GAM | 43.71 | 144.68 | 1.74 | 1.80 | -0.40 | 95.00 | 3.86 |
| test 2025-05..2025-07 | spline GAM + small lightgbm | 43.82 | 144.87 | 1.75 | 1.80 | -0.56 | 95.13 | 3.87 |
| test 2025-05..2025-07 | ramp + within-month GAM (no trees) | 39.48 | 141.58 | 1.55 | 1.63 | -0.84 | 90.75 | 3.69 |
| test 2025-05..2025-07 | final: ramp + within-month GAM + small lightgbm (chosen) | 37.05 | 139.60 | 1.48 | 1.53 | -0.50 | 88.35 | 3.59 |
| test 2025-07..2025-09 | naive (equipment x distance median) | 84.04 | 130.02 | 3.83 | 3.58 | -0.74 | 134.77 | 5.67 |
| test 2025-07..2025-09 | ridge (log rpm) | 163.72 | 217.78 | 7.16 | 6.97 | 6.80 | 213.28 | 8.97 |
| test 2025-07..2025-09 | lightgbm, no time index | 53.02 | 94.62 | 2.26 | 2.26 | -1.77 | 104.13 | 4.38 |
| test 2025-07..2025-09 | lightgbm + time index | 106.54 | 153.86 | 4.51 | 4.54 | 4.40 | 156.92 | 6.60 |
| test 2025-07..2025-09 | lightgbm + time index + quote_signal | 128.49 | 202.73 | 5.33 | 5.47 | 2.65 | 178.45 | 7.51 |
| test 2025-07..2025-09 | blend: trend + no time | 42.95 | 83.90 | 1.85 | 1.83 | 1.26 | 94.14 | 3.96 |
| test 2025-07..2025-09 | lightgbm + linear trend | 103.96 | 144.90 | 4.49 | 4.43 | 4.29 | 154.29 | 6.49 |
| test 2025-07..2025-09 | spline GAM | 102.27 | 144.37 | 4.37 | 4.36 | 4.22 | 152.62 | 6.42 |
| test 2025-07..2025-09 | spline GAM + small lightgbm | 98.32 | 138.92 | 4.25 | 4.19 | 4.05 | 148.73 | 6.26 |
| test 2025-07..2025-09 | ramp + within-month GAM (no trees) | 39.84 | 82.26 | 1.69 | 1.70 | 0.92 | 91.06 | 3.83 |
| test 2025-07..2025-09 | final: ramp + within-month GAM + small lightgbm (chosen) | 37.76 | 79.76 | 1.63 | 1.61 | 0.80 | 89.01 | 3.74 |
| test 2025-08..2025-10 | naive (equipment x distance median) | 81.76 | 172.02 | 3.73 | 3.48 | 0.38 | 128.87 | 5.43 |
| test 2025-08..2025-10 | ridge (log rpm) | 63.28 | 158.85 | 2.88 | 2.70 | -0.31 | 110.57 | 4.66 |
| test 2025-08..2025-10 | lightgbm, no time index | 99.99 | 192.16 | 4.12 | 4.26 | -4.16 | 146.71 | 6.18 |
| test 2025-08..2025-10 | lightgbm + time index | 51.31 | 154.39 | 2.11 | 2.19 | -1.29 | 98.68 | 4.16 |
| test 2025-08..2025-10 | lightgbm + time index + quote_signal | 108.74 | 197.45 | 4.67 | 4.63 | 1.18 | 155.35 | 6.55 |
| test 2025-08..2025-10 | blend: trend + no time | 58.58 | 160.06 | 2.38 | 2.50 | -1.91 | 105.86 | 4.46 |
| test 2025-08..2025-10 | lightgbm + linear trend | 47.27 | 148.37 | 1.95 | 2.01 | 0.33 | 94.70 | 3.99 |
| test 2025-08..2025-10 | spline GAM | 49.21 | 149.93 | 2.02 | 2.10 | 0.33 | 96.62 | 4.07 |
| test 2025-08..2025-10 | spline GAM + small lightgbm | 46.07 | 148.47 | 1.89 | 1.96 | 0.12 | 93.51 | 3.94 |
| test 2025-08..2025-10 | ramp + within-month GAM (no trees) | 39.15 | 142.78 | 1.59 | 1.67 | 0.63 | 86.72 | 3.66 |
| test 2025-08..2025-10 | final: ramp + within-month GAM + small lightgbm (chosen) | 37.20 | 141.68 | 1.54 | 1.59 | 0.55 | 84.80 | 3.57 |
| test 2025-09..2025-11 | naive (equipment x distance median) | 82.50 | 175.37 | 3.73 | 3.49 | -0.80 | 134.90 | 5.64 |
| test 2025-09..2025-11 | ridge (log rpm) | 70.12 | 168.65 | 3.10 | 2.97 | -1.86 | 122.57 | 5.12 |
| test 2025-09..2025-11 | lightgbm, no time index | 111.58 | 200.24 | 4.57 | 4.72 | -4.70 | 163.33 | 6.83 |
| test 2025-09..2025-11 | lightgbm + time index | 58.68 | 162.31 | 2.36 | 2.48 | -2.16 | 111.20 | 4.65 |
| test 2025-09..2025-11 | lightgbm + time index + quote_signal | 59.27 | 162.74 | 2.29 | 2.51 | -2.18 | 111.75 | 4.67 |
| test 2025-09..2025-11 | blend: trend + no time | 77.16 | 174.89 | 3.12 | 3.26 | -3.15 | 129.41 | 5.41 |
| test 2025-09..2025-11 | lightgbm + linear trend | 50.93 | 157.55 | 2.03 | 2.15 | -1.60 | 103.56 | 4.33 |
| test 2025-09..2025-11 | spline GAM | 51.81 | 157.87 | 2.15 | 2.19 | -1.53 | 104.40 | 4.36 |
| test 2025-09..2025-11 | spline GAM + small lightgbm | 51.20 | 157.96 | 2.05 | 2.17 | -1.64 | 103.80 | 4.34 |
| test 2025-09..2025-11 | ramp + within-month GAM (no trees) | 37.94 | 146.67 | 1.54 | 1.60 | -0.13 | 90.77 | 3.79 |
| test 2025-09..2025-11 | final: ramp + within-month GAM + small lightgbm (chosen) | 37.67 | 146.85 | 1.52 | 1.59 | -0.36 | 90.52 | 3.78 |
| test 2025-10..2025-11 | naive (equipment x distance median) | 79.67 | 126.33 | 3.71 | 3.40 | -0.72 | 138.76 | 5.83 |
| test 2025-10..2025-11 | ridge (log rpm) | 54.92 | 99.16 | 2.66 | 2.34 | 0.36 | 114.34 | 4.81 |
| test 2025-10..2025-11 | lightgbm, no time index | 80.00 | 125.17 | 3.38 | 3.41 | -3.33 | 138.96 | 5.84 |
| test 2025-10..2025-11 | lightgbm + time index | 63.45 | 117.72 | 2.65 | 2.70 | 2.16 | 122.64 | 5.16 |
| test 2025-10..2025-11 | lightgbm + time index + quote_signal | 90.17 | 141.46 | 3.95 | 3.84 | 0.92 | 148.94 | 6.26 |
| test 2025-10..2025-11 | blend: trend + no time | 46.15 | 95.42 | 1.95 | 1.97 | -1.56 | 105.65 | 4.44 |
| test 2025-10..2025-11 | lightgbm + linear trend | 34.42 | 85.70 | 1.48 | 1.47 | 0.22 | 94.10 | 3.96 |
| test 2025-10..2025-11 | spline GAM | 37.38 | 88.28 | 1.58 | 1.59 | 0.62 | 96.93 | 4.07 |
| test 2025-10..2025-11 | spline GAM + small lightgbm | 34.00 | 85.34 | 1.46 | 1.45 | 0.15 | 93.63 | 3.94 |
| test 2025-10..2025-11 | ramp + within-month GAM (no trees) | 35.73 | 86.55 | 1.55 | 1.52 | -0.56 | 95.32 | 4.01 |
| test 2025-10..2025-11 | final: ramp + within-month GAM + small lightgbm (chosen) | 38.12 | 88.82 | 1.62 | 1.62 | -0.98 | 97.69 | 4.11 |

## Trend and GAM terms by training cutoff

The trend of the detrended LightGBM, and the trend and market sensitivity of the M7 hybrid, are unstable while market_index has only risen, which is the case for cutoffs before August. The final model's terms stay close at every cutoff: the trend between 0.55% and 0.71% per month, the market sensitivity between 0.140 and 0.150, and the quarter-end climb within about half a point for each equipment type.

| term | 2025-05-01 | 2025-07-01 | 2025-08-01 | 2025-09-01 | 2025-10-01 |
|---|---|---|---|---|---|
| detrended LightGBM: trend % per month | 1.128 | 1.344 | 0.692 | 0.503 | 0.671 |
| M7 hybrid: market sensitivity | 0.119 | 0.097 | 0.156 | 0.175 | 0.150 |
| M7 hybrid: trend % per month | 1.033 | 1.298 | 0.671 | 0.504 | 0.663 |
| final: trend % per month | 0.559 | 0.705 | 0.617 | 0.565 | 0.550 |
| final: quarter-end climb % Dry Van | 2.226 | 2.247 | 2.458 | 2.716 | 2.613 |
| final: quarter-end climb % Flatbed | 7.373 | 7.421 | 7.622 | 7.813 | 7.851 |
| final: quarter-end climb % Reefer | 4.538 | 4.565 | 4.798 | 5.048 | 4.982 |
| final: market sensitivity | 0.144 | 0.145 | 0.150 | 0.144 | 0.140 |

## Effect of quote_signal in August

In August quote_signal carries no signal, which is also the case for November and December.

| model | MAE (clean) | RMSE (clean) | MAPE % (clean) | WAPE % (clean) | bias % (clean) | MAE (all rows) | WAPE % (all rows) |
|---|---|---|---|---|---|---|---|
| lightgbm + time index | 113.52 | 156.89 | 4.85 | 4.91 | 4.81 | 161.90 | 6.92 |
| lightgbm + time index + quote_signal | 142.80 | 211.80 | 6.52 | 6.18 | 3.35 | 190.29 | 8.14 |

## Unseen cities in future months

I hold out 8 random cities, 3 times, train before September without them and test on the September and October loads that touch them.

| model | MAE (clean) | RMSE (clean) | MAPE % (clean) | WAPE % (clean) | bias % (clean) | MAE (all rows) | WAPE % (all rows) |
|---|---|---|---|---|---|---|---|
| final: ramp + within-month GAM + small lightgbm (chosen) | 39.72 | 177.99 | 1.55 | 1.67 | -0.43 | 90.68 | 3.76 |
| lightgbm + linear trend | 52.67 | 187.48 | 2.07 | 2.21 | -1.51 | 103.38 | 4.29 |
| lightgbm + time index | 59.83 | 191.31 | 2.37 | 2.51 | -2.11 | 110.44 | 4.59 |
| naive (equipment x distance median) | 87.09 | 204.35 | 3.87 | 3.66 | -1.23 | 137.40 | 5.71 |
| ramp + within-month GAM (no trees) | 39.05 | 177.15 | 1.52 | 1.64 | -0.23 | 90.01 | 3.74 |
| ridge (log rpm) | 75.44 | 200.32 | 3.37 | 3.17 | -2.22 | 125.91 | 5.23 |
| spline GAM | 53.46 | 188.09 | 2.13 | 2.24 | -1.60 | 104.12 | 4.32 |
| spline GAM + small lightgbm | 53.16 | 188.55 | 2.07 | 2.23 | -1.69 | 103.82 | 4.31 |

## quote_signal regime check

Validation has no labels, so I compare quote_signal with the prediction of a model that does not use it. In every training month this proxy matches the true correlation.

| month | corr(qs, true rpm) | corr(qs, proxy rpm) |
|---|---|---|
| 2025-01 | 0.947 | 0.982 |
| 2025-02 | 0.959 | 0.981 |
| 2025-03 | 0.962 | 0.977 |
| 2025-04 | -0.969 | -0.976 |
| 2025-05 | -0.989 | -0.982 |
| 2025-06 | 0.964 | 0.977 |
| 2025-07 | -0.982 | -0.976 |
| 2025-08 | -0.020 | -0.022 |
| 2025-09 | 0.946 | 0.982 |
| 2025-10 | -0.983 | -0.983 |
| 2025-11 (validation) | nan | 0.002 |
| 2025-12 (validation) | nan | -0.012 |
