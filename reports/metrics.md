# BishkekAir - test-period results
Test period: 01 Jul 2024 to 04 Mar 2025, 13,957 forecasts, scored against US Embassy ground-station PM2.5.
Best value per row in bold. All methods are scored on identical rows.

## MAE (µg/m³, lower is better)
| Horizon (h) | Persistence | CAMS (raw) | ML causal | ML corrected |
|---|---|---|---|---|
| 1 | **10.2** | 22.4 | 15.9 | 18.1 |
| 6 | 21.8 | 22.1 | **17.8** | 19.0 |
| 12 | 26.4 | 21.8 | **18.2** | 18.3 |
| 24 | 24.8 | 22.0 | 19.0 | **18.9** |
| 48 | 27.3 | 22.3 | **19.8** | 20.3 |
| 72 | 29.6 | 22.4 | **20.7** | 20.9 |
| all | 23.1 | 22.2 | **18.5** | 19.2 |

## RMSE (µg/m³, lower is better)
| Horizon (h) | Persistence | CAMS (raw) | ML causal | ML corrected |
|---|---|---|---|---|
| 1 | **22.5** | 44.0 | 33.0 | 34.2 |
| 6 | 41.1 | 42.5 | 34.4 | **33.9** |
| 12 | 48.7 | 41.5 | 33.9 | **32.4** |
| 24 | 46.0 | 42.6 | 36.0 | **34.1** |
| 48 | 48.8 | 42.4 | 36.3 | **35.2** |
| 72 | 54.8 | 43.4 | 38.7 | **36.4** |
| all | 44.4 | 42.7 | 35.3 | **34.3** |

## AQI category accuracy (%, higher is better)
| Horizon (h) | Persistence | CAMS (raw) | ML causal | ML corrected |
|---|---|---|---|---|
| 1 | **72.6** | 42.3 | 60.9 | 59.2 |
| 6 | 50.6 | 43.0 | 55.3 | **56.2** |
| 12 | 48.4 | 42.8 | 55.2 | **55.9** |
| 24 | 48.4 | 43.7 | 53.1 | **56.0** |
| 48 | 45.6 | 42.8 | 52.1 | **53.8** |
| 72 | 45.3 | 43.1 | 50.8 | **51.0** |
| all | 52.2 | 43.0 | 54.7 | **55.5** |

## Unhealthy-hour detection: share of hours ≥55.5 µg/m³ the method also flagged (%)
| Horizon (h) | Persistence | CAMS (raw) | ML causal | ML corrected |
|---|---|---|---|---|
| 1 | **82.2** | 1.3 | 51.3 | 78.6 |
| 6 | 60.0 | 1.1 | 40.4 | **72.8** |
| 12 | 45.1 | 1.2 | 37.4 | **72.1** |
| 24 | 47.2 | 1.2 | 34.9 | **70.7** |
| 48 | 40.3 | 1.2 | 30.7 | **69.8** |
| 72 | 41.0 | 1.3 | 31.0 | **66.2** |
| all | 53.5 | 1.2 | 38.0 | **71.9** |

## Heating season only (Oct-Apr) - MAE
| Horizon (h) | Persistence | CAMS (raw) | ML causal | ML corrected |
|---|---|---|---|---|
| 1 | **13.9** | 30.6 | 22.2 | 25.6 |
| 6 | 29.9 | 29.7 | **24.7** | 26.4 |
| 12 | 37.2 | 29.5 | **25.6** | 25.7 |
| 24 | 35.1 | 29.9 | 26.8 | **26.7** |
| 48 | 38.3 | 30.1 | **27.7** | 28.4 |
| 72 | 41.5 | 30.1 | **28.8** | 29.2 |
| all | 32.3 | 30.0 | **25.9** | 27.0 |

## Headline (all horizons together)
- Persistence: MAE 23.1, bias +0.7 µg/m³, category accuracy 52.2%
- CAMS (raw): MAE 22.2, bias -14.9 µg/m³, category accuracy 43.0%
- ML causal: MAE 18.5, bias -8.2 µg/m³, category accuracy 54.7%
- ML corrected: MAE 19.2, bias +0.3 µg/m³, category accuracy 55.5%
- ML corrected improves MAE over raw CAMS by 13% and over persistence by 17%.