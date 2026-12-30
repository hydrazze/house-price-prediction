# Experiments

## Evaluation

- **Dataset:** House Prices - Advanced Regression Techniques
- **Target:** `SalePrice`, transformed using `np.log1p`
- **Validation:** 5-Fold Cross-Validation (`KFold`, shuffle=True, random_state=42)
- **Metric:** RMSE on log-transformed target
- **Feature Engineering:** Config-driven

## Baseline Models

| Experiment | Model | RMSE (log) | Std |
|---|---|---:|---:|
| EXP-001 | Linear Regression | 0.153929 | 0.040953 |
| EXP-002 | Ridge | 0.148624 | 0.040738 |
| EXP-003 | Lasso | 0.146089 | 0.043751 |
| EXP-004 | ElasticNet | 0.144259 | 0.042440 |
| EXP-005 | KNeighborsRegressor | 0.181123 | 0.013410 |
| EXP-006 | DecisionTreeRegressor | 0.223003 | 0.024387 |
| EXP-007 | RandomForestRegressor | 0.145232 | 0.015342 |
| EXP-008 | CatBoostRegressor | 0.128378 | 0.018502 |
| EXP-009 | LGBMRegressor | 0.140431 | 0.016285 |
| EXP-010 | XGBRegressor | 0.135911 | 0.018468 |

## Hyperparameter Tuning

Optuna was used to optimize CatBoost, LightGBM and XGBoost hyperparameters.

| Experiment | Model | RMSE (log) | Std |
|---|---|---:|---:|
| EXP-011 | CatBoostRegressor | 0.126381 | 0.019268 |
| EXP-012 | LGBMRegressor | 0.133193 | 0.017310 |
| EXP-013 | XGBRegressor | 0.138556 | 0.018125 |

CatBoost achieved the best result after hyperparameter tuning.

## Feature Engineering

The following features were tested:

- `TotalSF` — total house area.
- `TotalBathrooms` — total number of bathrooms, including half bathrooms.
- `TotalPorchSF` — combined porch and deck area.
- `HouseAge` — house age at the time of sale.
- `RemodAge` — years since the last remodeling.
- `GarageAge` — garage age at the time of sale.
- `HasGarage` — garage availability indicator.
- `HasPool` — pool availability indicator.

| Experiment | Description | RMSE (log) | Std |
|---|---|---:|---:|
| EXP-014 | All engineered features | 0.123855 | 0.018254 |
| EXP-015 | TotalSF | 0.124094 | 0.015313 |
| EXP-016 | TotalBathrooms | 0.127034 | 0.017560 |
| EXP-017 | TotalPorchSF | 0.126188 | 0.018044 |
| EXP-018 | HouseAge | 0.127204 | 0.018612 |
| EXP-019 | RemodAge | 0.126616 | 0.017618 |
| EXP-020 | GarageAge | 0.127096 | 0.017485 |
| EXP-021 | HasGarage | 0.126972 | 0.019397 |
| EXP-022 | HasPool | 0.127216 | 0.019505 |
| EXP-023 | TotalPorchSF + TotalSF | 0.125185 | 0.016904 |
| EXP-024 | All engineered features with separated feature types | 0.122988 | 0.016908 |
| EXP-025 | Explicit ordinal category ordering | **0.122945** | **0.015562** |
| EXP-026 | Feature removal experiment | 0.124334 | 0.017479 |

## Best Result

**Best model:** CatBoostRegressor

**Best experiment:** EXP-025

- **RMSE (log):** 0.122945
- **Std:** 0.015562

The final configuration includes:
- Optimized CatBoost hyperparameters.
- Config-driven Feature Engineering.
- Explicit ordinal category ordering.
- Numerical, categorical and ordinal feature separation.