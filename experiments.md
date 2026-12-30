# Experiments

## Setup

- Dataset: House Prices - Advanced Regression Techniques
- Validation: 5-Fold KFold
- Random state: 42
- Target: `log1p(SalePrice)`
- Metric: RMSE (lower is better)

## Results

| ID | Model | RMSE (log) | Std |
|---|---|---:|---:|
| EXP-001 | LinearRegression | 0.15393 | 0.04095 |
| EXP-002 | Ridge | 0.14862 | 0.04074 |
| EXP-003 | Lasso | 0.14609 | 0.04375 |
| EXP-004 | ElasticNet | 0.14426 | 0.04244 |
| EXP-005 | KNeighborsRegressor | 0.18112 | 0.01341 |
| EXP-006 | DecisionTreeRegressor | 0.22300 | 0.02439 |
| EXP-007 | RandomForestRegressor | 0.14523 | 0.01534 |
| EXP-008 | CatBoostRegressor | **0.12838** | 0.01850 |
| EXP-009 | LGBMRegressor | 0.14043 | 0.01628 |
| EXP-010 | XGBRegressor | 0.13591 | 0.01847 |

## Best Result

**CatBoostRegressor — EXP-008**

- RMSE (log): 0.12838
- Std: 0.01850

## Notes

- CatBoost currently achieves the best validation result.
- Boosting models outperform the tested baseline models.