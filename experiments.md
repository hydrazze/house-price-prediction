# Experiments – House Prices Prediction

## 1. Baseline Models

Target: `SalePrice`, transformed using `np.log1p()`.

Evaluation: 5-Fold KFold Cross-Validation, shuffled, `random_state=42`.

Metric: RMSE in log space.

| ID | Model | RMSE (log) |
|---|---|---:|
| EXP-001 | DummyRegressor | 0.6162 |
| EXP-002 | LinearRegression | 0.153929 |
| EXP-003 | Ridge | 0.148624 |
| EXP-004 | Lasso | 0.146089 |
| EXP-005 | ElasticNet | 0.144259 |
| EXP-006 | KNeighborsRegressor | 0.181123 |
| EXP-007 | DecisionTreeRegressor | 0.223003 |
| EXP-008 | RandomForestRegressor | 0.145232 |
| EXP-009 | CatBoostRegressor | 0.128378 |
| EXP-010 | LightGBM | 0.140431 |
| EXP-011 | XGBoost | 0.135911 |

## 2. Hyperparameter Tuning

| ID | Model | RMSE (log) |
|---|---|---:|
| EXP-012 | CatBoost | 0.126381 |
| EXP-013 | LightGBM | 0.133193 |
| EXP-014 | XGBoost | 0.138556 |

## 3. Feature Engineering

Implemented additional features:

- `TotalSF`
- `TotalBathrooms`
- `TotalPorchSF`
- `HouseAge`
- `RemodAge`
- `GarageAge`
- `HasGarage`
- `HasPool`

Feature engineering and further model experiments were conducted in EXP-014–EXP-026.

| ID | Model | RMSE (log) | Std |
|---|---|---:|---:|
| EXP-025 | CatBoostRegressor | **0.122945** | 0.015562 |

EXP-025 became the best individual model result.

## 4. Deep Learning — DNN

Implemented an MLP using PyTorch.

Architecture and training components:
- Batch Normalization
- Dropout
- Configurable activation functions
- Adam, AdamW and SGD optimizers
- Configurable loss functions
- Early Stopping
- Target scaling inside each CV fold

| ID | Experiment | RMSE (log) | Std |
|---|---|---:|---:|
| DNN-001 | Initial model, without target scaling | 0.238218 | 0.024776 |
| DNN-002 | Target StandardScaler | 0.141208 | 0.033662 |
| DNN-003 | Learning rate = 0.0003 | 0.145386 | 0.035221 |
| DNN-004 | Dropout = 0.0 | 0.148387 | 0.036824 |
| DNN-005 | Dropout = 0.2 | **0.137807** | 0.031273 |
| DNN-006 | Hidden dimensions = [256, 128, 64] | 0.141429 | 0.027777 |
| DNN-007 | [256, 128, 64], Dropout = 0.2 | 0.139991 | 0.031799 |
| DNN-008 | Weight decay = 0.001 | 0.148374 | 0.037929 |
| DNN-009 | Batch size = 64 | 0.148575 | 0.027978 |
| DNN-010 | GELU activation | 0.138610 | 0.029312 |
| DNN-011 | HuberLoss | **0.137343** | 0.036282 |
| DNN-012 | AdamW optimizer | 0.138412 | 0.037082 |

Best DNN configuration: DNN-011.

## 5. Ensemble Learning

Implemented:
- VotingRegressor
- Weighted VotingRegressor
- StackingRegressor with Ridge as the final estimator

### VotingRegressor

| ID | Models | Weights | RMSE (log) | Std |
|---|---|---|---:|---:|
| ENS-001 | CatBoost + LightGBM | [1, 1] | 0.123094 | 0.017314 |
| ENS-002 | CatBoost + XGBoost | [1, 1] | 0.124207 | 0.018682 |
| ENS-003 | CatBoost + LightGBM + XGBoost | [1, 1, 1] | 0.124323 | 0.018713 |
| ENS-004 | CatBoost + LightGBM + XGBoost + RF | [1, 1, 1, 1] | 0.126396 | 0.018956 |
| ENS-005 | CatBoost + LightGBM | [2, 1] | 0.122370 | 0.016803 |
| ENS-006 | CatBoost + LightGBM | **[3, 1]** | **0.122262** | 0.016517 |
| ENS-007 | CatBoost + LightGBM | [4, 1] | 0.122277 | 0.016336 |

### StackingRegressor

| ID | Models | Final estimator | RMSE (log) | Std |
|---|---|---|---:|---:|
| ENS-008 | CatBoost + LightGBM + XGBoost | Ridge (alpha=1.0) | 0.122885 | 0.018412 |
| ENS-009 | CatBoost + LightGBM | Ridge (alpha=1.0) | 0.122417 | 0.017282 |

## 6. Final Results

| Model | Best RMSE (log) |
|---|---:|
| CatBoost | 0.122945 |
| DNN | 0.137343 |
| StackingRegressor | 0.122417 |
| **Weighted VotingRegressor** | **0.122262** |

Best overall experiment: **ENS-006**.

Configuration:
- Method: `VotingRegressor`
- Models: `CatBoostRegressor`, `LGBMRegressor`
- Weights: `[3, 1]`

The ensemble achieved a lower cross-validation RMSE than the best individual model.