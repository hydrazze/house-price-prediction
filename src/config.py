from omegaconf import OmegaConf
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

config = {
    'seed': 42,
    'model_name': 'CatBoostRegressor',
    'metric': 'neg_root_mean_squared_error',
    'experiment_type': 'ensemble',

    'paths': {
        'train': str(ROOT_DIR / 'data' / 'train.csv'),
        'test': str(ROOT_DIR / 'data' / 'test.csv'),
        'outputs': str(ROOT_DIR / 'outputs')
    },
    
    'submission': {
        'enabled': False,
        'filename': 'submission.csv'
    },
    
    'models': {
        'LinearRegression': {
            'n_jobs': -1, 
        },
        'Ridge': {
            'alpha': 1.0,
            'max_iter': 10000,
            'random_state': '${seed}'
        },
        'Lasso': {
            'alpha': 0.001,
            'max_iter': 10000,
            'random_state': '${seed}'
        },
        'ElasticNet': {
            'alpha': 0.001,
            'l1_ratio': 0.5,
            'max_iter': 10000,
            'random_state': '${seed}'
        },
        'KNeighborsRegressor': {
            'n_neighbors': 5,
            'weights': 'uniform',
            'metric': 'minkowski',
            'p': 2,
            'n_jobs': -1
        },
        'DecisionTreeRegressor': {
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': '${seed}'
        },
        'RandomForestRegressor': {
            'n_estimators': 200,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 1.0,
            'n_jobs': -1,
            'random_state': '${seed}'
        },
        'CatBoostRegressor': {
            'iterations': 755,
            'learning_rate': 0.034,
            'depth': 6,
            'loss_function': 'RMSE',
            'verbose': 0,
            'random_seed': '${seed}',
            'bagging_temperature': 0.55,
            'random_strength': 1,
            'l2_leaf_reg': 2.6
        }, 
        'LGBMRegressor': {
            'n_estimators': 995,
            'learning_rate': 0.018,
            'num_leaves': 46,
            'max_depth': 5,
            'min_child_samples': 16,
            'verbosity': -1,
            'random_state': '${seed}',
            'n_jobs': -1,
            'reg_alpha': 0.0,
            'reg_lambda': 0.0,
            'subsample': 0.81,
            'colsample_bytree': 0.76
        },
        'XGBRegressor': {
            'n_estimators': 500,
            'learning_rate': 0.05,
            'max_depth': 6,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_lambda': 1.0,
            'objective': 'reg:squarederror',
            'random_state': '${seed}',
            'n_jobs': -1
        }
    },
    
    
'feature_engineering': {
        'enabled': True,

        'TotalSF': {
            'enabled': True,
            'name': 'TotalSF',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'TotalBathrooms': {
            'enabled': True,
            'name': 'TotalBathrooms',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'TotalPorchSF': {
            'enabled': True,
            'name': 'TotalPorchSF',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'HouseAge': {
            'enabled': True,
            'name': 'HouseAge',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'RemodAge': {
            'enabled': True,
            'name': 'RemodAge',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'GarageAge': {
            'enabled': True,
            'name': 'GarageAge',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'HasGarage': {
            'enabled': True,
            'name': 'HasGarage',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        },

        'HasPool': {
            'enabled': True,
            'name': 'HasPool',
            'num_feat': True,
            'cat_feat': False,
            'ord_feat': False
        }
    },
    

'ensemble': {
        'method': 'VotingRegressor',

        'models': [
            'CatBoostRegressor',
            'LGBMRegressor'
            #'XGBRegressor'
            #'RandomForestRegressor'
        ],

        'weights': [3, 1],

        'cv': 5,

        'final_estimator_alpha': 1.0
},

'dnn': {
        'architecture': {
            'hidden_dims': [128, 64, 32],
            'output_dim': 1,
            'activation': 'ReLU',
            'batch_norm': True,
            'dropout': 0.2
        },

        'training': {
            'batch_size': 32,
            'epochs': 200,
            'loss_fn': 'HuberLoss',
            'optimizer': 'Adam',
            'patience': 25,
            'min_delta': 0.00001,
            'optimizers': {
                'Adam': {
                    'lr': 0.001,
                    'weight_decay': 0.0001
                },

                'AdamW': {
                    'lr': 0.001,
                    'weight_decay': 0.01
                },

                'SGD': {
                    'lr': 0.01,
                    'momentum': 0.9,
                    'weight_decay': 0.0001
                }
            }
        }
    },
    
    'data': {
        'target': 'SalePrice',
        'id_column': 'Id'
    },

    'validation': {
        'n_splits': 5,
        'shuffle': True
    },
    
    'preprocessing': {
        'numerical_features': [
            'LotFrontage', 'LotArea', 'MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2',
            'BsmtUnfSF', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF',
            'GrLivArea', 'GarageArea', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch',
            '3SsnPorch', 'ScreenPorch', 'PoolArea', 'MiscVal', 'BsmtFullBath',
            'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr',
            'TotRmsAbvGrd', 'Fireplaces', 'GarageCars', 'YearBuilt', 'YearRemodAdd',
            'GarageYrBlt', 'YrSold'
        ],
        'categorical_features': [
            'MSSubClass', 'MSZoning', 'Street', 'Alley', 
            'LandContour', 'LotConfig', 'Neighborhood', 
            'Condition1', 'Condition2', 'BldgType', 
            'HouseStyle', 'RoofStyle', 'RoofMatl', 
            'Exterior1st', 'Exterior2nd', 'MasVnrType', 
            'Foundation', 'Heating', 'CentralAir', 'Electrical', 
            'GarageType', 'MiscFeature', 'SaleType', 'MoSold', 'SaleCondition'
        ],
        'ordinal_features': [
            'OverallQual', 'OverallCond',
            'ExterQual', 'ExterCond', 'BsmtQual',
            'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
            'BsmtFinType2', 'HeatingQC', 'KitchenQual',
            'FireplaceQu', 'GarageQual', 'GarageCond', 'GarageFinish',
            'PoolQC', 'Utilities', 'LandSlope',
            'LotShape', 'Functional', 'PavedDrive', 'Fence'
        ]
    }
}

config = OmegaConf.create(config)