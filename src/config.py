from omegaconf import OmegaConf
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

config = {
    'seed': 42,
    'model_name': 'CatBoostRegressor',
    'metric': 'neg_root_mean_squared_error',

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
            'iterations': 500,
            'learning_rate': 0.05,
            'depth': 6,
            'loss_function': 'RMSE',
            'verbose': 0,
            'random_seed': '${seed}'
        }, 
        'LGBMRegressor': {
            'n_estimators': 500,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'max_depth': -1,
            'min_child_samples': 20,
            'verbosity': -1,
            'random_state': '${seed}',
            'n_jobs': -1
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
            'MSSubClass', 'MSZoning', 'Street', 'Alley', 'LandContour',
            'LotConfig', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType',
            'HouseStyle', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd',
            'MasVnrType', 'Foundation', 'Heating', 'CentralAir', 'Electrical',
            'GarageType', 'MiscFeature', 'SaleType', 'MoSold', 'SaleCondition',
            'BsmtQual', 'GarageFinish', 'KitchenQual', 'ExterQual', 'LotShape',
            
            'OverallQual', 'OverallCond', 'ExterCond', 'BsmtCond', 
            'HeatingQC', 'FireplaceQu', 'GarageQual', 'GarageCond',
            'PoolQC', 'Utilities', 'LandSlope', 'BsmtExposure',
            'BsmtFinType1', 'BsmtFinType2', 'Functional', 'PavedDrive', 'Fence'
        ]
    }
}

config = OmegaConf.create(config)