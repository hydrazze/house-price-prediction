from omegaconf import OmegaConf
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

config = {
    'seed': 42,
    'model_name': 'LinearRegression',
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