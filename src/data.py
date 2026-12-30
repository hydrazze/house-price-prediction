import pandas as pd
import numpy as np

def load_data(cfg):
    train_data = pd.read_csv(cfg.paths.train)
    test_data = pd.read_csv(cfg.paths.test)
    
    X_test = test_data.drop(columns=cfg.data.id_column)
    test_pass_id = test_data[cfg.data.id_column].copy()
    
    X_train = train_data.drop(columns=[cfg.data.id_column, cfg.data.target])
    y_train = train_data[cfg.data.target].copy()
    
    X_train['MSSubClass'] = X_train['MSSubClass'].astype(str)
    X_train['MoSold'] = X_train['MoSold'].astype(str)
    X_test['MSSubClass'] = X_test['MSSubClass'].astype(str)
    X_test['MoSold'] = X_test['MoSold'].astype(str)
    
    feat_nan = [
        'Alley', 'MasVnrType', 'BsmtQual', 'BsmtCond', 'BsmtExposure',
        'BsmtFinType1', 'BsmtFinType2', 'FireplaceQu', 'GarageType',
        'GarageFinish', 'GarageQual', 'GarageCond', 'PoolQC', 'Fence', 'MiscFeature'
    ]
    X_train[feat_nan] = X_train[feat_nan].fillna('None')
    X_test[feat_nan] = X_test[feat_nan].fillna('None')
    
    y_train = np.log1p(y_train)
    
    return X_train, y_train, X_test, test_pass_id