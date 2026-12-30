from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

ORDINAL_CATEGORIES = {
    'ExterQual': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'ExterCond': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtExposure': ['None', 'No', 'Mn', 'Av', 'Gd'],
    'BsmtFinType1': ['None', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'],
    'BsmtFinType2': ['None', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'],
    'HeatingQC': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'KitchenQual': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'FireplaceQu': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'GarageQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'GarageCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'GarageFinish': ['None', 'Unf', 'RFn', 'Fin'],
    'PoolQC': ['None', 'Fa', 'TA', 'Gd', 'Ex'],
    'Utilities': ['ELO', 'NoSeWa', 'NoSewr', 'AllPub'],
    'LandSlope': ['Sev', 'Mod', 'Gtl'],
    'LotShape': ['IR3', 'IR2', 'IR1', 'Reg'],
    'Functional': ['Sal', 'Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ'],
    'PavedDrive': ['N', 'P', 'Y'],
    'Fence': ['None', 'MnWw', 'GdWo', 'MnPrv', 'GdPrv'],
    'OverallQual': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'OverallCond': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
}

def build_preprocessing(cfg):
    num_features = list(cfg.preprocessing.numerical_features)
    cat_features = list(cfg.preprocessing.categorical_features)
    ord_features = list(cfg.preprocessing.ordinal_features)
    
    ord_categories = [
        ORDINAL_CATEGORIES[feature]
        for feature in ord_features
    ]

    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    num_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    ord_pipeline = Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(
                categories=ord_categories,
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ))
    ])

    num_features = list(cfg.preprocessing.numerical_features)
    cat_features = list(cfg.preprocessing.categorical_features)
    ord_features = list(cfg.preprocessing.ordinal_features)
    
    if cfg.feature_engineering.enabled:
        for feature in cfg.feature_engineering:
            if feature == 'enabled':
                continue
            if cfg.feature_engineering[feature].enabled:
                if cfg.feature_engineering[feature].num_feat:
                    num_features.append(cfg.feature_engineering[feature].name)
                elif cfg.feature_engineering[feature].cat_feat:
                    cat_features.append(cfg.feature_engineering[feature].name)
                else:
                    ord_features.append(cfg.feature_engineering[feature].name)

    transformer = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_features),
            ('cat', cat_pipeline, cat_features),
            ('ord', ord_pipeline, ord_features)
        ],
        remainder='drop'
    )

    return transformer