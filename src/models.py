from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

def build_model(name_model, params):
    model_dict = {
        'LinearRegression': LinearRegression,
        'Ridge': Ridge,
        'Lasso': Lasso,
        'ElasticNet': ElasticNet,
        'KNeighborsRegressor': KNeighborsRegressor,
        'DecisionTreeRegressor': DecisionTreeRegressor,
        'RandomForestRegressor': RandomForestRegressor,
        'CatBoostRegressor': CatBoostRegressor, 
        'LGBMRegressor': LGBMRegressor,
        'XGBRegressor': XGBRegressor
    }
    
    return model_dict[name_model](**params)