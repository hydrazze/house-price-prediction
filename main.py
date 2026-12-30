from src.config import config as cfg
from omegaconf import OmegaConf
from src.data import load_data
from src.features import build_features
from src.models import build_model
from src.preprocessing import build_preprocessing
from src.validation import validation
from src.feature_importance import get_mean_feature_importance
from sklearn.pipeline import Pipeline


if __name__ == '__main__':
    X_train, y_train, X_test, test_pass_id = load_data(cfg)
    
    if cfg.feature_engineering.enabled:
        X_train = build_features(cfg, X_train)
        X_test = build_features(cfg, X_test)
    
    model = build_model(cfg.model_name, OmegaConf.to_container(cfg.models[cfg.model_name], resolve=True))
        
    transformer = build_preprocessing(cfg)
        
    pipeline = Pipeline([
                        ('preprocessing', transformer), 
                        ('model', model)
                ])

    rmse_log, std, estimators = validation(cfg, pipeline, X_train, y_train)
    
    # importance = get_mean_feature_importance(estimators)
    # print('\nFeature Importance:')
    # print(importance.tail(20))
    
    print(f'Model: {cfg.model_name}, RMSE (log): {rmse_log}, std: {std}')