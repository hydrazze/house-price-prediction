from src.config import config as cfg
from omegaconf import OmegaConf
from src.data import load_data
from src.models import build_model
from src.preprocessing import build_preprocessing
from src.validation import validation
from sklearn.pipeline import Pipeline


if __name__ == '__main__':
    X_train, y_train, X_test, test_pass_id = load_data(cfg)
    
    model = build_model(cfg.model_name, OmegaConf.to_container(cfg.models[cfg.model_name], resolve=True))
        
    transformer = build_preprocessing(cfg)
        
    pipeline = Pipeline([
                        ('preprocessing', transformer), 
                        ('model', model)
                ])

    rmse_log, std = validation(cfg, pipeline, X_train, y_train)
    
    print(f'Model: {cfg.model_name}, RMSE (log): {rmse_log}, std: {std}')