
import optuna

from config import config as cfg
from validation import validation
from data import load_data
from models import build_model
from sklearn.pipeline import Pipeline
from preprocessing import build_preprocessing


optuna.logging.set_verbosity(optuna.logging.WARNING)

X_train, y_train, _, _ = load_data(cfg)


def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 300, 1000),
        'learning_rate': trial.suggest_float(
            'learning_rate', 0.01, 0.15, log=True
        ),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_float(
            'min_child_weight', 1.0, 10.0
        ),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float(
            'colsample_bytree', 0.6, 1.0
        ),
        'reg_alpha': trial.suggest_float(
            'reg_alpha', 1e-3, 10.0, log=True
        ),
        'reg_lambda': trial.suggest_float(
            'reg_lambda', 1e-2, 20.0, log=True
        ),
        'gamma': trial.suggest_float('gamma', 0.0, 5.0),
        'objective': 'reg:squarederror',
        'random_state': cfg.seed,
        'n_jobs': 2,
        'verbosity': 0
    }

    model = build_model('XGBRegressor', params)

    transformer = build_preprocessing(cfg)

    pipeline = Pipeline([
        ('preprocessing', transformer),
        ('model', model)
    ])

    rmse_log, std = validation(cfg, pipeline, X_train, y_train)

    return rmse_log


study = optuna.create_study(
    direction='minimize',
    study_name='xgboost_house_prices'
)

study.optimize(
    objective,
    n_trials=25,
    show_progress_bar=True
)

print(f'\nBest RMSE (log): {study.best_value:.5f}')
print('Best parameters:')

for param, value in study.best_params.items():
    print(f'{param}: {value}')
