from omegaconf import OmegaConf
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

from src.models import build_model
from src.preprocessing import build_preprocessing


def build_ensemble(cfg):
    estimators = []

    for model_name in cfg.ensemble.models:
        model_params = OmegaConf.to_container(cfg.models[model_name], resolve=True)

        model = build_model(model_name, model_params)

        pipeline = Pipeline([
            ('preprocessing', build_preprocessing(cfg)),
            ('model', model)])

        estimators.append((model_name, pipeline))

    if cfg.ensemble.method == 'VotingRegressor':
        return VotingRegressor(
            estimators=estimators,
            weights=list(cfg.ensemble.weights)
            if cfg.ensemble.weights is not None
            else None,
            n_jobs=1
        )

    if cfg.ensemble.method == 'StackingRegressor':
        final_estimator = Ridge(
            alpha=cfg.ensemble.final_estimator_alpha
        )

        return StackingRegressor(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=cfg.ensemble.cv,
            n_jobs=1
        )

    raise ValueError(f'Unknown ensemble method: {cfg.ensemble.method}')
