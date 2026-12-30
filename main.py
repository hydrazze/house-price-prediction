import numpy as np
import pandas as pd

from pathlib import Path
from omegaconf import OmegaConf
from sklearn.pipeline import Pipeline

from src.config import config as cfg
from src.data import load_data
from src.features import build_features
from src.models import build_model
from src.preprocessing import build_preprocessing
from src.validation import validation
from src.ensemble import build_ensemble
from training.validation_dnn import validation_dnn


def main():
    X_train, y_train, X_test, test_pass_id = load_data(cfg)

    if cfg.feature_engineering.enabled:
        X_train = build_features(cfg, X_train)
        X_test = build_features(cfg, X_test)

    if cfg.experiment_type == 'model':
        model = build_model(
            cfg.model_name,
            OmegaConf.to_container(
                cfg.models[cfg.model_name],
                resolve=True
            )
        )

        pipeline = Pipeline([
            ('preprocessing', build_preprocessing(cfg)),
            ('model', model)
        ])

    elif cfg.experiment_type == 'ensemble':
        pipeline = build_ensemble(cfg)

    elif cfg.experiment_type == 'dnn':
        rmse_log, std, scores = validation_dnn(cfg, X_train, y_train)
        print(f'Model: DNN, RMSE (log): {rmse_log}, std: {std}')
        return

    else:
        raise ValueError(f'Unknown experiment type: {cfg.experiment_type}')

    rmse_log, std, estimators = validation(cfg, pipeline, X_train, y_train)

    print(f'Experiment: {cfg.experiment_type}, RMSE (log): {rmse_log}, std: {std:.6f}')

    if cfg.submission.enabled:
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        predictions = np.expm1(predictions)

        submission = pd.DataFrame({
            cfg.data.id_column: test_pass_id,
            cfg.data.target: predictions
        })

        output_dir = Path(cfg.paths.outputs)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / cfg.submission.filename

        submission.to_csv(output_path, index=False)

        print(f'Submission saved to: {output_path}')
        print(f'Submission shape: {submission.shape}')


if __name__ == '__main__':
    main()