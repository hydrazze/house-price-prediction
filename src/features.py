import numpy as np


def build_features(cfg, X):
    X = X.copy()

    if not cfg.feature_engineering.enabled:
        return X

    # общая площадь дома
    if cfg.feature_engineering.TotalSF.enabled:
        X['TotalSF'] = (
            X['TotalBsmtSF'].fillna(0)
            + X['1stFlrSF'].fillna(0)
            + X['2ndFlrSF'].fillna(0)
        )

    # общее количество ванных комнат
    if cfg.feature_engineering.TotalBathrooms.enabled:
        X['TotalBathrooms'] = (
            X['FullBath'].fillna(0)
            + 0.5 * X['HalfBath'].fillna(0)
            + X['BsmtFullBath'].fillna(0)
            + 0.5 * X['BsmtHalfBath'].fillna(0)
        )

    # общая площадь веранд и террас
    if cfg.feature_engineering.TotalPorchSF.enabled:
        X['TotalPorchSF'] = (
            X['OpenPorchSF'].fillna(0)
            + X['EnclosedPorch'].fillna(0)
            + X['3SsnPorch'].fillna(0)
            + X['ScreenPorch'].fillna(0)
            + X['WoodDeckSF'].fillna(0)
        )

    # возраст дома на момент продажи
    if cfg.feature_engineering.HouseAge.enabled:
        X['HouseAge'] = X['YrSold'] - X['YearBuilt']

    # время после последней реконструкции
    if cfg.feature_engineering.RemodAge.enabled:
        X['RemodAge'] = X['YrSold'] - X['YearRemodAdd']

    # возраст гаража на момент продажи
    if cfg.feature_engineering.GarageAge.enabled:
        X['GarageAge'] = X['YrSold'] - X['GarageYrBlt']

    # наличие гаража
    if cfg.feature_engineering.HasGarage.enabled:
        X['HasGarage'] = np.where(
            X['GarageArea'].fillna(0) > 0, 1, 0
        )

    # наличие бассейна
    if cfg.feature_engineering.HasPool.enabled:
        X['HasPool'] = np.where(
            X['PoolArea'].fillna(0) > 0, 1, 0
        )

    return X
