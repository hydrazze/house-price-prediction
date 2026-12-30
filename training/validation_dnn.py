import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from src.preprocessing import build_preprocessing
from training.dnn import MLP
from training.dataset import build_dataloader
from training.dl import build_optimizer, build_loss
from training.training import train_one_epoch, evaluate_one_epoch
from training.early_stopping import EarlyStopping


def validation_dnn(cfg, X, y):
    cv = KFold(
        n_splits=cfg.validation.n_splits,
        shuffle=cfg.validation.shuffle,
        random_state=cfg.seed
    )

    scores = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        torch.manual_seed(cfg.seed + fold)
        np.random.seed(cfg.seed + fold)

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        transformer = build_preprocessing(cfg)

        X_train = transformer.fit_transform(X_train)
        X_val = transformer.transform(X_val)

        target_scaler = StandardScaler()

        y_train_scaled = target_scaler.fit_transform(
            y_train.to_numpy().reshape(-1, 1)
        )

        y_val_scaled = target_scaler.transform(
            y_val.to_numpy().reshape(-1, 1)
        )

        train_loader = build_dataloader(
            X_train,
            y_train_scaled,
            batch_size=cfg.dnn.training.batch_size,
            shuffle=True,
            drop_last=cfg.dnn.architecture.batch_norm
        )

        val_loader = build_dataloader(
            X_val,
            y_val_scaled,
            batch_size=cfg.dnn.training.batch_size,
            shuffle=False
        )

        model = MLP(cfg, input_dim=X_train.shape[1])

        optimizer_name = cfg.dnn.training.optimizer

        optimizer = build_optimizer(
            model,
            optimizer_name,
            cfg.dnn.training.optimizers[optimizer_name]
        )

        criterion = build_loss(cfg.dnn.training.loss_fn)

        early_stopping = EarlyStopping(
            patience=cfg.dnn.training.patience,
            min_delta=cfg.dnn.training.min_delta
        )

        for epoch in range(cfg.dnn.training.epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion)

            val_loss = evaluate_one_epoch(model, val_loader, criterion)

            if early_stopping.step(val_loss, model, epoch):
                break

        model.load_state_dict(early_stopping.best_state)

        model.eval()

        with torch.no_grad():
            X_val_tensor = torch.tensor(
                np.array(X_val, dtype=np.float32, copy=True),
                dtype=torch.float32
            )
            predictions_scaled = model(X_val_tensor).numpy()

        predictions = target_scaler.inverse_transform(predictions_scaled).ravel()

        rmse = np.sqrt(np.mean((y_val.to_numpy() - predictions) ** 2))

        scores.append(rmse)

        print(f'Fold {fold}: RMSE (log): {rmse}, best epoch: {early_stopping.best_epoch + 1}')

    return np.mean(scores), np.std(scores), scores