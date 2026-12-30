import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


def build_dataloader(X, y, batch_size, shuffle, drop_last=False):
    X = torch.tensor(np.array(X, dtype=np.float32, copy=True), dtype=torch.float32)
    y = torch.tensor(np.array(y, dtype=np.float32, copy=True), dtype=torch.float32).reshape(-1, 1)

    dataset = TensorDataset(X, y)

    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
