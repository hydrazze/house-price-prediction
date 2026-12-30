import torch

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for Xb, yb in loader:
        optimizer.zero_grad()

        predictions = model(Xb)
        loss = criterion(predictions, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * Xb.size(0)
        total_samples += Xb.size(0)

    return total_loss / total_samples


def evaluate_one_epoch(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for Xb, yb in loader:
            predictions = model(Xb)
            loss = criterion(predictions, yb)

            total_loss += loss.item() * Xb.size(0)
            total_samples += Xb.size(0)

    return total_loss / total_samples