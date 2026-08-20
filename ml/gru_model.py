"""
GRU model definition and training loop.

Framework: PyTorch.
  - Full control over the training loop (easy to add MC-dropout at inference)
  - MC dropout for uncertainty quantification: keep model.train() during forward
    passes to get stochastic predictions → std across passes = uncertainty proxy
  - Saves as .pt state-dict, loadable anywhere with GRUNet + torch.load

Architecture: two stacked GRU layers (64→32 hidden) with 0.2 dropout between
them, then a Linear head producing a scalar RUL estimate.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import BATCH_SIZE, DROPOUT, EPOCHS, HIDDEN1, HIDDEN2, LR, PATIENCE


class GRUNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.gru1 = nn.GRU(n_features, HIDDEN1, batch_first=True)
        self.gru2 = nn.GRU(HIDDEN1, HIDDEN2, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(HIDDEN2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len=30, n_features=18)
        out, _ = self.gru1(x)
        out = self.drop(out)
        out, _ = self.gru2(out)
        out = self.drop(out)
        return self.fc(out[:, -1, :]).squeeze(-1)   # scalar per sample


def _val_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.15):
    n = len(X)
    split = int(n * (1 - val_frac))
    return X[:split], y[:split], X[split:], y[split:]


def train_gru(
    X_train: np.ndarray,
    y_train: np.ndarray,
    device: str = "cpu",
) -> GRUNet:
    """
    Train with MSE loss + Adam.  15% of windows held out as validation for
    early stopping (patience=PATIENCE epochs without improvement).
    Returns the checkpoint with the lowest validation loss.
    """
    X_tr, y_tr, X_val, y_val = _val_split(X_train, y_train)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=BATCH_SIZE,
    )

    model = GRUNet(n_features=X_train.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=5, factor=0.5, min_lr=1e-5
    )
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    patience_count = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item() * len(xb)
        val_loss /= len(X_val)
        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            lr_now = opt.param_groups[0]["lr"]
            print(f"    Epoch {epoch:3d}/{EPOCHS}  val_loss = {val_loss:.2f}  lr = {lr_now:.2e}")

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"    Early stopping at epoch {epoch}  (best val_loss = {best_loss:.2f})")
                break

    model.load_state_dict(best_state)
    return model


def predict_gru(model: GRUNet, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X).to(device))
    return preds.cpu().numpy()
