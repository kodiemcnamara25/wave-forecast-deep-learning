"""Plain PyTorch training loop: pinball loss, AdamW, LR plateau schedule, early stopping."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pinball_loss(pred: torch.Tensor, y: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """pred [B,H,Q], y [B,H], quantiles [Q]."""
    diff = y.unsqueeze(-1) - pred
    return torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean()


@torch.no_grad()
def _eval_loss(model, loader, quantiles, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = pinball_loss(model(xb), yb, quantiles)
        total += loss.item() * len(xb)
        n += len(xb)
    return total / max(n, 1)


def fit(model: nn.Module, train_ds, val_ds, cfg: dict, quantiles: list[float],
        device: torch.device | None = None, verbose: bool = True):
    device = device or get_device()
    model.to(device)
    q = torch.tensor(quantiles, dtype=torch.float32, device=device)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg.get("num_workers", 0), drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"] * 2, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = pinball_loss(model(xb), yb, q)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            running += loss.item() * len(xb)
            n += len(xb)
        val_loss = _eval_loss(model, val_loader, q, device)
        sched.step(val_loss)
        history.append({"epoch": epoch, "train_loss": running / n, "val_loss": val_loss})
        if verbose:
            print(f"    epoch {epoch:02d}  train {running / n:.4f}  val {val_loss:.4f}")
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model: nn.Module, ds, batch_size: int = 512, device: torch.device | None = None) -> np.ndarray:
    device = device or get_device()
    model.to(device).eval()
    outs = [model(xb.to(device)).cpu().numpy() for xb, _ in DataLoader(ds, batch_size=batch_size)]
    return np.concatenate(outs, axis=0)  # [N, H, Q]
