"""Значущість ознак: Grad-CAM і оклюзія груп. Групи ознак g_p задаються картою
груп (N, H, W): кожен піксель належить рівно одній групі.

Це реалізація формули (1.1) з розділу 1: phi_p(x, y) = A(f, x, y, g_p).
Результат A нормується до ЧАСТОК (сума по групах = 1), тому різні зображення
та ракурси можна порівнювати між собою.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import UavNet, _tensor, predict

METHODS = {"gradcam": "Grad-CAM", "occlusion": "Оклюзія груп"}


# ------------------------------------------------------------------- групи
def grid_groups(n: int, size: int, cells: int = 4) -> np.ndarray:
    """Регулярна сітка cells x cells: P = cells^2 груп (працює для будь-яких зображень)."""
    c = size // cells
    idx = np.minimum(np.arange(size) // c, cells - 1)
    ids = (idx[:, None] * cells + idx[None, :]).astype(np.uint8)
    return np.broadcast_to(ids, (n, size, size)).copy()


def grid_names(cells: int = 4) -> list[str]:
    return [f"р{r + 1}с{c + 1}" for r in range(cells) for c in range(cells)]


def estimate_bg(X: np.ndarray, parts: np.ndarray | None = None) -> np.ndarray:
    """Значення, яким «вимикаємо» групу: медіана фону (або всього зображення)."""
    out = np.empty(len(X), np.float32)
    for i in range(len(X)):
        if parts is not None and (parts[i] == 0).any():
            out[i] = np.median(X[i][parts[i] == 0])
        else:
            out[i] = np.median(X[i])
    return out


# ---------------------------------------------------------------- Grad-CAM
def gradcam(model: UavNet, X: np.ndarray, target: np.ndarray, device: str = "cpu",
            batch: int = 128) -> np.ndarray:
    """Grad-CAM для цільового класу. Повертає карти (N, H, W) у діапазоні 0..1."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = _tensor(X[i:i + batch], device)
        tb = torch.from_numpy(np.asarray(target[i:i + batch], np.int64)).to(device)
        with torch.enable_grad():
            (logits, _), feats = model(xb, return_features=True)
            score = logits.gather(1, tb[:, None]).sum()
            grads = torch.autograd.grad(score, feats)[0]
        alpha = grads.mean(dim=(2, 3), keepdim=True)             # вагові коефіцієнти каналів
        cam = F.relu((alpha * feats).sum(1, keepdim=True))        # лише позитивний внесок
        cam = F.interpolate(cam, size=xb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mx = cam.flatten(1).max(1)[0].clamp_min(1e-8)
        out.append((cam / mx[:, None, None]).detach().cpu().numpy())
    return np.concatenate(out)


def group_shares(heat: np.ndarray, groups: np.ndarray, n_groups: int, eps: float = 1e-8) -> np.ndarray:
    """Частка сумарної карти важливості, що припадає на кожну групу: (N, P)."""
    N = len(heat)
    g = groups.reshape(N, -1).astype(np.int64)
    h = heat.reshape(N, -1).astype(np.float64)
    out = np.stack([(h * (g == p)).sum(1) for p in range(n_groups)], 1)
    tot = out.sum(1, keepdims=True)
    return np.where(tot > eps, out / np.maximum(tot, eps), 0.0)


# ----------------------------------------------------------------- оклюзія
def target_prob(model: UavNet, X: np.ndarray, target: np.ndarray, device: str = "cpu") -> np.ndarray:
    pc, _ = predict(model, X, device)
    return pc[np.arange(len(X)), np.asarray(target, np.int64)]


def occlusion_shares(model: UavNet, X: np.ndarray, groups: np.ndarray, n_groups: int,
                     target: np.ndarray, bg: np.ndarray, device: str = "cpu",
                     min_pixels: int = 4, eps: float = 1e-8) -> np.ndarray:
    """Падіння ймовірності цільового класу, коли групу замінено на фон (нормоване)."""
    base = target_prob(model, X, target, device)
    out = np.zeros((len(X), n_groups))
    for p in range(n_groups):
        mask = groups == p
        present = mask.reshape(len(X), -1).sum(1) >= min_pixels
        if not present.any():
            continue
        Xp = np.where(mask, bg[:, None, None], X).astype(np.float32)
        drop = np.maximum(base - target_prob(model, Xp, target, device), 0.0)
        out[:, p] = np.where(present, drop, 0.0)
    tot = out.sum(1, keepdims=True)
    return np.where(tot > eps, out / np.maximum(tot, eps), 0.0)


def compute_phi(model: UavNet, X: np.ndarray, groups: np.ndarray, n_groups: int,
                target: np.ndarray, method: str, bg: np.ndarray, device: str = "cpu") -> np.ndarray:
    """phi_p(x, y) для всіх зображень: (N, P), кожен рядок = частки (сума 1 або 0)."""
    if method == "gradcam":
        return group_shares(gradcam(model, X, target, device), groups, n_groups)
    if method == "occlusion":
        return occlusion_shares(model, X, groups, n_groups, target, bg, device)
    raise ValueError(f"Невідомий метод: {method}")
