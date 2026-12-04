"""Невелика згорткова мережа з двома виходами: клас БПЛА та ракурс.

Друга голова (ракурс) потрібна, щоб у реальному застосуванні ракурс не
доводилося вказувати вручну: його оцінює сама модель.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class UavNet(nn.Module):
    def __init__(self, n_classes: int, n_views: int, width: int = 16):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(1, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(),
            nn.MaxPool2d(2),                                         # 32x32
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(),
            nn.MaxPool2d(2),                                         # 16x16
            nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(),
            nn.Conv2d(4 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(),
        )
        # Остання згорткова карта (16x16) використовується в Grad-CAM.
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.drop = nn.Dropout(0.3)
        self.cls_head = nn.Linear(4 * w * 16, n_classes)
        self.view_head = nn.Linear(4 * w * 16, n_views)
        self.cfg = dict(n_classes=n_classes, n_views=n_views, width=width)

    def forward(self, x, return_features: bool = False):
        f = self.features(x)
        g = self.drop(self.pool(f).flatten(1))
        out = (self.cls_head(g), self.view_head(g))
        return (out, f) if return_features else out


def _tensor(X: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))[:, None].to(device)


@torch.no_grad()
def predict(model: UavNet, X: np.ndarray, device: str = "cpu", batch: int = 256):
    """Повертає ймовірності класів (N,K) та ракурсів (N,M)."""
    model.eval()
    pc, pv = [], []
    for i in range(0, len(X), batch):
        lc, lv = model(_tensor(X[i:i + batch], device))
        pc.append(F.softmax(lc, 1).cpu().numpy())
        pv.append(F.softmax(lv, 1).cpu().numpy())
    return np.concatenate(pc), np.concatenate(pv)


def _augment(xb: np.ndarray, rng: np.random.Generator, flip: bool, shift: bool) -> np.ndarray:
    """Аугментація навчального пакета (N,H,W): дзеркало, зсув, зміна яскравості/контрасту, шум."""
    n, h, w = xb.shape
    if flip:                                   # дзеркало не змінює ні клас, ні ракурс (якщо ракурси не «ліво/право»)
        f = rng.random(n) < 0.5
        xb = np.where(f[:, None, None], xb[:, :, ::-1], xb)
    if shift:
        p = max(2, h // 16)
        pad = np.pad(xb, ((0, 0), (p, p), (p, p)), mode="edge")
        out = np.empty_like(xb)
        for i in range(n):
            dy, dx = rng.integers(0, 2 * p + 1, 2)
            out[i] = pad[i, dy:dy + h, dx:dx + w]
        c = rng.uniform(0.8, 1.2, (n, 1, 1))
        b = rng.uniform(-0.08, 0.08, (n, 1, 1))
        xb = np.clip((out - 0.5) * c + 0.5 + b + rng.normal(0, 0.01, out.shape), 0.0, 1.0)
    return np.ascontiguousarray(xb, dtype=np.float32)


def _class_weights(y: np.ndarray, k: int, device: str) -> torch.Tensor:
    """Обернено пропорційні частоті ваги (для незбалансованих реальних наборів)."""
    cnt = np.bincount(np.asarray(y, np.int64), minlength=k).astype(np.float64)
    w = np.where(cnt > 0, cnt.sum() / (k * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_model(ds, epochs: int = 12, batch: int = 64, lr: float = 2e-3, seed: int = 0,
                device: str | None = None, log=print, width: int = 16, flip: bool = True,
                augment: bool = False, balanced: bool = False):
    """Навчає модель на ds (розбиття train/val). Повертає (model, history).

    flip      - випадкове дзеркало (вимкніть, якщо серед ракурсів є «ліво/право»);
    augment   - зсув, зміна яскравості/контрасту й шум (корисно для реальних зображень);
    balanced  - ваги класів і ракурсів обернено пропорційні їх частоті в train.
    """
    device = device or get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = ds.idx("train"), ds.idx("val")
    K, M = len(ds.class_names), len(ds.view_names)
    model = UavNet(K, M, width=width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(tr) / batch)))
    wc = _class_weights(ds.y[tr], K, device) if balanced else None
    wv = _class_weights(ds.v[tr], M, device) if balanced else None
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb = _augment(ds.X[b], rng, flip, augment)
            lc, lv = model(_tensor(xb, device))
            loss = F.cross_entropy(lc, torch.from_numpy(np.asarray(ds.y[b], np.int64)).to(device), weight=wc) \
                + 0.5 * F.cross_entropy(lv, torch.from_numpy(np.asarray(ds.v[b], np.int64)).to(device), weight=wv)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        pc, pv = predict(model, ds.X[va], device)
        acc_c = float((pc.argmax(1) == ds.y[va]).mean())
        acc_v = float((pv.argmax(1) == ds.v[va]).mean())
        hist.append(dict(epoch=ep + 1, loss=tot / len(tr), val_acc_class=acc_c, val_acc_view=acc_v))
        log(f"епоха {ep + 1:2d}/{epochs}  loss={tot / len(tr):.3f}  val клас={acc_c:.3f}  val ракурс={acc_v:.3f}")
        if acc_c + acc_v > best:
            best = acc_c + acc_v
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), hist


def save_model(model: UavNet, path, class_names, view_names):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": model.cfg,
                "class_names": list(class_names), "view_names": list(view_names)}, path)


def load_model(path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = UavNet(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck["class_names"], ck["view_names"]
