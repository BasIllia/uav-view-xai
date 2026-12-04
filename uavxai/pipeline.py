"""Повний цикл: дані -> навчання -> значущість -> ракурсна матриця -> перевірки К1-К5.

Результати зберігаються в папку artifacts/:
    model.pt       ваги моделі
    analysis.pkl   усі таблиці для веб-застосунку
    report.json    короткий звіт з головними числами (зручно для тексту роботи)
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import analysis as an
from . import xai
from .data import Dataset, load_dataset, make_synthetic
from .model import get_device, predict, save_model, train_model


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    m = np.zeros((k, k), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def _timing(model, X, groups, n_groups, bg, device) -> dict:
    """К5: час на один кадр, мс."""
    X = X[:64]
    tgt = predict(model, X, device)[0].argmax(1)
    out = {}
    t = time.perf_counter()
    predict(model, X, device)
    out["predict"] = (time.perf_counter() - t) / len(X) * 1000
    for m in xai.METHODS:
        t = time.perf_counter()
        xai.compute_phi(model, X, groups[:64], n_groups, tgt, m, bg[:64], device)
        out[m] = (time.perf_counter() - t) / len(X) * 1000
    return out


def run_all(out_dir: str = "artifacts", data_dir: str | None = None, n_per_cell: int = 220,
            epochs: int = 12, seed: int = 0, device: str | None = None, fast: bool = False,
            log=print, progress=None, size: int = 64, root: str | None = None,
            max_per_cell: int | None = None, width: int = 16, flip: bool = True,
            augment: bool = False, balanced: bool = False) -> dict:
    """data_dir: папка <клас>/<ракурс>/... або CSV-маніфест; None = синтетичний генератор."""
    device = device or get_device()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_perm = 1000
    if fast:
        n_per_cell, epochs, n_perm = min(n_per_cell, 60), min(epochs, 3), 100

    def prog(f, msg):
        log(msg)
        if progress:
            progress(f, msg)

    # 1. дані
    prog(0.02, "Підготовка даних...")
    ds: Dataset = (load_dataset(data_dir, size=size, seed=seed, root=root, max_per_cell=max_per_cell, log=log)
                   if data_dir else make_synthetic(n_per_cell, size=size, seed=seed))
    K, M = len(ds.class_names), len(ds.view_names)
    log(f"Набір: {ds.name}; розбиття {ds.split_mode}")
    log(f"Зображень: {len(ds.X)}  (train {len(ds.idx('train'))}, val {len(ds.idx('val'))}, "
        f"test {len(ds.idx('test'))}), класів {K}, ракурсів {M}, розмір {ds.size}×{ds.size}")

    # 2. навчання
    prog(0.08, "Навчання моделі...")
    model, hist = train_model(ds, epochs=epochs, seed=seed, device=device, log=log, width=width,
                              flip=flip, augment=augment, balanced=balanced)
    save_model(model, out / "model.pt", ds.class_names, ds.view_names)

    # 3. К1: якість класифікації на тесті
    te, va = ds.idx("test"), ds.idx("val")
    pc, pv = predict(model, ds.X[te], device)
    pred_c, pred_v = pc.argmax(1), pv.argmax(1)
    acc = float((pred_c == ds.y[te]).mean())
    per_view_acc = [float((pred_c[ds.v[te] == a] == ds.y[te][ds.v[te] == a]).mean())
                    if (ds.v[te] == a).any() else float("nan") for a in range(M)]
    glob = dict(acc=acc, f1=macro_f1(ds.y[te], pred_c, K), view_acc=float((pred_v == ds.v[te]).mean()),
                per_view_acc=per_view_acc, confusion=confusion(ds.y[te], pred_c, K),
                view_confusion=confusion(ds.v[te], pred_v, M), history=hist)
    log(f"К1: точність {acc:.3f}, macro-F1 {glob['f1']:.3f}, точність ракурсу {glob['view_acc']:.3f}")

    # 4. значущість, ракурсна матриця, перевірки
    ev = np.concatenate([va, te])                    # val + test для побудови Phi
    pc_ev, _ = predict(model, ds.X[ev], device)
    correct = pc_ev.argmax(1) == ds.y[ev]            # Phi будуємо за правильними передбаченнями
    modes = {}
    if ds.parts is not None:
        modes["parts"] = (ds.parts, len(ds.part_names), list(ds.part_names))
    modes["grid"] = (xai.grid_groups(len(ds.X), ds.size), 16, xai.grid_names(4))

    res: dict = {}
    steps = len(modes) * len(xai.METHODS)
    done = 0
    for mode, (groups_all, P, gnames) in modes.items():
        groups = groups_all
        bg_all = xai.estimate_bg(ds.X, ds.parts if mode == "parts" else None)
        # у режимі "parts" фон (група 0) не є деталлю БПЛА: його не видаляємо
        exclude = (0,) if mode == "parts" else ()
        res[mode] = {"group_names": gnames, "methods": {}}
        for method in xai.METHODS:
            prog(0.25 + 0.7 * done / steps, f"Значущість: {mode} / {xai.METHODS[method]}...")
            done += 1
            phi_ev = xai.compute_phi(model, ds.X[ev], groups[ev], P, ds.y[ev], method, bg_all[ev], device)
            v_ev, y_ev = ds.v[ev], ds.y[ev]
            phi_c, v_c, y_c = phi_ev[correct], v_ev[correct], y_ev[correct]

            Phi, cnt = an.phi_matrix(phi_c, v_c, M)
            per_class = np.stack([an.phi_matrix(phi_c, v_c, M, mask=(y_c == c))[0] for c in range(K)])
            per_class_cnt = np.array([[int(((y_c == c) & (v_c == a)).sum()) for a in range(M)] for c in range(K)])
            js = an.js_tests(phi_c, v_c, M, n_perm=n_perm, seed=seed)
            stab = an.split_half_stability(phi_c, v_c, M, seed=seed)

            # К2: профілі з val (правильні передбачення), оцінка на test (передбачення моделі)
            nva = len(va)
            sel_va = correct[:nva]
            prof = an.fit_profiles(phi_ev[:nva][sel_va], ds.y[va][sel_va], ds.v[va][sel_va], K, M)
            bg_te = bg_all[te]
            phi_or = xai.compute_phi(model, ds.X[te], groups[te], P, pred_c, method, bg_te, device)
            present = an.present_groups(groups[te], P, exclude=exclude)
            dele = an.deletion_study(model, ds.X[te], groups[te], bg_te, pred_c, pred_v, phi_or,
                                     present, prof, seed=seed, device=device)
            log(f"  К2 [{mode}/{method}] AUC видалення: " +
                ", ".join(f"{k}={v['mean']:.3f}" for k, v in dele["summary"].items()))
            res[mode]["methods"][method] = dict(
                phi_hat=Phi, counts=cnt, per_class=per_class, per_class_counts=per_class_cnt,
                js=js["js"], js_p=js["p"], js_within=js["within"], stability=stab,
                profiles=prof, deletion=dele)

    # 5. К5: час
    mode0 = "parts" if "parts" in modes else "grid"
    g0, P0, _ = modes[mode0]
    timing = _timing(model, ds.X[te], g0[te], P0, xai.estimate_bg(ds.X[te], None), device)

    analysis = dict(class_names=ds.class_names, view_names=ds.view_names,
                    part_names=ds.part_names, global_=glob, modes=res, timing=timing,
                    source=ds.name, split_mode=ds.split_mode, counts=ds.counts(),
                    train_opts=dict(flip=flip, augment=augment, balanced=balanced, width=width),
                    n=dict(train=len(ds.idx("train")), val=len(va), test=len(te)),
                    size=ds.size, seed=seed, epochs=epochs)
    with open(out / "analysis.pkl", "wb") as f:
        pickle.dump(analysis, f)
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(_report(analysis), f, ensure_ascii=False, indent=2)
    prog(1.0, "Готово.")
    return analysis


def _report(a: dict) -> dict:
    g = a["global_"]
    cnt = a["counts"]
    distribution = {
        name: {c: dict(zip(a["view_names"], map(int, cnt[s, i]))) for i, c in enumerate(a["class_names"])}
        for s, name in enumerate(("train", "val", "test"))}
    rep = dict(
        джерело=a["source"], розбиття=a["split_mode"], розмір_зображення=a["size"],
        налаштування_навчання=a["train_opts"], розмір=a["n"], розподіл=distribution,
        К1=dict(accuracy=g["acc"], macro_f1=g["f1"], точність_ракурсу=g["view_acc"],
                точність_за_ракурсами=dict(zip(a["view_names"], g["per_view_acc"]))),
        К5_мс_на_кадр=a["timing"], режими={})
    for mode, r in a["modes"].items():
        rep["режими"][mode] = {}
        for m, d in r["methods"].items():
            js = d["js"]
            iu = np.triu_indices(len(js), 1)
            rep["режими"][mode][m] = dict(
                К2_AUC_видалення={k: round(v["mean"], 4) for k, v in d["deletion"]["summary"].items()},
                К2_парні_порівняння=d["deletion"]["paired"],
                К3_середній_JS_між_ракурсами=float(np.nanmean(js[iu])),
                К3_базовий_JS_у_межах_ракурсу=float(np.nanmean(d["js_within"])),
                К3_частка_значущих_пар=float(np.mean(d["js_p"][iu] < 0.05)),
                К4_стабільність_Спірмен=float(np.nanmean(d["stability"])))
    return rep
