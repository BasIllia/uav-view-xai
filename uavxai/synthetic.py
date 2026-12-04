"""Генератор синтетичних зображень БПЛА з відомим ракурсом і маскою частин.

Навіщо це потрібно. У відкритих наборах (Anti-UAV, DUT Anti-UAV та ін.) немає
розмітки ракурсу, тому для демонстрації методу ми будуємо прості 3D-моделі
БПЛА (хмари точок), проєктуємо їх ортогонально під заданим азимутом і
елевацією та отримуємо:
  * зображення (відтінки сірого);
  * маску частин (фон, корпус, ротори, промені/балки, крила/оперення),
    яка потрібна для груп ознак у методі.

Це ІГРАШКОВА модель: реальні дрони виглядають складніше. Але вона дозволяє
перевірити сам метод, бо ракурс відомий точно.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

CLASS_NAMES = ["Квадрокоптер", "Гексакоптер", "Літак", "VTOL-гібрид"]
VIEW_NAMES = ["Спереду", "Збоку", "Зверху", "Під кутом 45°"]
# Номінальні ракурси (азимут, елевація) у градусах.
VIEW_ANGLES = [(0.0, 8.0), (90.0, 8.0), (0.0, 85.0), (45.0, 35.0)]
# Індекси частин у масці: 0 фон, 1 корпус, 2 ротори, 3 промені, 4 крила.
PART_NAMES = ["Фон", "Корпус", "Ротори", "Промені/балки", "Крила/оперення"]
_PART_INTENSITY = np.array([0.0, 1.0, 0.70, 0.85, 0.95], dtype=np.float32)


# ---------------------------------------------------------------- примітиви
def _ellipsoid(rng, c, a, n):
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p *= rng.uniform(size=(n, 1)) ** (1 / 3)  # рівномірно по об'єму
    return np.asarray(c) + p * np.asarray(a)


def _disc(rng, c, r, n):
    rad = r * np.sqrt(rng.uniform(size=n))
    th = rng.uniform(0, 2 * np.pi, size=n)
    return np.stack([c[0] + rad * np.cos(th), c[1] + rad * np.sin(th), np.full(n, c[2])], 1)


def _segment(rng, a, b, n, thick=0.012):
    t = rng.uniform(size=(n, 1))
    p = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
    return p + rng.normal(scale=thick, size=(n, 3))


def _box(rng, lo, hi, n):
    return rng.uniform(lo, hi, size=(n, 3))


def uav_points(cls: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Хмара точок БПЛА класу `cls` та номер частини для кожної точки."""
    pts, lab = [], []

    def add(p, part):
        pts.append(p)
        lab.append(np.full(len(p), part, dtype=np.uint8))

    if cls in (0, 1):  # мультикоптери
        n_rot = 4 if cls == 0 else 6
        radius = 0.62 if cls == 0 else 0.70
        start = 45.0 if cls == 0 else 0.0
        r_rot = 0.26 if cls == 0 else 0.22
        add(_ellipsoid(rng, (0, 0, 0), (0.17, 0.17, 0.07) if cls == 0 else (0.20, 0.20, 0.07), 2500), 1)
        for k in range(n_rot):
            ang = np.deg2rad(start + 360.0 * k / n_rot)
            c = (radius * np.cos(ang), radius * np.sin(ang), 0.06)
            add(_segment(rng, (0, 0, 0), c, 350), 3)
            add(_disc(rng, c, r_rot, 700), 2)
    elif cls == 2:  # літак (фіксоване крило)
        add(_ellipsoid(rng, (0, 0, 0), (0.07, 0.60, 0.07), 2500), 1)
        add(_box(rng, (-0.85, -0.05, -0.01), (0.85, 0.18, 0.01), 3500), 4)  # крило
        add(_box(rng, (-0.28, -0.62, -0.01), (0.28, -0.50, 0.01), 900), 4)  # стабілізатор
        add(_box(rng, (-0.01, -0.62, 0.0), (0.01, -0.48, 0.20), 500), 4)    # кіль
    else:  # VTOL-гібрид: крило + 4 ротори на балках
        add(_ellipsoid(rng, (0, 0, 0), (0.07, 0.55, 0.07), 2500), 1)
        add(_box(rng, (-0.75, -0.04, -0.01), (0.75, 0.16, 0.01), 3000), 4)
        add(_box(rng, (-0.25, -0.58, -0.01), (0.25, -0.47, 0.01), 800), 4)
        add(_box(rng, (-0.01, -0.58, 0.0), (0.01, -0.45, 0.18), 400), 4)
        for sx in (-1, 1):
            add(_segment(rng, (sx * 0.45, -0.32, 0.03), (sx * 0.45, 0.38, 0.03), 300), 3)
            for y in (-0.32, 0.38):
                add(_disc(rng, (sx * 0.45, y, 0.08), 0.20, 600), 2)
    return np.concatenate(pts, 0), np.concatenate(lab, 0)


# ------------------------------------------------------------------- камера
def camera_basis(az_deg: float, el_deg: float):
    """Базис екрана для ортогональної проєкції. az=0, el=0 - вид спереду."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    d = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    r = np.cross([0.0, 0.0, 1.0], d)
    nr = np.linalg.norm(r)
    r = np.array([1.0, 0.0, 0.0]) if nr < 1e-6 else r / nr
    u = np.cross(d, r)
    return r, u, d


def render(cls: int, view: int | None = None, az: float | None = None,
           el: float | None = None, size: int = 64, rng=None, jitter: bool = True):
    """Малює БПЛА. Повертає (зображення [size,size] float32 у 0..1,
    маска частин [size,size] uint8, (az, el) які реально використано).

    Або вказуємо номер ракурсу `view`, або кути `az`, `el` напряму.
    `jitter=True` додає випадкові відхилення кутів, масштабу, поворот кадру,
    зсув, фон і шум (для навчальних даних).
    """
    rng = np.random.default_rng() if rng is None else rng
    if az is None or el is None:
        az0, el0 = VIEW_ANGLES[int(view)]
    else:
        az0, el0 = float(az), float(el)
    if jitter:
        az0 += rng.uniform(-10, 10)
        el0 += rng.uniform(-6, 6)
    el0 = float(np.clip(el0, 0.0, 90.0))

    P, part = uav_points(int(cls), rng)
    r, u, d = camera_basis(az0, el0)
    x, y, depth = P @ r, P @ u, P @ d
    psi = np.deg2rad(rng.uniform(-25, 25)) if jitter else 0.0
    xr = x * np.cos(psi) - y * np.sin(psi)
    yr = x * np.sin(psi) + y * np.cos(psi)
    scale = (size / 2.2) * (rng.uniform(0.75, 1.05) if jitter else 0.95)
    dx, dy = (rng.normal(0, 1.5, 2) if jitter else (0.0, 0.0))
    ix = np.round(size / 2 + xr * scale + dx).astype(int)
    iy = np.round(size / 2 - yr * scale + dy).astype(int)

    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    lin, dep, prt = (iy * size + ix)[ok], depth[ok], part[ok]
    # z-буфер: для кожного пікселя беремо найближчу до камери точку
    order = np.lexsort((dep, lin))
    lin_s = lin[order]
    last = np.r_[lin_s[1:] != lin_s[:-1], True]
    sel = order[last]
    img = np.zeros(size * size, np.float32)
    lab = np.zeros(size * size, np.uint8)
    img[lin[sel]] = _PART_INTENSITY[prt[sel]]
    lab[lin[sel]] = prt[sel]
    img, lab = img.reshape(size, size), lab.reshape(size, size)
    img_d = maximum_filter(img, size=2)  # потовщуємо тонкі промені
    lab_d = maximum_filter(lab, size=2)
    fg = img_d > 0

    # фон: рівень + градієнт + текстура
    gx = np.linspace(-1, 1, size)[None, :] * rng.uniform(-0.06, 0.06)
    gy = np.linspace(-1, 1, size)[:, None] * rng.uniform(-0.06, 0.06)
    tex = gaussian_filter(rng.normal(size=(size, size)), 2) * rng.uniform(0.03, 0.08) * 4
    bg = np.clip(rng.uniform(0.05, 0.28) + gx + gy + tex, 0.0, 0.35)
    out = np.where(fg, img_d * rng.uniform(0.85, 1.0), bg)
    out = gaussian_filter(out, 0.5) + rng.normal(0, rng.uniform(0.01, 0.04), out.shape)
    return np.clip(out, 0, 1).astype(np.float32), np.where(fg, lab_d, 0).astype(np.uint8), (az0, el0)
