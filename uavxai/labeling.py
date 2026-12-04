"""Допоміжні функції для ручної розмітки ракурсу (сторінка label_views.py).

Принципи розмітки, які враховано:
  * вибірка рівномірна за класами й розкидана по групах (різні відео/сцени), а не підряд;
  * порядок кадрів перемішаний, а назва класу за замовчуванням прихована («сліпа» розмітка),
    щоб знання класу не впливало на вибір ракурсу;
  * розмітка зберігається після кожного кліка, її можна продовжити пізніше.
"""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path

from PIL import Image

DEFAULT_VIEWS = ["Спереду/ззаду", "Збоку", "Знизу", "Під кутом 3/4"]
SKIP = "(пропустити)"


def pick_sample(rows: list[dict], per_class: int = 150, min_box: int = 40, seed: int = 0) -> list[dict]:
    """Стратифікована вибірка кадрів для розмітки: по per_class на клас, лише рамки від min_box px,
    групи обираються по колу, щоб кадри були з різних відрізків відео."""
    rng = random.Random(seed)
    by_cls: dict[str, list[dict]] = {}
    for r in rows:
        if max(r["w"], r["h"]) >= min_box:
            by_cls.setdefault(r["class"], []).append(r)
    out: list[dict] = []
    for cls in sorted(by_cls):
        groups: dict[str, list[dict]] = {}
        for r in by_cls[cls]:
            groups.setdefault(r["group"], []).append(r)
        for g in groups.values():
            rng.shuffle(g)
        keys = sorted(groups)
        rng.shuffle(keys)
        picked: list[dict] = []
        while len(picked) < per_class and any(groups[k] for k in keys):
            for k in keys:
                if groups[k] and len(picked) < per_class:
                    picked.append(groups[k].pop())
        out.extend(picked)
    rng.shuffle(out)
    return out


def preview(row: dict, out: int = 420, context: float = 2.0) -> Image.Image:
    """Кольорова обрізка навколо рамки (сторона = context × більша сторона рамки), збільшена до out px."""
    im = Image.open(row["path"]).convert("RGB")
    cx, cy = row["x"] + row["w"] / 2, row["y"] + row["h"] / 2
    s = max(int(round(max(row["w"], row["h"]) * context)), 48)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    canvas = Image.new("RGB", (s, s), (128, 128, 128))
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + s, im.width), min(y0 + s, im.height)
    if ix1 > ix0 and iy1 > iy0:
        canvas.paste(im.crop((ix0, iy0, ix1, iy1)), (ix0 - x0, iy0 - y0))
    return canvas.resize((out, out), Image.LANCZOS)


def save_views(path: str | Path, views: dict[str, str]) -> None:
    """Атомарно записує розмітку (path,view); порядок = порядок розмітки."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "view"])
        w.writerows(views.items())
    os.replace(tmp, p)
