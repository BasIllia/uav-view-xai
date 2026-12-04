"""Підготовка набору VisioDECT: структура папок і CSV з рамками -> frames.csv / manifest.csv.

Очікувана структура (регістр назв папок не важливий, як у Windows):

    <корінь>/<Модель>/images/<Сценарій>/<файл>.jpg
    <корінь>/<Модель>/labels/<Сценарій>/<будь-яка назва>.csv

CSV без заголовка, по одному рядку на рамку:
    клас, x, y, w, h, ім'я_файлу, ширина_кадру, висота_кадру
де (x, y) — лівий верхній кут рамки в пікселях.

Що робить підготовка:
  * клас БПЛА = назва папки моделі; сценарій (Cloudy/Evening/Sunny) зберігається в окремій колонці;
  * сміттєві рамки (як 1×1 px) відкидаються, якщо на кадрі кілька рамок — береться найбільша;
  * рамки обрізаються до меж кадру;
  * ГРУПА (для розбиття train/val/test без витоку) = блок із `block` послідовних кадрів однієї
    пари (модель, сценарій). Номера відео в іменах файлів немає, тому це наближення: сусідні кадри
    лишаються разом, а межі блоків можуть розділяти лише віддалені в часі кадри.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
FRAME_COLS = ["path", "class", "view", "group", "x", "y", "w", "h", "scenario"]


@dataclass
class Stats:
    csv_rows: int = 0
    kept: int = 0
    missing_image: int = 0
    no_valid_box: int = 0
    extra_boxes_dropped: int = 0
    skipped_scenarios: list = field(default_factory=list)
    per_class: Counter = field(default_factory=Counter)


def find_dir(parent: Path, name: str) -> Path | None:
    """Підпапка з назвою name без урахування регістру."""
    if not parent.is_dir():
        return None
    for p in parent.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    return None


def read_label_csv(path: Path) -> list[dict]:
    """Читає CSV рамок (без заголовка; заголовок, якщо є, пропускається)."""
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            r = [c.strip() for c in r]
            if len(r) < 6 or not r[0]:
                continue
            try:
                x, y, w, h = (float(v) for v in r[1:5])
            except ValueError:                       # рядок-заголовок
                continue
            width = float(r[6]) if len(r) > 6 and r[6] else 0.0
            height = float(r[7]) if len(r) > 7 and r[7] else 0.0
            out.append(dict(label=r[0], x=x, y=y, w=w, h=h, file=r[5], W=width, H=height))
    return out


def frame_index(name: str, fallback: int) -> int:
    """Номер кадру з імені: «Model_Cloudy (123).jpg» -> 123."""
    m = re.search(r"\((\d+)\)", name) or re.search(r"(\d+)(?=\.[A-Za-z0-9]+$)", name)
    return int(m.group(1)) if m else fallback


def _clip(b: dict) -> tuple[int, int, int, int] | None:
    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
    x0, y0 = max(x, 0.0), max(y, 0.0)
    x1 = x + w if not b["W"] else min(x + w, b["W"])
    y1 = y + h if not b["H"] else min(y + h, b["H"])
    if x1 <= x0 or y1 <= y0:
        return None
    return int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))


def build_frames(root: str | Path, min_side: int = 8, block: int = 100, log=print) -> tuple[list[dict], Stats]:
    """Збирає список кадрів з рамками з усієї структури VisioDECT."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Папку {root} не знайдено.")
    st = Stats()
    rows: list[dict] = []
    models = [m for m in sorted(root.iterdir()) if m.is_dir() and find_dir(m, "images") and find_dir(m, "labels")]
    if not models:
        raise ValueError(f"У {root} не знайдено папок виду <Модель>/images і <Модель>/labels.")
    for mdir in models:
        cls = mdir.name
        img_root, lab_root = find_dir(mdir, "images"), find_dir(mdir, "labels")
        for sdir in sorted(p for p in img_root.iterdir() if p.is_dir()):
            scen = sdir.name.capitalize()
            ldir = find_dir(lab_root, sdir.name)
            csvs = sorted(p for p in ldir.iterdir() if p.suffix.lower() == ".csv") if ldir else []
            if not csvs:
                st.skipped_scenarios.append(f"{cls}/{sdir.name}")
                log(f"Увага: для {cls}/{sdir.name} не знайдено CSV з мітками — пропущено.")
                continue
            images = {p.name.lower(): p for p in sdir.iterdir() if p.suffix.lower() in IMG_EXT}
            boxes: dict[str, list[dict]] = {}
            for cf in csvs:
                for b in read_label_csv(cf):
                    st.csv_rows += 1
                    boxes.setdefault(b["file"].lower(), []).append(b)
            cell = []
            for key, bl in boxes.items():
                img = images.get(key)
                if img is None:
                    st.missing_image += 1
                    continue
                valid = [cb for cb in (_clip(b) for b in bl) if cb and min(cb[2], cb[3]) >= min_side]
                if not valid:
                    st.no_valid_box += 1
                    continue
                st.extra_boxes_dropped += len(bl) - 1
                best = max(valid, key=lambda cb: cb[2] * cb[3])      # якщо рамок кілька — найбільша
                cell.append((frame_index(img.name, len(cell)), img, best))
            for idx, img, (x, y, w, h) in sorted(cell, key=lambda t: (t[0], t[1].name)):
                rows.append(dict(path=str(img.resolve()), **{"class": cls}, view="",
                                 group=f"{cls}/{scen}/blk{idx // block:03d}",
                                 x=x, y=y, w=w, h=h, scenario=scen))
                st.kept += 1
                st.per_class[cls] += 1
    if not rows:
        raise ValueError("Не вдалося зібрати жодного кадру з валідною рамкою. Перевірте структуру папок і CSV.")
    return rows, st


def write_frames(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def read_frames(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("x", "y", "w", "h"):
            r[k] = int(float(r[k]))
    return rows


def merge_views(frames_csv: str | Path, views_csv: str | Path, out_csv: str | Path,
                skip_tokens: tuple = ("", "(пропустити)")) -> tuple[Path, int]:
    """Залишає лише розмічені кадри й підставляє колонку view. Повертає (шлях, кількість рядків)."""
    frames = read_frames(frames_csv)
    views = read_views(views_csv)
    rows = []
    for r in frames:
        v = views.get(r["path"], "")
        if v not in skip_tokens:
            rows.append({**r, "view": v})
    if not rows:
        raise ValueError("У файлі розмітки немає жодного кадру з ракурсом.")
    return write_frames(rows, out_csv), len(rows)


def read_views(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8-sig") as f:
        return {r["path"]: r["view"] for r in csv.DictReader(f) if r.get("path")}
