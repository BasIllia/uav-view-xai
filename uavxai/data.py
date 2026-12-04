"""Набори даних: синтетичний генератор та завантаження власних зображень.

Програма вміє навчатися на будь-якому наборі, який можна описати трьома полями
для кожного зображення: КЛАС БПЛА, РАКУРС і сам файл. Підтримано два формати.

1) Папки:   <корінь>/<клас>/<ракурс>/*.png|jpg
   Якщо всередині папки ракурсу є підпапки (наприклад, відеопослідовності), кожна
   підпапка стає ГРУПОЮ: усі її кадри потрапляють в одну вибірку (train/val/test),
   щоб сусідні кадри одного відео не опинилися одночасно в навчанні й тесті.

2) CSV-маніфест (рекомендовано для реальних наборів):
       path,class,view[,split][,group][,x,y,w,h]
   path   - шлях до файлу (відносно CSV або --root);
   class  - клас БПЛА;  view - ракурс (розмічається вручну або з метаданих);
   split  - train | val | test (необов'язково; інакше ділимо автоматично);
   group  - ідентифікатор відео/сцени (необов'язково, див. вище);
   x,y,w,h- рамка БПЛА в пікселях (необов'язково): зображення обрізається по рамці
            з невеликим запасом, що критично для кадрів, де дрон займає малу ділянку.

Ракурс у відкритих наборах (Anti-UAV, DUT Anti-UAV та ін.) зазвичай не розмічений,
тому його потрібно додати самостійно (хоча б грубо: спереду, збоку, зверху, знизу).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import synthetic as syn

SPLITS = {"train": 0, "val": 1, "test": 2}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                  "validation": "val", "test": "test", "testing": "test"}
DEFAULT_FRACS = (0.64, 0.18, 0.18)


@dataclass
class Dataset:
    X: np.ndarray                 # (N, H, W) float32, значення 0..1
    y: np.ndarray                 # (N,) клас
    v: np.ndarray                 # (N,) ракурсний клас
    parts: np.ndarray | None      # (N, H, W) uint8 маска частин або None
    split: np.ndarray             # (N,) 0 train, 1 val, 2 test
    class_names: list[str]
    view_names: list[str]
    part_names: list[str] | None = None
    name: str = ""                # назва набору (для звіту)
    split_mode: str = ""          # як зроблено розбиття (для звіту)
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        # На Windows numpy за замовчуванням дає int32, а PyTorch для міток потребує int64.
        self.y = np.asarray(self.y, dtype=np.int64)
        self.v = np.asarray(self.v, dtype=np.int64)
        self.split = np.asarray(self.split, dtype=np.int64)

    def idx(self, name: str) -> np.ndarray:
        return np.where(self.split == SPLITS[name])[0]

    @property
    def size(self) -> int:
        return int(self.X.shape[-1])

    def counts(self) -> np.ndarray:
        """Кількість зображень: (3 вибірки, K класів, M ракурсів)."""
        K, M = len(self.class_names), len(self.view_names)
        out = np.zeros((3, K, M), int)
        np.add.at(out, (self.split, self.y, self.v), 1)
        return out


# ------------------------------------------------------------------ розбиття
def _alloc(n: int, fracs) -> tuple[int, int]:
    """Скільки з n одиниць віддати у val і test (мінімум по 1, якщо n >= 3)."""
    if n < 3:
        return 0, 0
    nv = max(1, int(round(fracs[1] * n)))
    nt = max(1, int(round(fracs[2] * n)))
    while nv + nt >= n:
        if nv >= nt and nv > 1:
            nv -= 1
        elif nt > 1:
            nt -= 1
        else:
            break
    return nv, nt


def assign_splits(y: np.ndarray, v: np.ndarray, groups: np.ndarray | None,
                  fracs=DEFAULT_FRACS, seed: int = 0) -> np.ndarray:
    """Розбиття на train/val/test.

    Без груп: окремо для кожної пари (клас, ракурс), тому в кожній вибірці є всі ракурси.
    З групами: кожна група (відео/сцена) цілком потрапляє в одну вибірку; групи
    розподіляються окремо для кожного класу. Так виключається витік між сусідніми кадрами.
    """
    rng = np.random.default_rng(seed)
    split = np.zeros(len(y), np.int64)
    if groups is None:
        for c in np.unique(y):
            for a in np.unique(v[y == c]):
                idx = np.where((y == c) & (v == a))[0]
                rng.shuffle(idx)
                nv, nt = _alloc(len(idx), fracs)
                split[idx[:nv]] = 1
                split[idx[nv:nv + nt]] = 2
        return split
    gs = np.asarray(groups)
    uniq = np.unique(gs)
    g_class = {g: np.bincount(y[gs == g]).argmax() for g in uniq}   # клас групи = переважний
    for c in np.unique(y):
        gl = np.array([g for g in uniq if g_class[g] == c])
        rng.shuffle(gl)
        nv, nt = _alloc(len(gl), fracs)
        for g in gl[:nv]:
            split[gs == g] = 1
        for g in gl[nv:nv + nt]:
            split[gs == g] = 2
    return split


def validate(ds: Dataset, log=print) -> None:
    """Перевіряє, що набір придатний для навчання та оцінювання; пояснює, що виправити."""
    for name in SPLITS:
        if len(ds.idx(name)) == 0:
            raise ValueError(
                f"У вибірці «{name}» немає жодного зображення. Потрібно більше даних "
                "(по кілька зображень або груп для кожного класу) або задайте колонку split у CSV.")
    cnt = ds.counts()
    for c, cn in enumerate(ds.class_names):
        if cnt[0, c].sum() == 0:
            raise ValueError(f"Клас «{cn}» не має зображень у навчальній вибірці.")
        if cnt[2, c].sum() == 0:
            log(f"Увага: клас «{cn}» відсутній у тестовій вибірці — його метрики не обчислюються.")
    for a, an_ in enumerate(ds.view_names):
        if cnt[2, :, a].sum() == 0:
            log(f"Увага: ракурс «{an_}» відсутній у тестовій вибірці — для нього не буде матриці Φ̂.")
    if len(ds.view_names) < 2:
        raise ValueError("Потрібно щонайменше 2 ракурси: метод порівнює значущість між ракурсами.")
    if len(ds.class_names) < 2:
        raise ValueError("Потрібно щонайменше 2 класи БПЛА.")


# ------------------------------------------------------------------ синтетика
def make_synthetic(n_per_cell: int = 220, size: int = 64, seed: int = 0) -> Dataset:
    """Синтетичний набір: для кожної пари (клас, ракурс) n_per_cell зображень."""
    rng = np.random.default_rng(seed)
    K, M = len(syn.CLASS_NAMES), len(syn.VIEW_NAMES)
    N = K * M * n_per_cell
    X = np.zeros((N, size, size), np.float32)
    parts = np.zeros((N, size, size), np.uint8)
    y = np.zeros(N, np.int64)
    v = np.zeros(N, np.int64)
    split = np.zeros(N, np.int64)
    fr = DEFAULT_FRACS
    n_val, n_te = int(round(fr[1] * n_per_cell)), int(round(fr[2] * n_per_cell))
    n_tr = n_per_cell - n_val - n_te
    i = 0
    for c in range(K):
        for a in range(M):
            for j in range(n_per_cell):
                X[i], parts[i], _ = syn.render(c, a, size=size, rng=rng)
                y[i], v[i] = c, a
                split[i] = 0 if j < n_tr else (1 if j < n_tr + n_val else 2)
                i += 1
    return Dataset(X, y, v, parts, split, list(syn.CLASS_NAMES), list(syn.VIEW_NAMES),
                   list(syn.PART_NAMES), name="синтетичні дані (генератор)",
                   split_mode="за парами (клас, ракурс)")


# ------------------------------------------------------------ реальні зображення
def _square_crop(im, cx: float, cy: float, s: float):
    """Квадрат зі стороною s навколо (cx, cy); частина поза кадром заповнюється медіаною."""
    from PIL import Image

    w, h = im.size
    s = max(int(round(s)), 2)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + s, w), min(y0 + s, h)
    if ix1 <= ix0 or iy1 <= iy0:
        raise ValueError("рамка лежить поза зображенням")
    canvas = Image.new("L", (s, s), int(np.median(np.asarray(im))))
    canvas.paste(im.crop((ix0, iy0, ix1, iy1)), (ix0 - x0, iy0 - y0))
    return canvas


def read_image(path: Path, size: int, bbox: tuple | None = None, pad: float = 0.15) -> np.ndarray:
    """Читає зображення, переводить у відтінки сірого, обрізає до квадрата (за рамкою або по центру)
    і масштабує до size×size. Повертає float32 у діапазоні 0..1."""
    from PIL import Image

    try:
        im = Image.open(path)
        if im.mode in ("I", "I;16"):                       # 16-бітні знімки
            arr = np.asarray(im, np.float64)
            im = Image.fromarray((255 * arr / max(arr.max(), 1.0)).astype(np.uint8))
        im = im.convert("L")
        w, h = im.size
        if bbox is not None:
            x, y, bw, bh = bbox
            if bw <= 0 or bh <= 0:
                raise ValueError("рамка має нульовий розмір")
            sq = _square_crop(im, x + bw / 2, y + bh / 2, max(bw, bh) * (1 + 2 * pad))
        else:
            sq = _square_crop(im, w / 2, h / 2, min(w, h))
        return np.asarray(sq.resize((size, size), Image.BILINEAR), np.float32) / 255.0
    except Exception as e:  # додаємо ім'я файлу до будь-якої помилки читання
        raise ValueError(f"Не вдалося прочитати {path}: {e}") from e


def _build(records: list[dict], root_name: str, size: int, fracs, seed: int,
           max_per_cell: int | None, log=print) -> Dataset:
    """Спільна частина для обох форматів: records = [{path, cls, view, group, split, bbox}]."""
    if not records:
        raise ValueError("Не знайдено жодного зображення.")
    rng = np.random.default_rng(seed)
    classes = sorted({r["cls"] for r in records})
    views = sorted({r["view"] for r in records})
    ci = {c: i for i, c in enumerate(classes)}
    vi = {a: i for i, a in enumerate(views)}

    if max_per_cell:                                       # обмеження для дуже великих наборів
        keep, cells = [], {}
        for r in records:
            cells.setdefault((r["cls"], r["view"]), []).append(r)
        for lst in cells.values():
            if len(lst) > max_per_cell:
                lst = [lst[i] for i in sorted(rng.choice(len(lst), max_per_cell, replace=False))]
            keep.extend(lst)
        log(f"Обмеження {max_per_cell} зображень на пару (клас, ракурс): залишено {len(keep)} із {len(records)}")
        records = keep

    X = np.stack([read_image(r["path"], size, r.get("bbox")) for r in records])
    y = np.array([ci[r["cls"]] for r in records])
    v = np.array([vi[r["view"]] for r in records])

    given = [r.get("split") for r in records]
    if all(s is not None for s in given):
        split = np.array([SPLITS[s] for s in given], np.int64)
        mode = "задано у файлі (колонка split)"
    elif any(s is not None for s in given):
        raise ValueError("Колонка split заповнена не для всіх рядків: заповніть її повністю або приберіть.")
    else:
        groups = [r.get("group") for r in records]
        if any(g is not None for g in groups):             # кадри без групи — окремі групи
            groups = np.array([g if g is not None else f"_одиночний_{i}" for i, g in enumerate(groups)])
            split = assign_splits(y, v, groups, fracs, seed)
            mode = f"за групами (відео/сцени), окремо для кожного класу; груп: {len(np.unique(groups))}"
        else:
            split = assign_splits(y, v, None, fracs, seed)
            mode = "за парами (клас, ракурс), випадково"
    ds = Dataset(X, y, v, None, split, classes, views, None, name=root_name, split_mode=mode)
    validate(ds, log)
    return ds


def load_folder(root: str | Path, size: int = 64, seed: int = 0, fracs=DEFAULT_FRACS,
                max_per_cell: int | None = None, log=print) -> Dataset:
    """Завантажує папки <клас>/<ракурс>/[<група>/]*.png|jpg."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Папку {root} не знайдено.")
    records = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for vdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            for f in sorted(vdir.rglob("*")):
                if f.suffix.lower() not in IMG_EXT or not f.is_file():
                    continue
                rel = f.relative_to(vdir)
                group = f"{cdir.name}/{vdir.name}/{rel.parts[0]}" if len(rel.parts) > 1 else None
                records.append(dict(path=f, cls=cdir.name, view=vdir.name, group=group))
    if not records:
        raise ValueError(f"У {root} не знайдено структури <клас>/<ракурс>/зображення.")
    return _build(records, f"папка «{root.name}»", size, fracs, seed, max_per_cell, log)


_COLS = {"path": ("path", "file", "filename"), "cls": ("class", "label", "клас"),
         "view": ("view", "ракурс"), "split": ("split",), "group": ("group", "sequence", "video")}


def load_manifest(csv_path: str | Path, size: int = 64, seed: int = 0, fracs=DEFAULT_FRACS,
                  root: str | Path | None = None, max_per_cell: int | None = None, log=print) -> Dataset:
    """Завантажує набір за CSV-маніфестом (див. опис формату на початку файлу)."""
    csv_path = Path(csv_path)
    base = Path(root) if root else csv_path.parent
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        head = f.readline()
        f.seek(0)
        delim = max(",;\t", key=head.count)
        rd = csv.DictReader(f, delimiter=delim)
        rows = list(rd)
        cols = {(c or "").strip().lower(): c for c in (rd.fieldnames or [])}

    def col(key):
        for a in _COLS[key]:
            if a in cols:
                return cols[a]
        return None

    cp, cc, cv = col("path"), col("cls"), col("view")
    if not (cp and cc and cv):
        raise ValueError("У CSV потрібні колонки path, class, view (та за бажанням split, group, x, y, w, h). "
                         f"Знайдено: {list(cols)}")
    cs, cg = col("split"), col("group")
    cb = [cols.get(k) for k in ("x", "y", "w", "h")]
    records = []
    for i, r in enumerate(rows, start=2):
        p = Path(r[cp].strip())
        p = p if p.is_absolute() else base / p
        if not p.is_file():
            raise ValueError(f"Рядок {i}: файл {p} не знайдено.")
        rec = dict(path=p, cls=r[cc].strip(), view=r[cv].strip())
        if not rec["cls"] or not rec["view"]:
            raise ValueError(f"Рядок {i}: порожній клас або ракурс.")
        if cs and (r[cs] or "").strip():
            s = _SPLIT_ALIASES.get(r[cs].strip().lower())
            if s is None:
                raise ValueError(f"Рядок {i}: split має бути train, val або test, а не «{r[cs]}».")
            rec["split"] = s
        if cg and (r[cg] or "").strip():
            rec["group"] = r[cg].strip()
        if all(cb) and all((r[c] or "").strip() for c in cb):
            rec["bbox"] = tuple(float(r[c]) for c in cb)
        records.append(rec)
    return _build(records, f"маніфест «{csv_path.name}»", size, fracs, seed, max_per_cell, log)


def load_dataset(path: str | Path, size: int = 64, seed: int = 0, fracs=DEFAULT_FRACS,
                 root: str | Path | None = None, max_per_cell: int | None = None, log=print) -> Dataset:
    """Єдина точка входу: CSV-маніфест або папка <клас>/<ракурс>/..."""
    p = Path(path)
    if p.suffix.lower() in {".csv", ".tsv", ".txt"}:
        return load_manifest(p, size, seed, fracs, root, max_per_cell, log)
    return load_folder(p, size, seed, fracs, max_per_cell, log)


# ------------------------------------------------------------------- експорт
def export_folder(ds: Dataset, out_dir: str | Path, per_cell: int = 20) -> None:
    """Зберігає зображення у форматі <клас>/<ракурс>/NNN.png (приклад структури)."""
    from PIL import Image

    out = Path(out_dir)
    counts: dict[tuple[int, int], int] = {}
    for i in range(len(ds.X)):
        key = (int(ds.y[i]), int(ds.v[i]))
        if counts.get(key, 0) >= per_cell:
            continue
        counts[key] = counts.get(key, 0) + 1
        d = out / ds.class_names[key[0]] / ds.view_names[key[1]]
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray((ds.X[i] * 255).astype(np.uint8)).save(d / f"{counts[key]:03d}.png")


def export_manifest(ds: Dataset, out_dir: str | Path, per_cell: int = 20, group_size: int = 5) -> Path:
    """Зберігає зображення та manifest.csv (з колонкою group: по group_size кадрів на «відео»)
    — приклад формату для власних даних."""
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[tuple[int, int], int] = {}
    rows = []
    for i in range(len(ds.X)):
        key = (int(ds.y[i]), int(ds.v[i]))
        n = counts.get(key, 0)
        if n >= per_cell:
            continue
        counts[key] = n + 1
        rel = Path("images") / f"{key[0]}_{key[1]}_{n:04d}.png"
        (out / "images").mkdir(exist_ok=True)
        Image.fromarray((ds.X[i] * 255).astype(np.uint8)).save(out / rel)
        rows.append([rel.as_posix(), ds.class_names[key[0]], ds.view_names[key[1]],
                     f"seq_{key[0]}_{key[1]}_{n // group_size}"])
    path = out / "manifest.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "view", "group"])
        w.writerows(rows)
    return path
