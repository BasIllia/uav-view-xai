"""Зберігає синтетичні зображення як ПРИКЛАД формату власного набору даних.

    python export_synthetic.py --out data/synthetic_demo --per-cell 20             # папки <клас>/<ракурс>/NNN.png
    python export_synthetic.py --out data/synthetic_demo --per-cell 20 --manifest  # images/ + manifest.csv

Потім:  python train.py --dataset data/synthetic_demo            (або .../manifest.csv)
"""
import argparse

from uavxai.data import export_folder, export_manifest, make_synthetic

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/synthetic_demo")
ap.add_argument("--per-cell", type=int, default=20)
ap.add_argument("--manifest", action="store_true", help="зберегти у форматі CSV-маніфесту (з колонкою group)")
a = ap.parse_args()
ds = make_synthetic(n_per_cell=max(a.per_cell, 10))
if a.manifest:
    print(f"Збережено: {export_manifest(ds, a.out, a.per_cell)}")
else:
    export_folder(ds, a.out, a.per_cell)
    print(f"Збережено в {a.out}")
