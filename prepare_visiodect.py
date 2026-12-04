"""Перетворює набір VisioDECT (папки Модель/images|labels/Сценарій + CSV з рамками) у CSV для програми.

Крок 1 — зібрати список кадрів із рамками й групами:
    python prepare_visiodect.py --root "C:\\Users\\me\\VisioDECT Dataset Upload" --out data/visiodect

Крок 2 — розмітити ракурс (сторінка в браузері, результат: data/visiodect/views.csv):
    streamlit run label_views.py

Крок 3 — підставити розмітку й отримати manifest.csv:
    python prepare_visiodect.py --root "..." --out data/visiodect --views data/visiodect/views.csv

Крок 4 — навчання й усі розрахунки на цьому наборі:
    python train.py --dataset data/visiodect/manifest.csv --size 96 --augment --balanced --epochs 25
"""
import argparse
from collections import Counter
from pathlib import Path

from uavxai.visiodect import build_frames, merge_views, read_frames, write_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="папка «VisioDECT Dataset Upload» (де лежать папки моделей)")
    ap.add_argument("--out", default="data/visiodect", help="куди записати frames.csv / manifest.csv")
    ap.add_argument("--min-side", type=int, default=8, help="мінімальна сторона рамки, px (менші вважаються сміттям)")
    ap.add_argument("--block", type=int, default=100, help="кадрів у блоці-групі для розбиття без витоку")
    ap.add_argument("--views", default=None, help="views.csv із сторінки розмітки: створює manifest.csv")
    a = ap.parse_args()
    out = Path(a.out)
    frames = out / "frames.csv"

    if a.views is None or not frames.exists():
        rows, st = build_frames(a.root, a.min_side, a.block)
        write_frames(rows, frames)
        print(f"Кадрів із валідною рамкою: {st.kept}  (рядків у CSV: {st.csv_rows})")
        print(f"  відкинуто: без файлу зображення {st.missing_image}, без валідної рамки {st.no_valid_box}, "
              f"зайвих рамок на кадрі {st.extra_boxes_dropped}")
        for c, n in sorted(st.per_class.items()):
            print(f"  {c}: {n}")
        if st.skipped_scenarios:
            print("  пропущено (немає CSV):", ", ".join(st.skipped_scenarios))
        print(f"Групи (блоки по {a.block} кадрів): {len({r['group'] for r in rows})}")
        print(f"Записано: {frames}")
        if a.views is None:
            print("\nДалі: streamlit run label_views.py  — розмітити ракурс, потім повторити цю команду з --views.")
            return
    mf, n = merge_views(frames, a.views, out / "manifest.csv")
    rows = read_frames(mf)
    print(f"Записано: {mf}  ({n} розмічених кадрів)")
    print("  за ракурсами:", dict(Counter(r["view"] for r in rows)))
    print("  за класами:  ", dict(Counter(r["class"] for r in rows)))
    print(f"\nДалі: python train.py --dataset {mf} --size 96 --augment --balanced --epochs 25")


if __name__ == "__main__":
    main()
