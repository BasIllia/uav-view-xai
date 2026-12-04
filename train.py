"""Навчання моделі та розрахунок усіх результатів на вибраному наборі даних.

Приклади:
    python train.py                                   # синтетичні дані, ~10 хв на CPU
    python train.py --fast                            # швидка перевірка, ~1 хв
    python train.py --dataset data/real               # папки <клас>/<ракурс>/*.png
    python train.py --dataset data/real/manifest.csv  # CSV: path,class,view[,split,group,x,y,w,h]
    python train.py --dataset data/real --size 96 --augment --balanced --epochs 25

Формати набору та їх вимоги описано в uavxai/data.py і README.md.
"""
import argparse

from uavxai.pipeline import run_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="artifacts", help="папка для результатів")
    ap.add_argument("--dataset", "--data-dir", dest="dataset", default=None,
                    help="папка <клас>/<ракурс>/... або CSV-маніфест; без параметра — синтетичний генератор")
    ap.add_argument("--root", default=None, help="корінь для відносних шляхів у CSV (за замовчуванням — папка CSV)")
    ap.add_argument("--size", type=int, default=64, help="сторона зображення після масштабування, px")
    ap.add_argument("--max-per-cell", type=int, default=None,
                    help="максимум зображень на пару (клас, ракурс) для великих наборів")
    ap.add_argument("--n-per-cell", type=int, default=220, help="(лише синтетика) зображень на пару (клас, ракурс)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--width", type=int, default=16, help="ширина мережі (кількість фільтрів першого шару)")
    ap.add_argument("--augment", action="store_true", help="зсув, яскравість/контраст і шум під час навчання")
    ap.add_argument("--balanced", action="store_true", help="ваги класів і ракурсів обернено до їх частоти")
    ap.add_argument("--no-flip", action="store_true",
                    help="вимкнути дзеркало (потрібно, якщо ракурси на кшталт «ліво/право»)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="мало епох і перестановок, лише для перевірки")
    a = ap.parse_args()
    run_all(a.out, a.dataset, a.n_per_cell, a.epochs, a.seed, fast=a.fast, size=a.size, root=a.root,
            max_per_cell=a.max_per_cell, width=a.width, flip=not a.no_flip, augment=a.augment,
            balanced=a.balanced)
    print(f"\nГотово. Результати в '{a.out}/'. Запустіть застосунок: streamlit run app.py")


if __name__ == "__main__":
    main()
