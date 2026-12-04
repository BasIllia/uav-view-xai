"""Сторінка для швидкої ручної розмітки ракурсу БПЛА.

Запуск:  streamlit run label_views.py
Потрібен frames.csv з кроку 1 (python prepare_visiodect.py --root ... --out data/visiodect).
Результат: views.csv (path,view), який підставляється командою prepare_visiodect.py --views ...
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import streamlit as st

from uavxai.labeling import DEFAULT_VIEWS, SKIP, pick_sample, preview, save_views
from uavxai.visiodect import read_frames, read_views

st.set_page_config(page_title="Розмітка ракурсу БПЛА", page_icon="🏷️", layout="centered")
st.title("🏷️ Розмітка ракурсу")

# ------------------------------------------------------------------ налаштування
sb = st.sidebar
sb.header("Налаштування")
frames_path = sb.text_input("Файл frames.csv", "data/visiodect/frames.csv")
views_path = sb.text_input("Куди зберігати розмітку", "data/visiodect/views.csv")
per_class = sb.number_input("Кадрів на клас", 10, 5000, 150, step=10)
min_box = sb.number_input("Мінімальна сторона рамки, px", 0, 600, 40,
                          help="Дрібні силуети надто неоднозначні для розмітки ракурсу")
views_txt = sb.text_input("Категорії ракурсу (через кому)", ", ".join(DEFAULT_VIEWS))
show_class = sb.checkbox("Показувати клас", value=False,
                         help="Вимкнено — «сліпа» розмітка: знання класу не впливає на вибір ракурсу")
seed = sb.number_input("Зерно вибірки", 0, 9999, 0)

view_names = [v.strip() for v in views_txt.split(",") if v.strip()]
if len(view_names) < 2:
    st.error("Потрібно щонайменше 2 категорії ракурсу.")
    st.stop()
if not Path(frames_path).exists():
    st.error(f"Файл {frames_path} не знайдено. Спершу виконайте: "
             "`python prepare_visiodect.py --root <папка VisioDECT> --out data/visiodect`")
    st.stop()


@st.cache_data
def load_sample(path: str, mtime: float, per_class: int, min_box: int, seed: int):
    return pick_sample(read_frames(path), per_class, min_box, seed)


sample = load_sample(frames_path, Path(frames_path).stat().st_mtime, int(per_class), int(min_box), int(seed))
if not sample:
    st.error("Жодного кадру не пройшло фільтр. Зменште «Мінімальну сторону рамки».")
    st.stop()
views = read_views(views_path)
done = [r for r in sample if r["path"] in views]
pending = [r for r in sample if r["path"] not in views]

with st.expander("Як розмічати"):
    st.markdown(
        "Розмічайте ракурс **відносно самого дрона**, за тим, що видно на силуеті. Тримайте одні й ті самі "
        "правила для всіх кадрів і запишіть їх у роботі.\n\n"
        "- **Спереду/ззаду** — дрон спрямований до камери або від неї, силует короткий і симетричний.\n"
        "- **Збоку** — профіль, силует найдовший.\n"
        "- **Знизу** — камера бачить днище (дрон над камерою, майже вертикально).\n"
        "- **Під кутом 3/4** — проміжні випадки.\n\n"
        "Якщо ракурс не можна визначити, натисніть «Пропустити» — такі кадри в навчання не потраплять.")

st.progress(len(done) / len(sample), text=f"Розмічено {len(done)} із {len(sample)}")
cnt = Counter(views[r["path"]] for r in done)
sb.markdown("**Розмічено:**  \n" + ("  \n".join(f"{k}: {v}" for k, v in cnt.items()) or "—"))

# ---------------------------------------------------------------------- дії
def _save(new: dict) -> None:
    save_views(views_path, new)
    st.rerun()


if st.button("↩ Скасувати останню розмітку", disabled=not views):
    _save({k: v for k, v in list(views.items())[:-1]})

if not pending:
    st.success("Усі кадри вибірки розмічено.")
    st.markdown("Далі в терміналі:\n```\npython prepare_visiodect.py --root <папка VisioDECT> "
                f"--out {Path(frames_path).parent} --views {views_path}\n```")
    st.stop()

cur = pending[0]
c1, c2 = st.columns([3, 2])
with c1:
    st.image(preview(cur), use_container_width=True)
with c2:
    st.caption(f"Кадр {len(done) + 1} із {len(sample)}")
    st.caption(f"Рамка: {cur['w']}×{cur['h']} px, сценарій: {cur['scenario']}")
    if show_class:
        st.caption(f"Клас: {cur['class']}")
    for i, name in enumerate(view_names):
        if st.button(name, key=f"view{i}", use_container_width=True, type="primary"):
            _save({**views, cur["path"]: name})
    if st.button(SKIP, key="skip", use_container_width=True):
        _save({**views, cur["path"]: SKIP})
