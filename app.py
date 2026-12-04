"""Веб-застосунок (прототип): ракурсно-залежна значущість ознак для класифікації БПЛА.

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from uavxai import synthetic as syn
from uavxai import xai
from uavxai.model import load_model, predict
from uavxai.pipeline import run_all
from uavxai.plots import fig_bars, fig_cam, fig_heatmap, fig_sweep

ART = Path("artifacts")
st.set_page_config(page_title="Ракурсно-залежна значущість ознак БПЛА", page_icon="🛩️", layout="wide")


# ------------------------------------------------------------------ допоміжне
@st.cache_resource
def get_model(stamp: float):
    return load_model(ART / "model.pt")


@st.cache_data
def get_analysis(stamp: float):
    with open(ART / "analysis.pkl", "rb") as f:
        return pickle.load(f)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def stamp() -> float:
    p = ART / "analysis.pkl"
    return p.stat().st_mtime if p.exists() else 0.0


def prep_upload(file, size: int) -> np.ndarray:
    im = Image.open(file).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size))
    return np.asarray(im, np.float32) / 255.0


def mode_label(m: str) -> str:
    return {"parts": "за частинами БПЛА (корпус, ротори, ...)", "grid": "за сіткою 4×4"}[m]


# ----------------------------------------------------------- лівий бічний блок
st.sidebar.title("🛩️ UAV-View-XAI")
st.sidebar.caption("Прототип до магістерської роботи: метод ракурсно-залежного визначення "
                   "значущості ознак для нейромережевої класифікації БПЛА.")
ready = (ART / "model.pt").exists() and (ART / "analysis.pkl").exists()

st.title("Ракурсно-залежна значущість ознак для класифікації БПЛА")

# ---------------------------------------------------------- навчання (вкладка 5)
def train_ui():
    st.subheader("Навчання моделі та розрахунок результатів")
    st.write("Навчає модель на вибраному наборі даних і розраховує всі таблиці (матриця ракурсів, "
             "перевірки К1–К5). Без вказаного набору використовується синтетичний генератор. "
             "Повний запуск на CPU триває кілька хвилин; швидкий режим — близько хвилини, "
             "але результати менш надійні.")
    data_dir = st.text_input("Набір даних: папка <клас>/<ракурс>/... або CSV-маніфест (порожньо = синтетика)", "",
                             help="CSV: path,class,view[,split,group,x,y,w,h]. Докладніше — у README.")
    c1, c2, c3 = st.columns(3)
    fast = c1.checkbox("Швидкий режим", value=not ready)
    epochs = c2.number_input("Епох", 1, 100, 12)
    size = c3.selectbox("Розмір зображення, px", [64, 96, 128], index=0)
    if data_dir.strip():
        c4, c5, c6 = st.columns(3)
        augment = c4.checkbox("Аугментація", value=True, help="зсув, яскравість/контраст, шум")
        balanced = c5.checkbox("Ваги класів", value=True, help="для незбалансованих наборів")
        flip = c6.checkbox("Дзеркало", value=True, help="вимкніть, якщо є ракурси «ліво/право»")
        maxc = st.number_input("Максимум зображень на пару (клас, ракурс); 0 = без обмеження", 0, 100000, 0)
        npc = 220
    else:
        npc = st.number_input("Зображень на пару (клас, ракурс)", 20, 600, 220, step=20)
        augment = balanced = False
        flip = True
        maxc = 0
    if st.button("▶ Запустити", type="primary"):
        bar = st.progress(0.0, text="Старт...")
        try:
            run_all(str(ART), data_dir.strip() or None, int(npc), int(epochs), fast=fast, log=lambda s: None,
                    progress=lambda f, m: bar.progress(min(f, 1.0), text=m), size=int(size),
                    max_per_cell=int(maxc) or None, flip=flip, augment=augment, balanced=balanced)
        except Exception as e:  # показуємо зрозуміле повідомлення замість трасування
            st.error(f"Помилка: {e}")
        else:
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success("Готово. Оновіть сторінку (F5), щоб побачити результати.")


if not ready:
    st.warning("Модель ще не навчена. Запустіть `python train.py` у терміналі або натисніть кнопку нижче.")
    train_ui()
    st.stop()

A = get_analysis(stamp())
model, class_names, view_names = get_model(stamp())
SIZE = A["size"]
modes = list(A["modes"].keys())

SYNTH = A["source"].startswith("синтетичн")
st.sidebar.markdown(f"**Дані:** {A['source']}  \n**Класів:** {len(class_names)}  \n"
                    f"**Ракурсів:** {len(view_names)}  \n"
                    f"**Зображень (train/val/test):** {A['n']['train']}/{A['n']['val']}/{A['n']['test']}")
st.sidebar.markdown(f"**Точність (тест):** {A['global_']['acc']:.1%}  \n"
                    f"**macro-F1:** {A['global_']['f1']:.3f}")

tabs = st.tabs(["📖 Про метод", "🔍 Один кадр", "🧭 Матриця ракурсів", "✅ Перевірка К1–К5", "⚙️ Навчання"])

# ------------------------------------------------------------------- вкладка 1
with tabs[0]:
    st.markdown("""
### В чому ідея
Звичайні методи пояснення (Grad-CAM, оклюзія) показують, *куди дивилась мережа* на **одному** кадрі.
Але БПЛА виглядає по-різному залежно від ракурсу: спереду видно ротори та корпус, зверху — розмах
променів, збоку — крило й оперення. Тому важливість ознак **залежить від ракурсу**, і одна «усереднена»
карта значущості вводить в оману.

**Метод** робить три кроки:
1. **Групи ознак.** Зображення ділимо на групи: частини БПЛА (корпус, ротори, промені, крила) або сітка 4×4.
2. **Значущість групи** для кожного зображення: частка пояснення (Grad-CAM або падіння ймовірності при
   «вимкненні» групи) — формула (1.1).
3. **Матриця «ракурс × група»**: усереднення по зображеннях одного ракурсу і нормування рядків до суми 1 —
   формули (1.2)–(1.3). Відмінність ракурсів вимірюється дивергенцією Єнсена–Шеннона (1.5), а корисність —
   кривими видалення (1.4).

**Головна перевірка:** якщо порядок видалення груп, підібраний *під ракурс*, швидше знижує впевненість
моделі, ніж один глобальний порядок, то врахування ракурсу виправдане.

### Критерії оцінювання
| № | Що перевіряємо | Де дивитись |
|---|---|---|
| К1 | Якість класифікації (accuracy, macro-F1) | вкладка «Перевірка» |
| К2 | Достовірність: AUC кривої видалення (менше = краще) | вкладка «Перевірка» |
| К3 | Відмінність між ракурсами: JS + перестановочний тест | вкладка «Матриця ракурсів» |
| К4 | Стабільність: кореляція Спірмена між половинами вибірки | вкладка «Матриця ракурсів» |
| К5 | Час на кадр | вкладка «Перевірка» |

""")
    if SYNTH:
        st.warning("Це **прототип на синтетичних даних** (прості 3D-моделі дронів, відомий ракурс). Він доводить, "
                   "що метод працює, але не заміняє експерименти на реальних зображеннях: завантажте свій набір "
                   "на вкладці «Навчання» (див. README).")
    else:
        st.info(f"Результати отримано на наборі: **{A['source']}** (розбиття {A.get('split_mode', '—')}).")

# ------------------------------------------------------------------- вкладка 2
with tabs[1]:
    st.subheader("Значущість на одному кадрі")
    left, right = st.columns([1, 2])
    with left:
        src = st.radio("Джерело зображення", ["Синтетичний БПЛА", "Завантажити своє"], horizontal=True)
        method = st.selectbox("Метод пояснення", list(xai.METHODS), format_func=xai.METHODS.get, key="m1")
        img = parts = None
        if src == "Синтетичний БПЛА":
            cls = st.selectbox("Клас БПЛА", range(len(syn.CLASS_NAMES)), format_func=lambda i: syn.CLASS_NAMES[i])
            az = st.slider("Азимут, °", 0, 180, 0, 5, help="0° — спереду, 90° — збоку")
            el = st.slider("Елевація, °", 0, 90, 8, 5, help="90° — вид зверху")
            noisy = st.checkbox("Додати завади (шум, поворот, фон)", value=False)
            seed = st.number_input("Випадкове зерно", 0, 9999, 1)
            img, parts, _ = syn.render(cls, az=az, el=el, size=SIZE, rng=np.random.default_rng(int(seed)),
                                       jitter=noisy)
        else:
            up = st.file_uploader("Зображення БПЛА (png/jpg)", type=["png", "jpg", "jpeg", "bmp"])
            if up is not None:
                img = prep_upload(up, SIZE)
            if SYNTH:
                st.caption("Модель навчена на синтетичних даних, тому на реальних фото результат буде довільним — "
                           "це лише демонстрація інтерфейсу. Для реальних даних перенавчіть модель (вкладка «Навчання»).")
    with right:
        if img is None:
            st.info("Завантажте зображення зліва.")
        else:
            X = img[None]
            pc, pv = predict(model, X)
            c_pred, v_pred = int(pc[0].argmax()), int(pv[0].argmax())
            m1, m2 = st.columns(2)
            m1.metric("Клас (передбачення)", class_names[c_pred], f"{pc[0].max():.0%}")
            m2.metric("Ракурс (передбачення)", view_names[v_pred], f"{pv[0].max():.0%}")
            heat = xai.gradcam(model, X, np.array([c_pred]))[0]
            use_parts = parts is not None and "parts" in A["modes"]
            groups = parts[None] if use_parts else xai.grid_groups(1, SIZE)
            P = len(A["part_names"]) if use_parts else 16
            gnames = A["part_names"] if use_parts else xai.grid_names(4)
            phi = xai.compute_phi(model, X, groups, P, np.array([c_pred]), method,
                                  xai.estimate_bg(X, parts[None] if use_parts else None))[0]
            show(fig_cam(img, heat, f"Grad-CAM, клас «{class_names[c_pred]}»"))

            mode = "parts" if use_parts else "grid"
            prof = A["modes"][mode]["methods"][method]["phi_hat"][v_pred]
            st.markdown(f"**Частки значущості груп** ({mode_label(mode)}). Порівняння: цей кадр і "
                        f"середній профіль ракурсу «{view_names[v_pred]}» з матриці.")
            figc, ax = plt.subplots(figsize=(7, 2.8))
            w = 0.4
            ax.bar(np.arange(P) - w / 2, phi, w, label="цей кадр", color="#d95f02")
            ax.bar(np.arange(P) + w / 2, np.nan_to_num(prof), w, label=f"профіль «{view_names[v_pred]}»", color="#4c72b0")
            ax.set_xticks(range(P), gnames, rotation=30 if P > 5 else 0, ha="right" if P > 5 else "center")
            ax.set_ylabel("Частка")
            ax.legend(fontsize=8)
            figc.tight_layout()
            show(figc)

    if src == "Синтетичний БПЛА" and "parts" in A["modes"]:
        with st.expander("🔄 Як змінюється значущість при повороті камери (азимут 0–180°)"):
            if st.button("Побудувати"):
                azs = list(range(0, 181, 15))
                rows = []
                for a_ in azs:
                    ims, pts = [], []
                    for s in range(6):  # усереднюємо по кількох зразках, щоб згладити випадковість
                        i_, p_, _ = syn.render(cls, az=a_, el=el, size=SIZE, rng=np.random.default_rng(1000 + s),
                                               jitter=False)
                        ims.append(i_)
                        pts.append(p_)
                    Xs, Ps = np.stack(ims), np.stack(pts)
                    tg = predict(model, Xs)[0].argmax(1)
                    rows.append(xai.compute_phi(model, Xs, Ps, 5, tg, method, xai.estimate_bg(Xs, Ps)).mean(0))
                R = np.array(rows)
                figs, ax = plt.subplots(figsize=(7, 3))
                for p in range(1, 5):
                    ax.plot(azs, R[:, p], marker="o", label=A["part_names"][p])
                ax.set_xlabel("Азимут, °")
                ax.set_ylabel("Частка значущості")
                ax.set_title(f"{syn.CLASS_NAMES[cls]}, елевація {el}°")
                ax.legend(fontsize=8)
                figs.tight_layout()
                show(figs)

# ------------------------------------------------------------------- вкладка 3
with tabs[2]:
    st.subheader("Матриця Φ̂: ракурс × група ознак")
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Групи ознак", modes, format_func=mode_label)
    method = c2.selectbox("Метод", list(xai.METHODS), format_func=xai.METHODS.get, key="m3")
    cl = c3.selectbox("Клас", ["Усі"] + class_names)
    R = A["modes"][mode]["methods"][method]
    gn = A["modes"][mode]["group_names"]
    if cl == "Усі":
        Phi, cnt = R["phi_hat"], R["counts"]
    else:
        ci = class_names.index(cl)
        Phi, cnt = R["per_class"][ci], R["per_class_counts"][ci]
    rows = [f"{v} (n={n})" for v, n in zip(view_names, cnt)]
    figsize = (9, 3.2) if len(gn) > 5 else (6, 3.0)
    show(fig_heatmap(Phi, rows, gn, "Частка значущості групи (рядок = 1)", cmap="viridis", vmin=0,
                     figsize=figsize))
    st.caption("Чим світліший колір, тим більша частка пояснення припадає на групу в цьому ракурсі. "
               "Якщо рядки помітно різняться — важливість ознак справді залежить від ракурсу.")

    st.markdown("#### К3. Відмінність між ракурсами (дивергенція Єнсена–Шеннона)")
    js, pm = R["js"], R["js_p"]
    show(fig_heatmap(js, view_names, view_names, "JS між ракурсами (0 — однакові, 1 — зовсім різні)",
                     fmt="{:.3f}", cmap="magma", figsize=(5.5, 3.6)))
    iu = np.triu_indices(len(view_names), 1)
    sig = float(np.mean(pm[iu] < 0.05))
    base = float(np.nanmean(R["js_within"]))
    st.markdown(f"- Середній JS між ракурсами: **{np.nanmean(js[iu]):.3f}**; "
                f"базова лінія (випадкові половини одного ракурсу): **{base:.3f}**.\n"
                f"- Пар ракурсів зі значущою відмінністю (p < 0,05, перестановочний тест): **{sig:.0%}**.")
    st.markdown("#### К4. Стабільність профілю (кореляція Спірмена між половинами вибірки)")
    st.dataframe({"Ракурс": view_names, "ρ Спірмена": [round(float(x), 3) for x in R["stability"]]},
                 hide_index=True)

# ------------------------------------------------------------------- вкладка 4
with tabs[3]:
    g = A["global_"]
    if "counts" in A:
        with st.expander("Опис набору даних і розбиття"):
            st.markdown(f"**Набір:** {A['source']}  \n**Розбиття:** {A['split_mode']}  \n"
                        f"**Розмір зображення:** {A['size']}×{A['size']} px")
            cnt = A["counts"]
            for si, sn in enumerate(["Навчальна (train)", "Валідаційна (val)", "Тестова (test)"]):
                tbl = {"Клас": class_names}
                for vi, vn in enumerate(view_names):
                    tbl[vn] = [int(x) for x in cnt[si][:, vi]]
                st.markdown(f"**{sn}:** {int(cnt[si].sum())}")
                st.dataframe(tbl, hide_index=True)
    st.subheader("К1. Якість класифікації (тестова вибірка)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{g['acc']:.1%}")
    c2.metric("macro-F1", f"{g['f1']:.3f}")
    c3.metric("Точність оцінки ракурсу", f"{g['view_acc']:.1%}")
    cc1, cc2 = st.columns(2)
    with cc1:
        show(fig_heatmap(g["confusion"].astype(float), class_names, class_names, "Матриця помилок (клас)",
                         fmt="{:.0f}", cmap="Blues", figsize=(4.6, 3.4)))
    with cc2:
        show(fig_bars(dict(zip(view_names, g["per_view_acc"])), title="Точність за ракурсами",
                      ylabel="accuracy"))

    st.subheader("К2. Достовірність: крива видалення")
    st.markdown("Групи «вимикаються» одна за одною від найзначущої; AUC — площа під кривою ймовірності "
                "класу. **Менше = краще** (впевненість падає швидше, тобто порядок точніше вказує на "
                "важливі групи). Профілі підібрано на валідації, оцінка — на тесті.")
    c1, c2 = st.columns(2)
    mode = c1.selectbox("Групи ознак", modes, format_func=mode_label, key="m4")
    method = c2.selectbox("Метод", list(xai.METHODS), format_func=xai.METHODS.get, key="mm4")
    D = A["modes"][mode]["methods"][method]["deletion"]
    names = {"random": "випадково", "global": "глобальний", "view": "за ракурсом", "class": "за класом",
             "class_view": "клас+ракурс", "oracle": "по самому кадру"}
    vals = {names[k]: D["summary"][k]["mean"] for k in names}
    errs = {names[k]: D["summary"][k]["sem"] for k in names}
    show(fig_bars(vals, errs, "AUC видалення (менше = краще)", "AUC", highlight=(names["view"], names["class_view"])))
    pr = D["paired"]
    st.markdown(f"Парні порівняння (n = {D['n']}; різниця AUC, від'ємна = перший варіант кращий; тест Вілкоксона):")
    st.dataframe({"Порівняння": ["за ракурсом vs глобальний", "клас+ракурс vs за класом", "клас+ракурс vs глобальний"],
                  "Різниця AUC": [round(pr[k]["diff"], 4) for k in pr],
                  "p": [f"{pr[k]['p']:.2g}" for k in pr]}, hide_index=True)

    st.subheader("К5. Час на кадр")
    T = A["timing"]
    st.dataframe({"Операція": ["Класифікація", "Grad-CAM + частки груп", "Оклюзія груп"],
                  "мс/кадр (CPU)": [round(T["predict"], 2), round(T["gradcam"], 2), round(T["occlusion"], 2)]},
                 hide_index=True)

# ------------------------------------------------------------------- вкладка 5
with tabs[4]:
    train_ui()
