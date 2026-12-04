"""Тести підготовки VisioDECT і розмітки ракурсу на ІМІТОВАНІЙ структурі папок
(повторює реальну: Модель/images/Сценарій, Модель/labels/сценарій, CSV без заголовка)."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uavxai.data import load_dataset                       # noqa: E402
from uavxai.labeling import SKIP, pick_sample, preview     # noqa: E402
from uavxai.visiodect import build_frames, merge_views, read_frames, read_views, write_frames  # noqa: E402

MODELS = ["Anafi-Extended", "DJIFPV", "Mavic_Air"]
SCEN = ["Cloudy", "Evening", "Sunny"]
N = 60


def make_fake_visiodect(root: Path, n: int = N, seed: int = 0) -> None:
    """Імітація набору: однакове небо, «дрон» різної форми для кожної моделі, CSV без заголовка.
    Папка labels має назву сценарію з малої літери (як у Windows-проводі користувача)."""
    rng = np.random.default_rng(seed)
    for mi, model in enumerate(MODELS):
        for sc in SCEN:
            idir = root / model / "images" / sc
            ldir = root / model / "labels" / sc.lower()
            idir.mkdir(parents=True)
            ldir.mkdir(parents=True)
            rows = []
            for k in range(1, n + 1):
                w, h = int(rng.integers(30, 70)), int(rng.integers(18, 40))
                x, y = int(rng.integers(20, 852 - w - 20)), int(rng.integers(20, 480 - h - 20))
                im = Image.new("RGB", (852, 480), (150 + 10 * mi, 155, 160))
                d = ImageDraw.Draw(im)
                if mi == 0:
                    d.ellipse([x, y, x + w, y + h], fill=(30, 30, 30))
                elif mi == 1:
                    d.rectangle([x, y + h // 3, x + w, y + 2 * h // 3], fill=(20, 20, 20))
                    d.rectangle([x + w // 2 - 2, y, x + w // 2 + 2, y + h], fill=(20, 20, 20))
                else:
                    d.polygon([(x, y + h), (x + w // 2, y), (x + w, y + h)], fill=(40, 40, 40))
                name = f"{model.replace('-', '_')}_{sc} ({k}).jpg"
                if k not in (7, 8):                              # 2 кадри відсутні на диску, але є в CSV
                    im.save(idir / name)
                rows.append([f"{model}_{sc}", x, y, w, h, name, 852, 480])
                if k == 5:                                       # сміттєва друга рамка 1×1
                    rows.append([f"{model}_{sc}", x + 3, y + 3, 1, 1, name, 852, 480])
            with open(ldir / f"{model}_{sc}.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)                      # БЕЗ заголовка


def test_build_frames_stats_and_groups(tmp_path):
    make_fake_visiodect(tmp_path)
    rows, st = build_frames(tmp_path, block=20)
    per = len(MODELS) * len(SCEN)
    assert st.kept == per * (N - 2)                              # без 2 відсутніх зображень
    assert st.missing_image == per * 2
    assert st.extra_boxes_dropped == per                        # по одній сміттєвій рамці на пару
    assert set(r["class"] for r in rows) == set(MODELS)
    assert all(Path(r["path"]).is_file() and r["w"] >= 8 and r["h"] >= 8 for r in rows)
    # групи — блоки послідовних кадрів: 1..19, 20..39, 40..59, 60
    g = {r["group"] for r in rows if r["class"] == "DJIFPV" and r["scenario"] == "Cloudy"}
    assert g == {f"DJIFPV/Cloudy/blk00{i}" for i in range(4)}


def test_label_csv_with_header_and_bad_root(tmp_path):
    make_fake_visiodect(tmp_path)
    p = tmp_path / "Mavic_Air" / "labels" / "sunny" / "Mavic_Air_Sunny.csv"
    p.write_text("label,x,y,w,h,file,W,H\n" + p.read_text(encoding="utf-8"), encoding="utf-8")
    rows, _ = build_frames(tmp_path)
    assert sum(r["class"] == "Mavic_Air" and r["scenario"] == "Sunny" for r in rows) == N - 2
    with pytest.raises(ValueError, match="не знайдено"):
        build_frames(tmp_path / "нема")
    (tmp_path / "порожня").mkdir()
    with pytest.raises(ValueError, match="images"):
        build_frames(tmp_path / "порожня")


def test_sample_is_stratified_and_spread(tmp_path):
    make_fake_visiodect(tmp_path)
    rows, _ = build_frames(tmp_path, block=10)
    s = pick_sample(rows, per_class=30, min_box=35, seed=1)
    cnt = {c: sum(r["class"] == c for r in s) for c in MODELS}
    assert all(v == 30 for v in cnt.values()), cnt
    assert all(max(r["w"], r["h"]) >= 35 for r in s)
    assert len({r["group"] for r in s}) > 10                    # кадри з багатьох блоків
    assert [r["path"] for r in s] == [r["path"] for r in pick_sample(rows, 30, 35, 1)]   # відтворюваність
    assert preview(s[0]).size == (420, 420)


def _fake_views(rows):
    """Автоматична «розмітка» для тесту: за формою рамки."""
    return {r["path"]: ("Збоку" if r["w"] / r["h"] > 1.8 else "Спереду/ззаду") for r in rows}


def test_cli_end_to_end_and_training(tmp_path):
    make_fake_visiodect(tmp_path / "VisioDECT")
    out = tmp_path / "data"
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "prepare_visiodect.py"), *a],   # noqa: E731
                                    capture_output=True, text=True, cwd=ROOT)
    r1 = run("--root", str(tmp_path / "VisioDECT"), "--out", str(out), "--block", "20")
    assert r1.returncode == 0, r1.stderr
    assert "Кадрів із валідною рамкою: 522" in r1.stdout
    frames = read_frames(out / "frames.csv")
    from uavxai.labeling import save_views
    views = _fake_views(frames)
    views[frames[0]["path"]] = SKIP                              # один кадр пропущено
    save_views(out / "views.csv", views)
    r2 = run("--root", str(tmp_path / "VisioDECT"), "--out", str(out), "--views", str(out / "views.csv"))
    assert r2.returncode == 0, r2.stderr
    mf = out / "manifest.csv"
    assert len(read_frames(mf)) == len(frames) - 1
    ds = load_dataset(mf, size=48, log=lambda s: None)
    assert "групами" in ds.split_mode and len(ds.class_names) == 3 and len(ds.view_names) == 2
    assert set(ds.split) == {0, 1, 2}
    from uavxai.pipeline import run_all
    res = run_all(str(tmp_path / "res"), str(mf), epochs=1, fast=True, size=48, log=lambda s: None)
    assert res["size"] == 48 and res["counts"].sum() == len(ds.X)


def test_merge_views_errors(tmp_path):
    make_fake_visiodect(tmp_path / "V")
    rows, _ = build_frames(tmp_path / "V")
    write_frames(rows, tmp_path / "frames.csv")
    (tmp_path / "views.csv").write_text("path,view\n", encoding="utf-8")
    with pytest.raises(ValueError, match="жодного кадру"):
        merge_views(tmp_path / "frames.csv", tmp_path / "views.csv", tmp_path / "m.csv")


def test_labeling_page_clicks_and_undo(tmp_path):
    from streamlit.testing.v1 import AppTest
    make_fake_visiodect(tmp_path / "V")
    rows, _ = build_frames(tmp_path / "V", block=20)
    write_frames(rows, tmp_path / "frames.csv")
    vp = tmp_path / "views.csv"

    def fresh():
        at = AppTest.from_file(str(ROOT / "label_views.py"), default_timeout=60)
        at.run()                                     # перший прогін, щоб з'явилися віджети
        at.sidebar.text_input[0].set_value(str(tmp_path / "frames.csv"))
        at.sidebar.text_input[1].set_value(str(vp))
        at.sidebar.number_input[0].set_value(20)     # кадрів на клас
        at.run()
        return at

    at = fresh()
    assert not at.exception, [e.value for e in at.exception]
    labels = [b.label for b in at.button]
    assert "Збоку" in labels and SKIP in labels
    next(b for b in at.button if b.label == "Збоку").click()
    at.run()
    assert read_views(vp) and list(read_views(vp).values()) == ["Збоку"]
    next(b for b in at.button if b.label == SKIP).click()
    at.run()
    assert list(read_views(vp).values()) == ["Збоку", SKIP]
    next(b for b in at.button if b.label.startswith("↩")).click()      # скасувати останню
    at.run()
    assert list(read_views(vp).values()) == ["Збоку"]
    at2 = fresh()                                    # новий сеанс продовжує з місця зупинки
    assert any("Розмічено 1 із" in str(p.proto.text) for p in at2.get("progress"))
