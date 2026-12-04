"""Швидкі перевірки: python -m pytest -q   (або python tests/test_smoke.py)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavxai import analysis as an
from uavxai import synthetic as syn
from uavxai import xai
from uavxai.data import (assign_splits, export_folder, export_manifest, load_dataset, load_folder,
                         make_synthetic, read_image)
from uavxai.model import UavNet, predict


def test_render_shapes():
    img, parts, _ = syn.render(0, 0, size=64, rng=np.random.default_rng(0))
    assert img.shape == (64, 64) and parts.shape == (64, 64)
    assert 0 <= img.min() and img.max() <= 1
    assert (parts > 0).sum() > 30


def test_shares_sum_to_one():
    ds = make_synthetic(10)
    m = UavNet(4, 4).eval()
    X = ds.X[:8]
    tgt = np.zeros(8, int)
    for method in xai.METHODS:
        phi = xai.compute_phi(m, X, ds.parts[:8], 5, tgt, method, xai.estimate_bg(X, ds.parts[:8]))
        s = phi.sum(1)
        assert np.all((np.abs(s - 1) < 1e-6) | (s == 0))


def test_row_norm_and_js():
    a = np.array([[2.0, 2.0], [0.0, 0.0]])
    assert np.allclose(an.norm_rows(a), [[0.5, 0.5], [0, 0]])
    assert an.js_div([1, 0], [0, 1]) > 0.99
    assert an.js_div([0.5, 0.5], [0.5, 0.5]) < 1e-9


def test_export_and_load(tmp_path):
    ds = make_synthetic(10)
    export_folder(ds, tmp_path, per_cell=6)
    back = load_folder(tmp_path)
    assert len(back.class_names) == 4 and len(back.view_names) == 4 and back.X.shape[1] == 64


def test_predict_shapes():
    pc, pv = predict(UavNet(4, 4), np.zeros((3, 64, 64), np.float32))
    assert pc.shape == (3, 4) and pv.shape == (3, 4)


def test_manifest_groups_do_not_leak(tmp_path):
    ds = make_synthetic(10)
    mf = export_manifest(ds, tmp_path, per_cell=10, group_size=5)
    back = load_dataset(mf)
    assert back.X.shape[0] == 160 and len(back.class_names) == 4 and len(back.view_names) == 4
    assert "групами" in back.split_mode
    # кожна група цілком в одній вибірці
    import csv
    with open(mf, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([back.class_names.index(r["class"]) for r in rows])
    v = np.array([back.view_names.index(r["view"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    sp = assign_splits(y, v, g, seed=0)
    for grp in np.unique(g):
        assert len(set(sp[g == grp])) == 1
    assert set(sp) == {0, 1, 2}


def test_explicit_split_column(tmp_path):
    ds = make_synthetic(10)
    mf = export_manifest(ds, tmp_path, per_cell=6)
    lines = mf.read_text(encoding="utf-8").splitlines()
    out = [lines[0] + ",split"] + [f"{l},{('train', 'val', 'test')[i % 3]}" for i, l in enumerate(lines[1:])]
    mf.write_text("\n".join(out), encoding="utf-8")
    back = load_dataset(mf)
    assert "split" in back.split_mode and set(back.split) == {0, 1, 2}


def test_bbox_crop_and_16bit(tmp_path):
    from PIL import Image
    a = np.zeros((100, 200), np.uint8)
    a[40:60, 150:170] = 255                       # яскравий «дрон» у правій частині кадру
    Image.fromarray(a).save(tmp_path / "a.png")
    full = read_image(tmp_path / "a.png", 32)                            # по центру: дрона не видно
    crop = read_image(tmp_path / "a.png", 32, bbox=(150, 40, 20, 20))    # за рамкою: дрон у центрі
    assert full.max() < 0.2 and crop[12:20, 12:20].mean() > 0.9
    Image.fromarray((a.astype(np.uint16) * 200)).save(tmp_path / "b.tif")  # 16-бітний знімок
    assert read_image(tmp_path / "b.tif", 32, bbox=(150, 40, 20, 20)).max() > 0.9


def test_bad_datasets_give_clear_errors(tmp_path):
    import pytest
    ds = make_synthetic(10)
    export_folder(ds, tmp_path / "one_view", per_cell=6)
    for c in (tmp_path / "one_view").iterdir():     # лишаємо один ракурс
        for vdir in list(c.iterdir())[1:]:
            for f in vdir.iterdir():
                f.unlink()
            vdir.rmdir()
    with pytest.raises(ValueError, match="2 ракурси"):
        load_folder(tmp_path / "one_view")
    (tmp_path / "bad.csv").write_text("file,label\nx.png,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="path, class, view"):
        load_dataset(tmp_path / "bad.csv")


def test_train_options_and_end_to_end(tmp_path):
    """Повний цикл на «зовнішньому» наборі (папка) з аугментацією і вагами класів."""
    from uavxai.pipeline import run_all
    ds = make_synthetic(14)
    export_folder(ds, tmp_path / "ext", per_cell=14)
    res = run_all(str(tmp_path / "out"), str(tmp_path / "ext"), epochs=1, fast=True, log=lambda s: None,
                  size=48, augment=True, balanced=True, flip=False)
    assert res["size"] == 48 and res["modes"].keys() == {"grid"}
    assert res["counts"].sum() == 16 * 14 and "папка" in res["source"]
    assert (tmp_path / "out" / "report.json").exists()


def test_int32_labels_like_windows():
    """На Windows зі старим numpy np.array([...]) дає int32; навчання має працювати і з такими мітками."""
    from uavxai.model import train_model
    ds = make_synthetic(10)
    ds.y, ds.v = ds.y.astype(np.int32), ds.v.astype(np.int32)
    for kw in ({}, dict(balanced=True)):
        model, hist = train_model(ds, epochs=1, log=lambda s: None, **kw)
        assert len(hist) == 1


def test_int32_labels_like_windows():
    """На Windows np.array([...]) дає int32 — навчання не повинно від цього падати."""
    import dataclasses
    from uavxai.model import train_model
    ds = make_synthetic(10, size=32)
    ds = dataclasses.replace(ds, y=ds.y.astype(np.int32), v=ds.v.astype(np.int32), split=ds.split.astype(np.int32))
    assert ds.y.dtype == np.int64
    train_model(ds, epochs=1, log=lambda s: None, balanced=True, augment=True)


if __name__ == "__main__":
    import tempfile
    test_render_shapes(); test_shares_sum_to_one(); test_row_norm_and_js(); test_predict_shapes()
    test_export_and_load(Path(tempfile.mkdtemp()))
    test_manifest_groups_do_not_leak(Path(tempfile.mkdtemp()))
    test_explicit_split_column(Path(tempfile.mkdtemp()))
    test_bbox_crop_and_16bit(Path(tempfile.mkdtemp()))
    test_train_options_and_end_to_end(Path(tempfile.mkdtemp()))
    print("OK")
