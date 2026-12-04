"""Ракурсно-залежна значущість: матриця Phi, відмінність між ракурсами,
стабільність і перевірка достовірності (криві видалення).

Відповідність розділу 1.4 дипломної роботи:
  (1.2)-(1.3)  ->  phi_matrix()          матриця "ракурс x група", рядки нормовані
  (1.4)        ->  deletion_auc()        площа під кривою видалення (критерій К2)
  (1.5)        ->  js_div(), js_tests()  дивергенція Єнсена-Шеннона (критерій К3)
  К4           ->  split_half_stability()  кореляція Спірмена між половинами вибірки
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon

from .model import UavNet
from .xai import target_prob


# ------------------------------------------------------------ матриця Phi
def norm_rows(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Формула (1.3): ділимо кожен рядок на суму (рядок без внеску лишається нулями)."""
    s = a.sum(-1, keepdims=True)
    return np.where(s > eps, a / np.maximum(s, eps), 0.0)


def phi_matrix(phi: np.ndarray, v: np.ndarray, n_views: int, mask: np.ndarray | None = None):
    """Формули (1.2)-(1.3): усереднення phi по ракурсу та нормування.
    Повертає (Phi_hat (M,P), кількість зразків (M,)). Порожній ракурс = NaN."""
    M = np.full((n_views, phi.shape[1]), np.nan)
    cnt = np.zeros(n_views, int)
    for a in range(n_views):
        sel = (v == a) if mask is None else (v == a) & mask
        cnt[a] = int(sel.sum())
        if cnt[a]:
            M[a] = phi[sel].mean(0)
    ok = cnt > 0
    M[ok] = norm_rows(M[ok])
    return M, cnt


def fit_profiles(phi: np.ndarray, y: np.ndarray, v: np.ndarray, n_cls: int, n_views: int) -> dict:
    """Профілі значущості різної деталізації (для перевірки достовірності)."""
    P = phi.shape[1]
    glob = norm_rows(phi.mean(0))
    by_view, _ = phi_matrix(phi, v, n_views)
    by_class = np.stack([norm_rows(phi[y == c].mean(0)) if (y == c).any() else glob for c in range(n_cls)])
    by_cv = np.zeros((n_cls, n_views, P))
    for c in range(n_cls):
        m, cnt = phi_matrix(phi, v, n_views, mask=(y == c))
        for a in range(n_views):
            by_cv[c, a] = m[a] if cnt[a] else by_view[a]
    by_view = np.where(np.isnan(by_view), glob, by_view)
    return dict(glob=glob, by_view=by_view, by_class=by_class, by_cv=by_cv)


# --------------------------------------------- відмінність між ракурсами
def js_div(p: np.ndarray, q: np.ndarray) -> float:
    """Формула (1.5): дивергенція Єнсена-Шеннона (основа 2, значення 0..1)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.sum() <= 0 or q.sum() <= 0:
        return float("nan")
    return float(jensenshannon(p, q, base=2) ** 2)


def js_tests(phi: np.ndarray, v: np.ndarray, n_views: int, n_perm: int = 1000, seed: int = 0) -> dict:
    """JS між усіма парами ракурсів, p-значення перестановочного тесту та базова
    лінія (JS між випадковими половинами одного ракурсу)."""
    rng = np.random.default_rng(seed)
    D = np.zeros((n_views, n_views))
    Pv = np.ones((n_views, n_views))
    for a in range(n_views):
        for b in range(a + 1, n_views):
            A, B = phi[v == a], phi[v == b]
            if len(A) < 2 or len(B) < 2:
                D[a, b] = D[b, a] = np.nan
                continue
            obs = js_div(norm_rows(A.mean(0)), norm_rows(B.mean(0)))
            pool, n1 = np.concatenate([A, B]), len(A)
            null = np.empty(n_perm)
            for k in range(n_perm):
                perm = rng.permutation(len(pool))
                null[k] = js_div(norm_rows(pool[perm[:n1]].mean(0)), norm_rows(pool[perm[n1:]].mean(0)))
            D[a, b] = D[b, a] = obs
            Pv[a, b] = Pv[b, a] = (1 + np.sum(null >= obs)) / (1 + n_perm)
    within = np.zeros(n_views)
    for a in range(n_views):
        A = phi[v == a]
        if len(A) < 4:
            within[a] = np.nan
            continue
        vals = []
        for _ in range(200):
            perm = rng.permutation(len(A))
            h = len(A) // 2
            vals.append(js_div(norm_rows(A[perm[:h]].mean(0)), norm_rows(A[perm[h:2 * h]].mean(0))))
        within[a] = float(np.nanmean(vals))
    return dict(js=D, p=Pv, within=within)


def split_half_stability(phi: np.ndarray, v: np.ndarray, n_views: int, n_boot: int = 200, seed: int = 0):
    """К4: середня кореляція Спірмена між профілями двох випадкових половин ракурсу."""
    rng = np.random.default_rng(seed)
    out = np.full(n_views, np.nan)
    for a in range(n_views):
        A = phi[v == a]
        if len(A) < 4:
            continue
        vals = []
        for _ in range(n_boot):
            perm = rng.permutation(len(A))
            h = len(A) // 2
            m1, m2 = A[perm[:h]].mean(0), A[perm[h:2 * h]].mean(0)
            if np.ptp(m1) > 0 and np.ptp(m2) > 0:
                vals.append(stats.spearmanr(m1, m2)[0])
        out[a] = float(np.nanmean(vals)) if vals else np.nan
    return out


# --------------------------------------- достовірність: криві видалення
def present_groups(groups: np.ndarray, n_groups: int, min_pix: int = 6, exclude: tuple = ()) -> np.ndarray:
    N = len(groups)
    flat = groups.reshape(N, -1)
    pres = np.stack([(flat == p).sum(1) >= min_pix for p in range(n_groups)], 1)
    for e in exclude:
        pres[:, e] = False
    return pres


def make_orders(profile: np.ndarray, present: np.ndarray):
    """Порядок видалення: від найзначущої групи до найменш значущої (лише наявні групи)."""
    score = np.where(present, profile, -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")
    return order, present.sum(1)


def deletion_auc(model: UavNet, X: np.ndarray, groups: np.ndarray, bg: np.ndarray, target: np.ndarray,
                 order: np.ndarray, n: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Формула (1.4): послідовно «вимикаємо» групи за порядком і інтегруємо
    ймовірність цільового класу. Чим МЕНШЕ AUC, тим швидше падає впевненість,
    тобто тим точніше порядок вказує на справді важливі групи."""
    N, max_n = len(X), int(n.max())
    probs = np.zeros((N, max_n + 1))
    Xc = X.copy()
    probs[:, 0] = target_prob(model, Xc, target, device)
    for t in range(max_n):
        g, valid = order[:, t], n > t
        mask = (groups == g[:, None, None]) & valid[:, None, None]
        Xc = np.where(mask, bg[:, None, None], Xc).astype(np.float32)
        probs[:, t + 1] = target_prob(model, Xc, target, device)
    auc = np.full(N, np.nan)
    for i in range(N):
        k = int(n[i])
        if k > 0:
            p = probs[i, :k + 1]
            auc[i] = ((p[:-1] + p[1:]) / 2).sum() / k
    return auc


def deletion_study(model, X, groups, bg, pred_c, pred_v, phi_oracle, present, profiles,
                   n_rand: int = 3, seed: int = 0, device: str = "cpu") -> dict:
    """Порівняння стратегій упорядкування груп за AUC видалення (К2).

    random      - випадковий порядок (нижня межа корисності);
    global      - один профіль для всіх (без урахування ракурсу і класу);
    view        - профіль за ПЕРЕДБАЧЕНИМ ракурсом;
    class       - профіль за передбаченим класом;
    class_view  - профіль за передбаченим класом і ракурсом;
    oracle      - значущість самого кадру (потребує окремого розрахунку на кожному кадрі;
                  це НЕ гарантована верхня межа: жадібне видалення за картою значущості неоптимальне).
    Профілі підібрано на валідаційній вибірці, оцінювання виконано на тестовій.
    """
    rng = np.random.default_rng(seed)
    N, P = present.shape
    prof = {
        "global": np.broadcast_to(profiles["glob"], (N, P)),
        "view": profiles["by_view"][pred_v],
        "class": profiles["by_class"][pred_c],
        "class_view": profiles["by_cv"][pred_c, pred_v],
        "oracle": phi_oracle,
    }
    res = {}
    rand_runs = []
    for _ in range(n_rand):
        o, n = make_orders(rng.random((N, P)), present)
        rand_runs.append(deletion_auc(model, X, groups, bg, pred_c, o, n, device))
    res["random"] = np.nanmean(rand_runs, 0)
    for name, p in prof.items():
        o, n = make_orders(np.asarray(p), present)
        res[name] = deletion_auc(model, X, groups, bg, pred_c, o, n, device)
    ok = ~np.isnan(res["global"])
    summary = {k: dict(mean=float(np.nanmean(a[ok])), sem=float(stats.sem(a[ok], nan_policy="omit")))
               for k, a in res.items()}

    def paired(a, b):  # a краще за b, якщо AUC менша
        d = res[a][ok] - res[b][ok]
        try:
            pval = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            pval = 1.0
        return dict(diff=float(d.mean()), p=pval)

    return dict(summary=summary, n=int(ok.sum()),
                paired={"view_vs_global": paired("view", "global"),
                        "class_view_vs_class": paired("class_view", "class"),
                        "class_view_vs_global": paired("class_view", "global")})
