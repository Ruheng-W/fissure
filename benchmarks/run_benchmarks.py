"""Standalone synthetic benchmark script for FISSURE (6 null tests + rare-population & multiscale stress tests)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from fissure import Fissure


def rare_class_f1(y_true: np.ndarray, y_pred: np.ndarray, rare_frac: float = 0.01) -> float | None:
    """Mean best-matching F1 across rare true classes (< rare_frac of N and >= 5 points)."""
    n = len(y_true)
    classes, counts = np.unique(y_true, return_counts=True)
    rare_cls = [c for c, cnt in zip(classes, counts) if cnt < rare_frac * n and cnt >= 5]
    if not rare_cls:
        return None
    f1s = []
    for c in rare_cls:
        mask_c = y_true == c
        n_c = int(mask_c.sum())
        p_in_c = y_pred[mask_c]
        p_in_c = p_in_c[p_in_c >= 0]
        if len(p_in_c) == 0:
            f1s.append(0.0)
            continue
        cand_p, tp_cnts = np.unique(p_in_c, return_counts=True)
        f1s.append(max(2.0 * tp / (n_c + int((y_pred == p).sum())) for p, tp in zip(cand_p, tp_cnts)))
    return float(np.mean(f1s))


def generate_synthetic_suite(seed: int = 42):
    """Generate 6 structureless null tests plus rare-population and 3-level imbalanced hierarchy stress tests."""
    rng = np.random.default_rng(seed)
    datasets = {}

    datasets["null_iso_gauss_10k"] = (
        rng.standard_normal((10000, 50)).astype(np.float32),
        np.zeros(10000, dtype=np.int32),
    )

    evals = np.arange(1, 51, dtype=np.float32) ** -1.2
    datasets["null_aniso_gauss_10k"] = (
        (rng.standard_normal((10000, 50)) * np.sqrt(evals)[None, :]).astype(np.float32),
        np.zeros(10000, dtype=np.int32),
    )

    chi2 = rng.chisquare(df=4.0, size=(10000, 1))
    datasets["null_student_t_10k"] = (
        (rng.standard_normal((10000, 50)) * np.sqrt(evals)[None, :] / np.sqrt(chi2 / 4.0)).astype(np.float32),
        np.zeros(10000, dtype=np.int32),
    )

    sr_t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(0.0, 1.0, size=15000))
    sr_h = 21.0 * rng.uniform(0.0, 1.0, size=15000)
    datasets["null_swiss_roll_3d_15k"] = (
        np.column_stack([sr_t * np.cos(sr_t), sr_h, sr_t * np.sin(sr_t)]).astype(np.float32),
        np.zeros(15000, dtype=np.int32),
    )

    t = rng.uniform(0.0, 1.0, size=10000)
    Xt = np.zeros((10000, 50), dtype=np.float32)
    for j in range(10):
        Xt[:, 2 * j] = (2.5 / (j + 1)) * np.cos((j + 1) * np.pi * t)
        Xt[:, 2 * j + 1] = (2.5 / (j + 1)) * np.sin((j + 1) * np.pi * t)
    Xt += rng.standard_normal((10000, 50)).astype(np.float32) * 0.25
    datasets["null_smooth_traj_10k"] = (Xt, np.zeros(10000, dtype=np.int32))

    # Exact Riemannian area-uniform sampling on the saddle sheet via sqrt(det g) rejection.
    # (Uniform (u, v) in parameter space induces a 1.61x surface-density valley at u = 0
    #  between Jacobian modes at u = +/-0.5 because det(g) = 9 * (9 + z_u^2 + z_v^2).)
    max_jac = float(np.sqrt(9.0 * (9.0 + (1.2 * np.pi) ** 2 + (0.6 * np.pi) ** 2)))
    us, vs, tot_s = [], [], 0
    while tot_s < 10000:
        bs = max(4096, (10000 - tot_s) * 2)
        uc = rng.uniform(-1.0, 1.0, size=bs)
        vc = rng.uniform(-1.0, 1.0, size=bs)
        zu = 1.2 * np.pi * np.cos(np.pi * uc) * np.cos(0.5 * np.pi * vc)
        zv = -0.6 * np.pi * np.sin(np.pi * uc) * np.sin(0.5 * np.pi * vc)
        jac = np.sqrt(9.0 * (9.0 + zu * zu + zv * zv))
        acc = rng.uniform(0.0, max_jac, size=bs) < jac
        us.append(uc[acc])
        vs.append(vc[acc])
        tot_s += int(acc.sum())
    u = np.concatenate(us)[:10000]
    v = np.concatenate(vs)[:10000]
    Xs = np.zeros((10000, 50), dtype=np.float32)
    Xs[:, 0], Xs[:, 1] = 3.0 * u, 3.0 * v
    Xs[:, 2] = 1.2 * np.sin(np.pi * u) * np.cos(0.5 * np.pi * v)
    Xs += rng.standard_normal((10000, 50)).astype(np.float32) * 0.2
    datasets["null_uniform_sheet_10k"] = (Xs, np.zeros(10000, dtype=np.int32))

    # Resolution-limit rare stress test (50k giant + five 0.05%-0.20% rare clusters, ~6.8 sigma Mahalanobis)
    D = 50
    g_std = np.sqrt(np.arange(1, D + 1, dtype=np.float32) ** -0.8)
    X_l = [rng.standard_normal((50000, D)).astype(np.float32) * g_std[None, :]]
    y_l = [np.zeros(50000, dtype=np.int32)]
    for idx, sz in enumerate([25, 40, 60, 80, 100], start=1):
        mu = np.zeros(D, dtype=np.float32)
        pcs = rng.choice(D, size=5, replace=False)
        mu[pcs] = 3.05 * g_std[pcs]
        X_l.append(mu[None, :] + rng.standard_normal((sz, D)).astype(np.float32) * (0.70 * g_std[None, :]))
        y_l.append(np.full(sz, idx, dtype=np.int32))
    X_re = np.vstack(X_l)
    y_re = np.concatenate(y_l)
    perm = rng.permutation(len(y_re))
    datasets["rare_extreme_50k"] = (X_re[perm], y_re[perm])

    # Multiscale imbalanced 3-level hierarchy (3 super -> 10 mid -> 26 leaf, 200x imbalance)
    sup_c = rng.standard_normal((3, D)).astype(np.float32) * 14.0
    leaf_sizes = [6000, 4000, 2500, 1800, 1200, 800, 500, 300, 200, 120, 80, 60, 40, 30]
    X_h, y_h = [], []
    cid = 0
    for s in range(3):
        n_m = 4 if s == 0 else 3
        for m in range(n_m):
            mid_c = sup_c[s] + rng.standard_normal(D).astype(np.float32) * 5.0
            n_l = 3 if (s == 0 or m < 2) else 2
            for _ in range(n_l):
                if cid >= 26:
                    break
                sz = leaf_sizes[cid % len(leaf_sizes)]
                lc = mid_c + rng.standard_normal(D).astype(np.float32) * 2.2
                X_h.append(lc + rng.standard_normal((sz, D)).astype(np.float32) * 0.45)
                y_h.append(np.full(sz, cid, dtype=np.int32))
                cid += 1
    Xh = np.vstack(X_h)
    yh = np.concatenate(y_h)
    perm_h = rng.permutation(len(yh))
    datasets["multiscale_imbalanced_hier"] = (Xh[perm_h], yh[perm_h])
    return datasets


def main():
    parser = argparse.ArgumentParser(description="Run FISSURE standalone synthetic benchmark suite.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", default=None, help="Optional path to save JSON results.")
    args = parser.parse_args()

    Fissure(device=args.device).fit(np.random.default_rng(0).standard_normal((300, 10)).astype(np.float32))

    suite = generate_synthetic_suite()
    results = {}
    for name, (X, y) in suite.items():
        t0 = time.perf_counter()
        model = Fissure(device=args.device).fit(X)
        dt = time.perf_counter() - t0
        rec = {"k_pred": int(model.n_clusters_), "time_s": round(dt, 3)}
        if name.startswith("null_"):
            rec["null_pass"] = model.n_clusters_ == 1
        else:
            rec["ari"] = round(float(adjusted_rand_score(y, model.labels_)), 4)
            rec["nmi"] = round(float(normalized_mutual_info_score(y, model.labels_)), 4)
            rf = rare_class_f1(y, model.labels_)
            if rf is not None:
                rec["rare_f1"] = round(rf, 4)
        results[name] = rec
        print(f"{name:28s}: {rec}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
