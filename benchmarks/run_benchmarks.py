"""Reproducible synthetic & public-dataset benchmark runner for FISSURE."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from fissure import Fissure


def generate_synthetic_suite(seed: int = 42):
    """Generate the 6 null-calibration stress tests and 2 resolution/hierarchy stress tests."""
    rng = np.random.default_rng(seed)
    datasets = {}

    # 1. Isotropic 50D Gaussian (10k)
    datasets["null_iso_gauss_10k"] = (rng.standard_normal((10000, 50)).astype(np.float32), np.zeros(10000, dtype=np.int32))

    # 2. Anisotropic power-law 50D Gaussian (10k)
    evals = np.arange(1, 51, dtype=np.float32) ** -1.2
    datasets["null_aniso_gauss_10k"] = (
        (rng.standard_normal((10000, 50)) * np.sqrt(evals)[None, :]).astype(np.float32),
        np.zeros(10000, dtype=np.int32),
    )

    # 3. Heavy-tailed Student-t df=4 (10k)
    chi2 = rng.chisquare(df=4.0, size=(10000, 1))
    datasets["null_student_t_10k"] = (
        (rng.standard_normal((10000, 50)) * np.sqrt(evals)[None, :] / np.sqrt(chi2 / 4.0)).astype(np.float32),
        np.zeros(10000, dtype=np.int32),
    )

    # 4. 3D Swiss Roll (15k)
    sr_t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(0.0, 1.0, size=15000))
    sr_h = 21.0 * rng.uniform(0.0, 1.0, size=15000)
    datasets["null_swiss_roll_3d_15k"] = (
        np.column_stack([sr_t * np.cos(sr_t), sr_h, sr_t * np.sin(sr_t)]).astype(np.float32),
        np.zeros(15000, dtype=np.int32),
    )

    # 5. Smooth 10-harmonic 1D trajectory in 50D (10k)
    t = rng.uniform(0.0, 1.0, size=10000)
    Xt = np.zeros((10000, 50), dtype=np.float32)
    for j in range(10):
        Xt[:, 2 * j] = (2.5 / (j + 1)) * np.cos((j + 1) * np.pi * t)
        Xt[:, 2 * j + 1] = (2.5 / (j + 1)) * np.sin((j + 1) * np.pi * t)
    Xt += rng.standard_normal((10000, 50)).astype(np.float32) * 0.25
    datasets["null_smooth_traj_10k"] = (Xt, np.zeros(10000, dtype=np.int32))

    # 6. Curved 2D uniform sheet in 50D (10k)
    u = rng.uniform(-1.0, 1.0, size=10000)
    v = rng.uniform(-1.0, 1.0, size=10000)
    Xs = np.zeros((10000, 50), dtype=np.float32)
    Xs[:, 0], Xs[:, 1] = 3.0 * u, 3.0 * v
    Xs[:, 2] = 1.2 * np.sin(np.pi * u) * np.cos(0.5 * np.pi * v)
    Xs += rng.standard_normal((10000, 50)).astype(np.float32) * 0.2
    datasets["null_uniform_sheet_10k"] = (Xs, np.zeros(10000, dtype=np.int32))

    # 7. Resolution-limit rare stress test (50k giant + five 0.05%-0.20% rare clusters)
    D = 50
    g_std = np.sqrt(np.arange(1, D + 1, dtype=np.float32) ** -0.8)
    X_l = [rng.standard_normal((50000, D)).astype(np.float32) * g_std[None, :]]
    y_l = [np.zeros(50000, dtype=np.int32)]
    for idx, sz in enumerate([25, 40, 60, 80, 100], start=1):
        mu = np.zeros(D, dtype=np.float32)
        pcs = np.arange(5 + 6 * (idx - 1), 11 + 6 * (idx - 1))
        mu[pcs] = 3.2 * g_std[pcs]
        X_l.append(mu[None, :] + rng.standard_normal((sz, D)).astype(np.float32) * (0.75 * g_std[None, :]))
        y_l.append(np.full(sz, idx, dtype=np.int32))
    X_re = np.vstack(X_l)
    y_re = np.concatenate(y_l)
    perm = rng.permutation(len(y_re))
    datasets["rare_extreme_50k"] = (X_re[perm], y_re[perm])
    return datasets


def main():
    parser = argparse.ArgumentParser(description="Run FISSURE synthetic benchmark suite.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", default=None, help="Optional path to save JSON results.")
    args = parser.parse_args()

    # Warm up JIT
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
        results[name] = rec
        print(f"{name:26s}: {rec}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
