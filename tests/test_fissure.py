"""Comprehensive behavioral and regression test suite for FISSURE (CPU & CUDA)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from fissure import Fissure, fissure, tl


def _make_multiscale_hierarchy(seed: int = 0):
    """Synthetic 3 super -> 9 mid -> 18 leaf hierarchy in 30D with 6x leaf size imbalance."""
    rng = np.random.default_rng(seed)
    D = 30
    sup_c = rng.standard_normal((3, D)).astype(np.float32) * 8.0
    X_l, y_sup, y_mid, y_leaf = [], [], [], []
    mid_id = 0
    leaf_id = 0
    for s in range(3):
        for m in range(3):
            mc = sup_c[s] + rng.standard_normal(D).astype(np.float32) * 3.0
            for sz in [300, 50]:
                lc = mc + rng.standard_normal(D).astype(np.float32) * 1.1
                pts = lc[None, :] + rng.standard_normal((sz, D)).astype(np.float32) * 0.25
                X_l.append(pts)
                y_sup.append(np.full(sz, s, dtype=np.int32))
                y_mid.append(np.full(sz, mid_id, dtype=np.int32))
                y_leaf.append(np.full(sz, leaf_id, dtype=np.int32))
                leaf_id += 1
            mid_id += 1
    X = np.vstack(X_l)
    perm = rng.permutation(len(X))
    return (
        X[perm],
        np.concatenate(y_sup)[perm],
        np.concatenate(y_mid)[perm],
        np.concatenate(y_leaf)[perm],
    )


def test_null_calibration_suite_cpu():
    """FISSURE outputs K=1 across unimodal clouds (2D/50D Gaussian, anisotropic, Student-t, Cauchy) and smooth manifolds."""
    rng = np.random.default_rng(101)
    # 1. Isotropic 50D Gaussian
    X_iso = rng.standard_normal((2500, 50)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_iso).n_clusters_ == 1

    # 2. 2D standard Gaussian at N=20,000 (guards against core-vs-annulus Fiedler false split)
    X_2d = rng.standard_normal((20000, 2)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_2d).n_clusters_ == 1

    # 3. Anisotropic power-law 50D Gaussian
    evals = np.arange(1, 51, dtype=np.float32) ** -1.2
    X_aniso = (rng.standard_normal((2500, 50)) * np.sqrt(evals)[None, :]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_aniso).n_clusters_ == 1

    # 4. Heavy-tailed Student-t (df=4, anisotropic)
    chi2 = rng.chisquare(df=4.0, size=(2500, 1))
    X_t = (rng.standard_normal((2500, 50)) * np.sqrt(evals)[None, :] / np.sqrt(chi2 / 4.0)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_t).n_clusters_ == 1

    # 5. Ultra-heavy-tailed Cauchy (df=1, 5D) across 5 independent seeds
    for sd in range(5):
        Xc = np.random.default_rng(200 + sd).standard_cauchy((2000, 5)).astype(np.float32)
        assert Fissure(device="cpu").fit(Xc).n_clusters_ == 1

    # 6. Smooth 1D curved trajectory in 20D
    t = rng.uniform(0.0, 1.0, size=2500)
    X_traj = np.zeros((2500, 20), dtype=np.float32)
    for j in range(5):
        X_traj[:, 2 * j] = (2.0 / (j + 1)) * np.cos((j + 1) * np.pi * t)
        X_traj[:, 2 * j + 1] = (2.0 / (j + 1)) * np.sin((j + 1) * np.pi * t)
    X_traj += rng.standard_normal((2500, 20)).astype(np.float32) * 0.2
    assert Fissure(device="cpu").fit(X_traj).n_clusters_ == 1

    # 7. Uniform ring S^1 embedded in 10D
    ang = rng.uniform(0.0, 2.0 * np.pi, size=2000)
    X_ring = np.zeros((2000, 10), dtype=np.float32)
    X_ring[:, 0] = 3.0 * np.cos(ang)
    X_ring[:, 1] = 3.0 * np.sin(ang)
    X_ring += rng.standard_normal((2000, 10)).astype(np.float32) * 0.15
    assert Fissure(device="cpu").fit(X_ring).n_clusters_ == 1

    # 8. Swiss Roll 3D
    sr_t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(0.0, 1.0, size=3000))
    sr_h = 21.0 * rng.uniform(0.0, 1.0, size=3000)
    X_sr = np.column_stack([sr_t * np.cos(sr_t), sr_h, sr_t * np.sin(sr_t)]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_sr).n_clusters_ == 1


def test_monotone_power_separated_gaussians():
    """Well-separated Gaussians (8-sigma in 10D and 5-sigma in 50D) must never collapse via stray bridges."""
    for sd in range(4):
        rng = np.random.default_rng(300 + sd)
        # 8-sigma separated in 10D (N=4000)
        Xa = rng.standard_normal((2000, 10)).astype(np.float32)
        Xb = rng.standard_normal((2000, 10)).astype(np.float32)
        Xb[:, 0] += 8.0
        X10 = np.vstack([Xa, Xb])
        y10 = np.array([0] * 2000 + [1] * 2000, dtype=np.int32)
        m10 = Fissure(device="cpu").fit(X10)
        assert m10.n_clusters_ == 2
        assert adjusted_rand_score(y10, m10.labels_) >= 0.99

        # 5-sigma separated in 50D (N=4000, tests Stage 2 when Phase A contracts to Km=1)
        Xa50 = rng.standard_normal((2000, 50)).astype(np.float32)
        Xb50 = rng.standard_normal((2000, 50)).astype(np.float32)
        Xb50[:, 0] += 5.5
        X50 = np.vstack([Xa50, Xb50])
        y50 = np.array([0] * 2000 + [1] * 2000, dtype=np.int32)
        m50 = Fissure(device="cpu").fit(X50)
        assert m50.n_clusters_ == 2
        assert adjusted_rand_score(y50, m50.labels_) >= 0.95


def test_resolution_limit_rare_detection():
    """Simultaneously detect 0.25% rare clusters alongside a 10,000-cell homogeneous giant without shattering."""
    rng = np.random.default_rng(7)
    D = 30
    giant_std = np.sqrt(np.arange(1, D + 1, dtype=np.float32) ** -0.8)
    X_g = rng.standard_normal((10000, D)).astype(np.float32) * giant_std[None, :]
    X_list = [X_g]
    y_list = [np.zeros(10000, dtype=np.int32)]
    for idx, sz in enumerate([25, 40], start=1):
        mu = np.zeros(D, dtype=np.float32)
        pcs = np.arange(4 + 5 * (idx - 1), 9 + 5 * (idx - 1))
        mu[pcs] = 3.2 * giant_std[pcs]
        X_r = mu[None, :] + rng.standard_normal((sz, D)).astype(np.float32) * (0.7 * giant_std[None, :])
        X_list.append(X_r)
        y_list.append(np.full(sz, idx, dtype=np.int32))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    model = Fissure(device="cpu").fit(X)
    assert model.n_clusters_ == 3
    assert adjusted_rand_score(y, model.labels_) >= 0.95
    p0 = model.labels_[y == 0]
    _, cnts = np.unique(p0, return_counts=True)
    assert cnts.max() / len(p0) >= 0.995


def test_multiscale_hierarchy_consistency_and_exact_cut_counts():
    """Discover exact 18 leaves, recover 9 mid & 3 super clades, and guarantee cut(k) returns exact k clusters."""
    X, y_sup, y_mid, y_leaf = _make_multiscale_hierarchy(seed=42)
    model = Fissure(device="cpu").fit(X)
    assert model.n_clusters_ == 18
    assert adjusted_rand_score(y_leaf, model.labels_) >= 0.99
    assert adjusted_rand_score(y_mid, model.cut(9)) >= 0.99
    assert adjusted_rand_score(y_sup, model.cut(3)) >= 0.99
    assert model.linkage_.shape == (17, 4)

    # Every 1 <= k <= K must return exact k distinct clusters in 0..k-1
    for k in range(1, model.n_clusters_ + 1):
        ck = model.cut(k)
        assert list(np.unique(ck)) == list(range(k))


def test_exact_determinism_eigsh_row_perm_shift_and_scale_invariance():
    """Bit-for-bit determinism (including eigsh n > 160), exact row-permutation invariance, and shift/scale invariance."""
    rng = np.random.default_rng(123)
    # 2,000-point structured dataset with >160 points per cluster so ARPACK eigsh runs
    X_big = np.vstack([
        rng.standard_normal((1000, 10)) + np.array([0.0] * 10),
        rng.standard_normal((1000, 10)) + np.array([5.0] + [0.0] * 9),
    ]).astype(np.float32)
    l_a = fissure(X_big, device="cpu")
    l_b = fissure(X_big, device="cpu")
    assert np.array_equal(l_a, l_b)

    # Exact row-order invariance under random row shuffle
    X, _, _, _ = _make_multiscale_hierarchy(seed=9)
    l1 = fissure(X, device="cpu")
    perm = rng.permutation(len(X))
    l_perm = fissure(X[perm], device="cpu")
    assert np.array_equal(l1[perm], l_perm)

    # Exact shift invariance (X + 1e5) and scale invariance (X * 100 and X * 1e-12)
    l_shift = fissure(X.astype(np.float64) + 1e5, device="cpu")
    assert adjusted_rand_score(l1, l_shift) >= 0.999
    l_big = fissure(X * 100.0, device="cpu")
    assert adjusted_rand_score(l1, l_big) >= 0.999
    l_tiny = fissure(X.astype(np.float64) * 1e-12, device="cpu")
    assert adjusted_rand_score(l1, l_tiny) >= 0.999


def test_online_predict_coarse_id_alignment_and_ood_novelty():
    """predict(X_new, n_clusters=k) matches cut(k) IDs even on single-cluster queries and flags OOD novelty."""
    X, y_sup, _, y_leaf = _make_multiscale_hierarchy(seed=11)
    n_train = int(0.8 * len(X))
    X_tr, y_tr = X[:n_train], y_leaf[:n_train]
    X_te, y_te = X[n_train:], y_leaf[n_train:]

    model = Fissure(device="cpu").fit(X_tr)
    ref_before = model.labels_.copy()

    probs_te, nov_in = model.predict_proba(X_te)
    pred_te = model.predict(X_te)
    assert np.array_equal(model.labels_, ref_before)
    assert adjusted_rand_score(y_te, pred_te) >= 0.99
    assert np.allclose(probs_te.sum(axis=1), 1.0, atol=1e-5)

    # Coarser-level ID alignment check: query ONLY points from coarse cluster 1 and 2 individually!
    cut3 = model.cut(3)
    for target_c in [0, 1, 2]:
        sub_mask = cut3 == target_c
        pred_sub = model.predict(X_tr[sub_mask][:10], n_clusters=3)
        assert np.all(pred_sub == target_c)

    # Novel unseen OOD population shifted far away
    rng = np.random.default_rng(99)
    X_ood = (
        np.full((100, X.shape[1]), 12.0, dtype=np.float32)
        + rng.standard_normal((100, X.shape[1])).astype(np.float32) * 0.3
    )
    nov_ood = model.novelty_score(X_ood)
    y_ood = np.concatenate([np.zeros(len(nov_in)), np.ones(len(nov_ood))])
    auroc = roc_auc_score(y_ood, np.concatenate([nov_in, nov_ood]))
    assert auroc >= 0.99


def test_anndata_wrapper_and_h5ad_roundtrip(tmp_path):
    """Test drop-in fissure.tl.fissure, h5ad serialization round-trip, and fissure.tl.predict."""
    ad = pytest.importorskip("anndata")
    X, _, _, y_leaf = _make_multiscale_hierarchy(seed=21)
    n_tr = int(0.8 * len(X))
    adata_tr = ad.AnnData(X=np.zeros((n_tr, 2), dtype=np.float32))
    adata_tr.obsm["X_pca"] = X[:n_tr]
    adata_te = ad.AnnData(X=np.zeros((len(X) - n_tr, 2), dtype=np.float32))
    adata_te.obsm["X_pca"] = X[n_tr:]

    tl.fissure(adata_tr, device="cpu")
    assert "fissure" in adata_tr.obs
    assert "fissure" in adata_tr.uns
    assert adata_tr.uns["fissure"]["n_clusters"] == 18

    # Must survive write_h5ad -> read_h5ad cleanly!
    h5_path = tmp_path / "fissure_ref.h5ad"
    adata_tr.write_h5ad(h5_path)
    adata_reloaded = ad.read_h5ad(h5_path)

    tl.predict(adata_te, adata_reloaded, device="cpu")
    assert "fissure" in adata_te.obs
    assert "fissure_confidence" in adata_te.obs
    assert "fissure_novelty" in adata_te.obs
    assert adjusted_rand_score(y_leaf[n_tr:], adata_te.obs["fissure"].astype(int).values) >= 0.99


def test_edge_cases_and_cuda_parity():
    """Verify N=1, N=2, NaN validation on fit & predict, and CPU/CUDA parity."""
    with pytest.raises(ValueError):
        Fissure(device="cpu").fit(np.zeros((10,), dtype=np.float32))
    with pytest.raises(ValueError):
        Fissure(device="cpu").fit(np.array([[np.nan, 1.0]], dtype=np.float32))

    # N=1 and N=2 must succeed with finite novelty scores
    m1 = Fissure(device="cpu").fit(np.ones((1, 5), dtype=np.float32))
    assert m1.n_clusters_ == 1
    p1, n1 = m1.predict_proba(np.ones((2, 5), dtype=np.float32))
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(n1))

    m2 = Fissure(device="cpu").fit(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32))
    assert m2.n_clusters_ == 1
    p2, n2 = m2.predict_proba(np.array([[0.5, 0.0]], dtype=np.float32))
    assert np.all(np.isfinite(p2)) and np.all(np.isfinite(n2))

    # NaN in predict_proba must raise ValueError
    with pytest.raises(ValueError):
        m2.predict_proba(np.array([[np.nan, 0.0]], dtype=np.float32))

    # CUDA parity check
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    X, _, _, _ = _make_multiscale_hierarchy(seed=33)
    l_cpu = Fissure(device="cpu").fit_predict(X)
    l_gpu = Fissure(device="cuda").fit_predict(X)
    assert adjusted_rand_score(l_cpu, l_gpu) >= 0.999
