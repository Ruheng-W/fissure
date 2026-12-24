"""The compiled kernels against plain numpy, the merge law against its theorem, and whole fits against their invariances."""

import math
import os
import pickle
import subprocess
import sys
from ctypes import byref

import numpy as np
import pytest
from scipy import sparse

from fissure import Fissure
from fissure._native import _native, _stats


# ------------------------------------------------------------------ inputs
def blobs(n=1500, d=12, k=6, seed=0, gap=6.0):
    r = np.random.default_rng(seed)
    y = r.integers(0, k, n)
    return (r.standard_normal((k, d))[y] * gap + r.standard_normal((n, d))).astype(np.float32), y


def tables():
    r = np.random.default_rng(5)
    yield "gaussian", r.standard_normal((700, 9)).astype(np.float32)
    yield "wide", r.standard_normal((300, 400)).astype(np.float32)
    yield "blobs", blobs()[0]
    yield "ties", r.integers(0, 3, (900, 5)).astype(np.float32)
    yield "heavy", r.standard_t(2.0, (800, 7)).astype(np.float64)
    yield "line", r.random((600, 1)).astype(np.float32)


def same(a, b):
    return np.array_equal(a.labels_, b.labels_) and np.array_equal(a.linkage_, b.linkage_)


# ----------------------------------------------------------------- kernels
@pytest.mark.parametrize("name,x", list(tables()))
def test_nearest_rows_match_brute_force(name, x):
    x = np.unique(x, axis=0)  # which of several equal rows comes first is not defined by distance
    n, k = len(x), min(40, len(x) - 1)
    ids, d2 = np.empty((n, k), np.int32), np.empty((n, k))
    s = _native.Source(x)
    _native.call("fissure_nearest", s.ref, s.ref, None, k, ids, d2)
    z = x.astype(np.float64)
    full = ((z[:, None] - z[None]) ** 2).sum(2)
    np.fill_diagonal(full, np.inf)
    best = np.sort(full, axis=1)[:, :k]
    np.testing.assert_allclose(d2, best, rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(np.take_along_axis(full, ids.astype(np.int64), 1), best, rtol=1e-12, atol=1e-300)
    assert all(len(set(row)) == k for row in ids.tolist())



def test_singular_values_of_deficient_tables():
    """Exactly deficient tables once kept the rotations going for ever."""
    r = np.random.default_rng(2)
    cube = np.stack(np.meshgrid(*[np.arange(2.0)] * 3, indexing="ij"), -1).reshape(-1, 3) - 0.5
    cases = [cube @ r.standard_normal((3, 9)), np.repeat(r.standard_normal((1, 7)), 5, 0), np.eye(6, 9) * 3.7]
    cases += [r.standard_normal((m, 3)) @ r.standard_normal((3, 11)) for m in (3, 8, 30)]
    cases += [r.standard_normal((8, 12)) * 10.0 ** r.uniform(-12, 12, (8, 1)) for _ in range(20)]
    for t in cases:
        u, s, v = _native.svd(np.ascontiguousarray(t))
        full = np.linalg.svd(t, compute_uv=False)
        np.testing.assert_allclose(s, full[: len(s)], atol=1e-12 * full[0])
        assert (full[len(s):] <= 1e-13 * full[0]).all()
        np.testing.assert_allclose((u * s) @ v, t, atol=1e-11 * full[0])


# --------------------------------------------------------------- merge law
def halves(f, mid, dx):
    """Best cut in two of a density on a grid: masses, squared distance of the means, variances."""
    mass = f * dx / (f * dx).sum()
    c0, c1 = np.cumsum(mass)[:-1], np.cumsum(mass * mid)[:-1]
    total = (mass * mid).sum()
    j = int(np.argmax((c1 - c0 * total) ** 2 / (c0 * (1 - c0)))) + 1
    out = []
    for side in (slice(0, j), slice(j, None)):
        m = mass[side].sum()
        mu = (mass[side] * mid[side]).sum() / m
        out.append((m, mu, (mass[side] * ((mid[side] - mu) ** 2 + dx[side] ** 2 / 12)).sum() / m))
    return out



def test_growing_spread_is_one_population_unless_there_is_a_gap():
    """A cloud that widens along a line stays whole; two clusters on the same line do not."""
    r = np.random.default_rng(4)
    whole = parted = 0
    for _ in range(6):
        t = r.uniform(-3, 3, 1500)
        one = np.column_stack((t, r.standard_normal((1500, 10)) * np.exp(0.25 * t)[:, None]))
        whole += Fissure(device="cpu").fit(one).n_clusters_ == 1
        t = np.r_[r.normal(-5, 1, 750), r.normal(5, 1, 750)]
        two = np.column_stack((t, r.standard_normal((1500, 10)) * np.exp(0.1 * t)[:, None]))
        parted += Fissure(device="cpu").fit(two).n_clusters_ == 2
    assert (whole, parted) == (6, 6)


# -------------------------------------------------------------- whole fits
@pytest.mark.parametrize("name,x", list(tables()))
def test_order_of_rows_and_unit_do_not_matter(name, x):
    r, a = np.random.default_rng(6), Fissure(device="cpu").fit(x)
    p = r.permutation(len(x))
    b = Fissure(device="cpu").fit(x[p])
    assert np.array_equal(a.labels_[p], b.labels_) and np.array_equal(a.linkage_, b.linkage_)
    assert same(a, Fissure(device="cpu").fit(x * x.dtype.type(0.0078125)))


def test_all_ways_to_hold_a_matrix_agree():
    x = np.round(blobs(n=900, d=8, seed=7)[0] * 4)
    a = Fissure(device="cpu").fit(x.astype(np.float32))
    for other in (x.astype(np.float64), x.astype(np.int16), np.asfortranarray(x), x.astype(">f4"), np.repeat(x, 2, 1)[:, ::2],
                  x[::-1][::-1], sparse.csr_matrix(x)):
        assert same(a, Fissure(device="cpu").fit(other))


CHILD = """
import sys, numpy as np
from fissure import Fissure
m = Fissure(device="cpu").fit(np.load(sys.argv[1]))
np.savez(sys.argv[2], a=m.labels_, b=m.linkage_, c=np.asarray(m._cand_margins_))
"""


def test_threads_and_instruction_set_leave_every_bit(tmp_path):
    x = blobs(n=6000, d=20, k=9, seed=8, gap=3.0)[0]
    np.save(tmp_path / "x.npy", x)
    here, out = os.path.dirname(_native.__file__), []
    flags = open("/proc/cpuinfo").read() if os.path.exists("/proc/cpuinfo") else ""
    settings = [{"FISSURE_NUM_THREADS": str(t)} for t in (1, 2, 5)]
    settings += [{"FISSURE_LIBRARY": f"{here}/libfissure_x86-64-{v}.so"} for v, f in (("v3", " avx2 "), ("v4", " avx512f "))
                 if f in flags and os.path.exists(f"{here}/libfissure_x86-64-{v}.so")]
    for i, env in enumerate(settings):
        subprocess.run([sys.executable, "-c", CHILD, str(tmp_path / "x.npy"), str(tmp_path / f"{i}.npz")], check=True,
                       env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(here)), **env})
        out.append(np.load(tmp_path / f"{i}.npz"))
    for z in out[1:]:
        assert all(np.array_equal(out[0][k], z[k]) for k in "abc")


def test_model_answers_for_its_own_rows_and_survives_pickling():
    x, _ = blobs(seed=9)
    m = Fissure(device="cpu").fit(x)
    again = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m.predict(x), m.labels_) and np.array_equal(again.predict(x), m.labels_)
    x[0, 0] += 1.0
    with pytest.raises(ValueError, match="changed in place"):
        m.predict(x[:5])


@pytest.mark.skipif(not _native.gpu(), reason="no CUDA device")
def test_device_gives_the_same_bits():
    lib = _native._lib
    lib.fissure_gpu_always(1)
    try:
        for name, x in tables():
            a, b = Fissure(device="cpu").fit(x), Fissure(device="cuda").fit(x)
            assert same(a, b) and np.array_equal(a._cand_margins_, b._cand_margins_), name
    finally:
        lib.fissure_gpu_always(0)


def test_multigroup_categorical_rank_and_labels_match_python_engine():
    """Native QR span() matches Python v0.12.0 rank and labels on planted multi-column one-hot tables."""
    pytest.importorskip("numba")
    from fissure._core import Fissure as PyFissure
    from fissure._support import Rows as PyRows
    from fissure._native._support import Rows as NatRows

    for seed, n_cols, n_cats, n_groups in [
        (150172, 4, 6, 2),
        (150173, 5, 5, 3),
        (150174, 3, 8, 2),
        (150175, 6, 4, 4),
    ]:
        rng = np.random.default_rng(seed)
        n = 600
        y = rng.integers(0, n_groups, n)
        blocks = []
        for c in range(n_cols):
            probs = rng.dirichlet(np.full(n_cats, 0.35), size=n_groups)
            cats = np.array([rng.choice(n_cats, p=probs[g]) for g in y])
            blocks.append(np.eye(n_cats, dtype=np.float32)[cats])
        X = np.hstack(blocks)
        m_nat = Fissure(device="cpu").fit(X)
        m_py = PyFissure(device="cpu").fit(X)
        assert len(NatRows(X, None, False).span()) == len(PyRows(X).span())
        assert m_nat.n_clusters_ == m_py.n_clusters_
        assert np.array_equal(m_nat.labels_, m_py.labels_)


def test_repeated_rows_wide_rank_matches_numpy_svd():
    """Repeated rows when n <= d must give exact NumPy SVD rank (row_basis full re-orth on collapse)."""
    from fissure._native._support import Rows as NatRows

    for n, d, n_unique, seed in [(300, 600, 150, 7), (600, 1000, 400, 11)]:
        rng = np.random.default_rng(seed)
        base = rng.standard_normal((n_unique, d)).astype(np.float64)
        idx = np.concatenate([np.arange(n_unique), rng.integers(0, n_unique, n - n_unique)])
        X = base[idx]
        Xc = X - X.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Xc, compute_uv=False)
        expected_rank = int(np.sum(s > np.finfo(float).eps * min(n, d) * s[0]))
        nat_eigs = NatRows(X, None, False).span()
        assert len(nat_eigs) == expected_rank


def test_symmetric_axis_points_no_math_domain_error():
    """Symmetric knockout panels with near-zero Haar variance must not raise math domain error."""
    for d in (4, 6, 8):
        X = np.vstack([1.0 - np.eye(d), 4.0 - np.eye(d) * 4.0])
        m = Fissure(device="cpu").fit(X)
        assert m.n_clusters_ >= 1 and len(m.labels_) == len(X)


def test_wide_lowrank_and_duplicated_gene_peel_matches_python():
    """Recursive peel_triangle handles float64 low-rank and float32 low-rank + duplicated columns accurately."""
    pytest.importorskip("numba")
    from fissure._core import Fissure as PyFissure
    from fissure._support import Rows as PyRows
    from fissure._native._support import Rows as NatRows

    rng = np.random.default_rng(2026)
    # 1. float64 exact low-rank (> 256 cols, rank 20 -> exercises ||U_22||_F <= least path)
    X64 = rng.standard_normal((500, 20)) @ rng.standard_normal((20, 320))
    e_nat64, e_py64 = NatRows(X64, None, False).span(), PyRows(X64).span()
    assert len(e_nat64) == len(e_py64) == 20
    assert np.allclose(e_nat64, e_py64, rtol=1e-6, atol=1e-9)

    # 2. float32 low-rank + duplicated column + varied scales (> 256 cols -> exercises multi-level peel recursion!)
    scales = np.geomspace(1.0, 1e3, 320).astype(np.float32)
    X32 = ((rng.standard_normal((500, 20)) @ rng.standard_normal((20, 320))).astype(np.float32) * scales)
    X32[:, -1] = X32[:, 0]
    X32[:, -2] = 0.0
    e_nat32, e_py32 = NatRows(X32, None, False).span(), PyRows(X32).span()
    assert len(e_nat32) == len(e_py32)
    assert np.allclose(e_nat32, e_py32, rtol=1e-4, atol=1e-9)
    assert np.array_equal(Fissure(device="cpu").fit(X32).labels_, PyFissure(device="cpu").fit(X32).labels_)


def test_v0140_implicit_ql_singular_no_hang():
    """Rank-deficient repeated-row n <= d matrices must finish quickly with exact NumPy SVD rank."""
    from fissure._native._support import Rows as NatRows

    for seed in range(20):
        rng = np.random.default_rng(91000 + seed)
        n, d, nu = 80, 120, 20
        B = (rng.random((nu, d)) < 0.2).astype(np.float64)
        X = B[rng.integers(0, nu, n)]
        r_nat = len(NatRows(X, None, False).span())
        Xc = X - X.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Xc, compute_uv=False)
        r_svd = int(np.sum(sv > np.finfo(float).eps * min(n, d) * sv[0])) if sv[0] > 0 else 0
        assert r_nat == r_svd


def test_v0140_law_v_native_matches_python_twin():
    """Native C++20 Law V engine must match pure-Python fallback twin in labels and linkage."""
    pytest.importorskip("numba")
    from fissure._core import Fissure as PyFissure

    # Cone pair + 4-group Gaussian + discrete lattice
    g = np.random.default_rng(22103)
    a = g.normal(0.0, 1.0, 400)
    b = g.normal(10.0, 1.0, 400)
    s = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
    t = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
    X_cone = np.vstack([
        np.column_stack((a, g.standard_normal((400, 15)) * s)),
        np.column_stack((b, g.standard_normal((400, 15)) * t)),
    ]).astype(np.float32)

    rng = np.random.default_rng(42)
    X_grp = np.vstack([rng.standard_normal((150, 12)) + i * 5.0 for i in range(4)]).astype(np.float32)

    for X in (X_cone, X_grp):
        mn = Fissure(device="cpu").fit(X)
        mp = PyFissure(device="cpu").fit(X)
        assert np.array_equal(mn.labels_, mp.labels_)
        assert np.allclose(mn.linkage_, mp.linkage_, atol=1e-6, rtol=1e-6)


def test_two_single_sites_have_only_the_resistance_of_their_contact():
    """Two single-site proposals whose RHS cancels (1 - 1 = 0) must not hit curvature error."""
    from scipy import sparse
    from fissure._native import _native

    class _Graph:
        def __init__(self, dense, state):
            table = sparse.csr_matrix(dense)
            self.n, self.v = len(dense), state
            self.ptr = table.indptr.astype(np.int64)
            self.col = table.indices.astype(np.uint16)
            self.w = table.data

    r = np.random.default_rng(11)
    for _ in range(500):
        contact, v = r.uniform(0.1, 1e4), r.uniform(0.4, 2.6, 3)
        w = np.array([[0.0, contact, 0.0], [contact, 0.0, 1e-3], [0.0, 1e-3, 0.0]])
        layout = _native.Arrangement(_Graph(w, v), np.arange(3, dtype=np.int32))
        heat = contact / (0.5 * (v[0] + v[1]))
        residual, conductance, _, mass = layout.pairs([([0], [1])])[0]
        np.testing.assert_allclose((conductance, mass), (heat, 0.5 * contact), rtol=1e-14)
        assert abs(residual) < 1e-14
        assert abs(layout.mouths([[0]], np.array([True, True, False]))[0][0]) < 1e-14


def test_eigenvalues_of_repeated_rows_are_found():
    """21-row repeated-row matrix that hung v0.13.0 implicit_ql must converge with exact eigenvalues."""
    from fissure._native import _native

    kind = [2, 0, 0, 2, 2, 0, 0, 1, 0, 1, 0, 2, 0, 2, 0, 0, 1, 0, 1, 2, 2]
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])[kind]
    values, vectors = _native.eigh(x @ x.T)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(x @ x.T), atol=1e-13)
    np.testing.assert_allclose((vectors * values) @ vectors.T, x @ x.T, atol=1e-13)


def test_v0140_compilerless_pure_python_import(tmp_path):
    """Importing fissure without any compiled shared library must cleanly fall back to Python."""
    pytest.importorskip("numba")
    import os
    import pathlib
    import shutil
    import subprocess
    import sys
    import fissure

    pkg_src = pathlib.Path(fissure.__file__).resolve().parent
    pkg_dst = tmp_path / "fissure"
    shutil.copytree(
        pkg_src,
        pkg_dst,
        ignore=shutil.ignore_patterns("*.so", "*.dylib", "*.pyd", "*.dll", "__pycache__"),
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    env.pop("FISSURE_BACKEND", None)
    out = subprocess.check_output(
        [sys.executable, "-c", "import fissure; print(fissure._BACKEND, fissure.__version__)"],
        env=env,
        text=True,
    ).strip()
    assert out.startswith("python ")


def test_v0140_macos_dylib_ext_loader(monkeypatch, tmp_path):
    """_load() must actually open .dylib on Darwin (not hardcoded .so)."""
    import ctypes
    import os
    import shutil
    from fissure._native import _native

    src_so = next(p for p in _native._HERE.glob("libfissure*"))
    dylib_copy = tmp_path / "libfissure.dylib"
    shutil.copy2(src_so, dylib_copy)

    monkeypatch.delenv("FISSURE_LIBRARY", raising=False)
    monkeypatch.setattr(_native, "_HERE", tmp_path)
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "uname", lambda: type("U", (), {"sysname": "Darwin"})())
    assert _native._ext() == ".dylib"
    lib = _native._load()
    assert isinstance(lib, ctypes.CDLL)
    assert lib._name.endswith("libfissure.dylib")

    monkeypatch.setattr(os, "uname", lambda: type("U", (), {"sysname": "Linux"})())
    assert _native._ext() == ".so"
    monkeypatch.setattr(os, "name", "nt")
    assert _native._ext() == ".dll"

def test_v0140_one_mode_bound_resolves_cones():
    """Khintchine one-mode bound resolves exponential cones that v0.13.0 collapsed."""
    hits = 0
    for sd in range(22100, 22120):
        g = np.random.default_rng(sd)
        a = g.normal(0.0, 1.0, 500)
        b = g.normal(10.0, 1.0, 500)
        s0 = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
        t0 = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
        Xc = np.vstack([
            np.column_stack((a, g.standard_normal((500, 19)) * s0)),
            np.column_stack((b, g.standard_normal((500, 19)) * t0)),
        ]).astype(np.float32)
        if Fissure(device="cpu").fit(Xc).n_clusters_ >= 2:
            hits += 1
    assert hits >= 14, f"Expected >= 14/20 cones resolved, got {hits}/20"
