"""Contracts for fitting a measure, ranking neighbours and freezing a reference."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from fissure import Fissure, tl
from fissure import _support as support
from fissure._knn import compute_knn, query_knn, resolve_device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exact_neighbour_order_on_ties_and_near_cancellation(device):
    if device == "cuda" and resolve_device() != "cuda":
        pytest.skip("No CUDA device")
    rng = np.random.default_rng(902)
    # Direct differences are integral; a dot product loses the low bits.
    # Include duplicates across tile boundaries as well as entire tie shells.
    x = 2.0**32 + rng.integers(-3, 4, size=(271, 4)).astype(float)
    x[1::3] = x[0]
    query = np.stack([x[0], x[-1], np.full(4, 2.0**32)])
    for k in (1, 7, len(x) - 1):
        for points, exclude in [(query, False), (x, True)]:
            d2 = ((points[:, None, :] - x) ** 2).sum(axis=2)
            if exclude:
                np.fill_diagonal(d2, np.inf)
                ids, distances = compute_knn(x, k, device=device)
            else:
                ids, distances = query_knn(x, points, k, device=device)
            expected = np.argsort(d2, kind="stable", axis=1)[:, :k]
            np.testing.assert_array_equal(ids, expected)
            np.testing.assert_array_equal(distances, np.sqrt(np.take_along_axis(d2, expected, axis=1)))


@pytest.mark.parametrize("dimension", [1, 4, 17])
def test_reusable_voronoi_matches_direct_search_on_box_boundaries(dimension):
    from fissure._knn import voronoi

    rng = np.random.default_rng(99371)
    # The last box is partial. Force exact cross-box ties and translations
    # that would erase the differences in a subtraction of squared norms.
    sites = 2.0**40 + rng.integers(-9, 10, size=(513, dimension)).astype(float)
    sites[1::5] = sites[0]
    midpoints = 0.5 * (sites[1::2] + sites[2::2])
    queries = np.vstack((sites, midpoints))[::-1]
    distance = np.zeros((len(queries), len(sites)))
    for j in range(dimension):
        distance += (queries[:, j, None] - sites[:, j]) ** 2
    expected = distance.argmin(axis=1)
    nearest = voronoi(sites, "cpu")
    for part in (slice(None), slice(None, 0), slice(None, 13), slice(105, 701, 2)):
        np.testing.assert_array_equal(nearest(queries[part]), expected[part])


@pytest.mark.parametrize("sparse_input", [False, True])
def test_packed_quadrature_conserves_every_observation(monkeypatch, sparse_input):
    # Simulate a small address space: full support, one extra atom, then
    # duplicates and more than twice as many distinct atoms as seats.
    monkeypatch.setattr(support, "CAPACITY", 64)
    rng = np.random.default_rng(4451)
    for size in (63, 64, 65, 137):
        raw = rng.normal(size=(size, 4))
        matrix = np.repeat(raw, rng.integers(1, 6, size=size), axis=0)
        order = rng.permutation(len(matrix))
        fits = []
        for perm in [np.arange(len(matrix)), order]:
            data = matrix[perm]
            rows = support.Rows(sparse.csr_matrix(data) if sparse_input else data)
            sites, owners, counts = support.quadrature(rows, "cpu")
            assert len(sites) == min(size, 64)
            assert np.all(counts > 0)
            np.testing.assert_array_equal(np.bincount(owners), counts)
            normalized = (data - rows.origin) / rows.unit - rows.mean
            expected = np.zeros_like(sites)
            np.add.at(expected, owners, normalized)
            np.testing.assert_allclose(sites, expected / counts[:, None], atol=1e-14)
            fits.append((sites, owners[np.argsort(perm)], counts))
        for left, right in zip(*fits):
            np.testing.assert_array_equal(left, right)


def test_extreme_units_permutation_and_duplicate_transfer():
    rng = np.random.default_rng(3393)
    x = rng.normal(size=(320, 6))
    x[160:] += 8
    x = np.repeat(x, rng.integers(1, 6, len(x)), axis=0)
    expected = Fissure("cpu").fit(x)
    assert expected.n_clusters_ == 2
    perm = rng.permutation(len(x))
    for exponent in (-700, 0, 700):
        y = sparse.csr_matrix(np.ldexp(x[perm], exponent))
        model = Fissure("cpu").fit(y)
        np.testing.assert_array_equal(model.labels_, expected.labels_[perm])
        np.testing.assert_array_equal(model.linkage_, expected.linkage_)
        p, novelty = model.predict_proba(y)
        np.testing.assert_array_equal(p, np.eye(2)[model.labels_])
        assert np.all(np.isfinite(novelty))
        np.testing.assert_array_equal(model.predict(y, n_clusters=1), model.cut(1))
        assert model.predict(y[:0]).shape == (0,)
        assert model.predict_proba(y[:0])[0].shape == (0, 2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1j])
def test_unrepresentable_values_do_not_replace_a_fitted_reference(bad):
    model = Fissure("cpu").fit(np.arange(24.0).reshape(-1, 2))
    before = model.predict([[2, 3]])
    invalid = np.array([[0.0, bad]])
    with pytest.raises(ValueError):
        model.fit(invalid)
    with pytest.raises(ValueError):
        model.predict(invalid)
    np.testing.assert_array_equal(model.predict([[2, 3]]), before)


@pytest.mark.parametrize("source", [{"use_rep": "X"}, {"use_rep": "latent", "n_pcs": 3}, {"layer": "counts"}])
def test_saved_reference_fixes_query_coordinates(tmp_path, source):
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(4821)
    latent = rng.normal(size=(720, 6))
    latent[360:, :3] += 10
    latent[:, 3:] *= 1000
    x = rng.normal(size=(len(latent), 3))
    x[::2] += 10
    counts = np.roll(x, 1, axis=0)
    ref = ad.AnnData(sparse.csr_matrix(x))
    ref.layers["counts"] = counts
    ref.obsm["latent"] = latent
    ref.obsm["X_pca"] = rng.normal(size=(len(x), 3))
    ref.uns["neighbors"] = {"params": source.copy()}
    fitted = tl.fissure(ref, device="cpu", copy=True)
    assert "fissure" not in ref.uns
    matrix = counts if "layer" in source else x if source["use_rep"] == "X" else latent[:, :3]
    expected = Fissure("cpu").fit(matrix)
    assert expected.n_clusters_ == 2
    np.testing.assert_array_equal(fitted.obs["fissure"].astype(int).to_numpy(), expected.labels_)
    del fitted.obs["fissure"]
    path = tmp_path / "reference.h5ad"
    fitted.write_h5ad(path)
    restored = ad.read_h5ad(path)
    # Neighbour metadata on the query is deliberately incompatible.
    ref.uns["neighbors"] = {"params": {"use_rep": "X_pca"}}
    out = tl.predict(ref, restored, device="cpu", copy=True)
    p, novelty = expected.predict_proba(matrix)
    np.testing.assert_array_equal(out.obs["fissure"].astype(int).to_numpy(), p.argmax(1))
    np.testing.assert_allclose(out.obs["fissure_novelty"], novelty)
    np.testing.assert_allclose(out.obs["fissure_confidence"], p.max(1))
    assert "fissure" not in ref.obs
