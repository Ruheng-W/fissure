"""Independent small dense calculations for the sparse heat comparison."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from fissure._stats import _background, _contour_areas, _interface, _voltage


def test_series_resistance_below_precision_of_a_vertex_degree():
    # Two unit resistors and a link too weak to change either diagonal.
    # Current injected at the far ends traverses all three in series.
    for conductance in (1.0, 1e-12, 1e-36, 1e-120):
        graph = np.diag([1.0, conductance, 1.0], k=1)
        graph = csr_matrix(graph + graph.T)
        current = np.array([1.0, 0.0, 0.0, -1.0])
        voltage, excess, scale = _voltage(graph, current, 2)
        assert scale == conductance
        assert excess == pytest.approx(2.0 * conductance, rel=1e-12, abs=0)
        assert current @ voltage == pytest.approx(1 + 2 * conductance)
        areas = _contour_areas(graph.indptr, graph.indices, graph.data, np.arange(4))
        np.testing.assert_array_equal(areas, [1.0, conductance, 1.0])


@pytest.mark.parametrize("count,left", [(5, 1), (12, 5), (31, 28)])
def test_voltage_and_contours_match_grounded_dense_solution(count, left):
    rng = np.random.default_rng(794 + count)
    raw = rng.lognormal(size=(count, count))
    energy = raw + raw.T
    np.fill_diagonal(energy, 0)
    density = rng.lognormal(size=count)
    current = density.copy()
    current[:left] /= density[:left].sum()
    current[left:] /= -density[left:].sum()
    laplace = np.diag(energy.sum(axis=1)) - energy
    u = np.r_[np.linalg.solve(laplace[:-1, :-1], current[:-1]), 0.0]
    resistance = current @ u
    voltage, excess, scale = _voltage(csr_matrix(energy), current, left)
    np.testing.assert_allclose(voltage - voltage[-1], u * scale, atol=2e-8)
    assert 1 + excess == pytest.approx(resistance * scale, rel=1e-10)

    variation = np.sqrt(energy)
    cut = variation[:left, left:].sum()
    mass = density[:left].sum() * density[left:].sum() / density.sum()
    order = np.argsort(u)
    best, total = cut, 0.0
    for j in range(1, count):
        before, after = order[:j], order[j:]
        flow = -current[before].sum()
        level_mass = density[before].sum() * density[after].sum() / density.sum()
        total += (u[order[j]] - u[order[j - 1]]) * flow**2
        if flow:
            area = variation[np.ix_(before, after)].sum()
            best = min(best, area * level_mass / (flow**4 * mass))
    actual = _interface(csr_matrix(variation), voltage, current, density, mass, 1 + excess, cut)
    assert actual == pytest.approx(best * resistance / total, rel=1e-7)


def test_quotient_noise_matches_dense_stationary_contrasts():
    """Live local_model retention and witness matrix match exact dense stationary contrasts."""
    from fissure._graph import graph
    from fissure._propose import contract, propose
    from fissure._support import Rows, quadrature

    rng = np.random.default_rng(580)
    X = np.vstack([
        rng.standard_normal((120, 6)) * 0.5,
        rng.standard_normal((120, 6)) * 0.5 + np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        rng.standard_normal((120, 6)) * 0.5 + np.array([0.0, 4.0, 0.0, 0.0, 0.0, 0.0]),
    ]).astype(np.float32)
    xr = Rows(X)
    sites, owner, count = quadrature(xr, "cpu")
    ev = xr.span()
    w, _, _, _, _ = graph(sites, count, "cpu", len(ev))
    z = propose(w)
    q0 = contract(w, z)
    v0 = np.asarray(q0.sum(axis=1)).ravel()
    _, bg = _background(xr, ev, z, owner, q0, v0, w)
    lm = bg.local_model
    q_mod = contract(w, lm["mod_of_cand"][z]).toarray()
    vol = q_mod.sum(axis=1)
    pi = vol / vol.sum()
    walk = q_mod / vol[:, None]
    centered = np.eye(len(pi)) - pi
    residual = walk @ centered
    expected_ret = np.clip((pi @ residual**2) / np.maximum(pi @ centered**2, np.finfo(float).eps), np.finfo(float).eps, 1.0)
    np.testing.assert_allclose(lm["retained"], expected_ret, rtol=1e-12, atol=1e-12)
    assert lm["m_wit"].shape == (lm["km"], lm["km"])
    assert np.all(lm["m_wit"] >= -1e-15)
