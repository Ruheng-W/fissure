"""Independent small dense calculations for the sparse heat comparison."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from fissure._stats import _contour_areas, _interface, _uncertainty, _voltage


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
    rng = np.random.default_rng(580)
    raw = rng.lognormal(size=(9, 9))
    raw[rng.random(raw.shape) < 0.5] = 0
    q = raw + raw.T
    volume = q.sum(axis=1)
    pi = volume / volume.sum()
    walk = q / volume[:, None]
    centered = np.eye(len(pi)) - pi
    residual = walk @ centered
    retained = (pi @ residual**2) / (pi @ centered**2)
    weights = rng.uniform(size=len(pi))
    observed = (pi[:, None] * walk - np.outer(pi, pi)) / np.sqrt(np.outer(pi, pi))
    eff = weights * retained
    expected_count = eff @ observed**2 @ eff
    log_volume = 0.5 * 4.5 * (pi @ np.log1p(0.75 * (1 - retained) / retained))
    expected = np.log(np.expm1(log_volume)) - expected_count
    assert _uncertainty(csr_matrix(q), volume, 4.5, 0.75, weights) == pytest.approx(expected)
    assert _uncertainty(csr_matrix(q), volume, 4.5, 0, weights) == -np.inf
