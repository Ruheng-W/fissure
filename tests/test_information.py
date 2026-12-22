"""Direct computations of the information in a graph step and a site mean."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from fissure import _propose as proposal


def _score(weight, degree, total, side):
    """Enumerate the joint law of the two child addresses and escape."""
    mass = degree.sum()
    pi = degree / mass
    child = np.column_stack((side, ~side)).astype(float)
    prior = pi @ child
    joint = child.T @ weight @ child / mass
    stayed = joint.sum(axis=1)
    r = stayed.sum()
    centered = side - prior[0]
    variance = pi @ (centered**2)
    predicted = 0.0
    if not np.array_equal(weight.sum(axis=1), degree):
        for dist in (stayed, prior - stayed):
            if dist.sum() > 0.0:
                predicted += dist.sum() * (dist[0] / dist.sum() - prior[0])**2
    entropy = -prior @ np.log(prior)
    charge = (1.0 + np.log(total / mass)) * joint[0, 1]
    return predicted + (variance - predicted) * (r * entropy) - charge


def test_best_cut_matches_direct_conditional_information_objective():
    rng = np.random.default_rng(215741)
    for n in (4, 9, 17):
        for index in range(32):
            a = np.exp(rng.normal(size=(n, n)))
            w = a + a.T
            np.fill_diagonal(w, 0.0)
            side = rng.permutation(n) < rng.integers(1, n)
            w[np.not_equal.outer(side, side)] *= rng.uniform()
            outgoing = rng.exponential(size=n) if index % 2 else np.zeros(n)
            degree = w.sum(axis=1) + outgoing
            total = degree.sum() + outgoing.sum()
            order = np.argsort(side, kind="stable")
            graph = sparse.csr_matrix(w)
            for path in (order, order[::-1].copy()):
                score = [0.0]
                for end in range(1, n):
                    left = np.isin(np.arange(n), path[:end])
                    score.append(_score(w, degree, total, left))
                cut = proposal._refine_cut(
                    graph.indptr, graph.indices, graph.data, degree,
                    total, path, w.sum(axis=1),
                )
                np.testing.assert_allclose(score[cut], max(score), rtol=0.0, atol=1e-12)


def test_centered_search_operator_agrees_with_dense_projection(monkeypatch):
    rng = np.random.default_rng(2591)
    weight = rng.uniform(size=(11, 11))
    weight += weight.T
    np.fill_diagonal(weight, 0.0)
    local = weight.sum(axis=1)
    d = local + rng.exponential(size=len(weight))
    root = np.sqrt(d / d.sum())
    proj = np.eye(len(root)) - np.outer(root, root)
    rates = local / d
    r = d @ rates / d.sum()
    gain = root * (rates - r)
    fisher = np.outer(gain, gain) / (r * (1.0 - r))
    laplacian = np.diag(rates) - weight / np.sqrt(np.outer(d, d))
    total = d.sum() + np.sum(d - local)
    address = 1.0 + np.log(total / d.sum())
    relaxed = (1.0 - r * np.log(2.0)) * fisher
    dense = proj @ (laplacian - relaxed / address) @ proj + 2.0 * np.outer(root, root)
    solve = proposal.eigsh
    call_count = [0]

    def verify(op, **kwargs):
        call_count[0] += 1
        basis = np.eye(len(root))
        actual = np.column_stack([op @ col for col in basis])
        np.testing.assert_allclose(actual, dense, atol=1e-13)
        np.testing.assert_allclose(actual @ root, 2.0 * root, atol=1e-13)
        return solve(op, **kwargs)

    monkeypatch.setattr(proposal, "eigsh", verify)
    left, right = proposal._sweep(sparse.csr_matrix(weight), d, total, proposal._refine_cut)
    assert call_count[0] >= 1
    np.testing.assert_array_equal(np.sort(np.r_[left, right]), np.arange(len(d)))
