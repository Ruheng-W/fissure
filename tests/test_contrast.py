"""Verify Law V merge-law moments, one-mode bound, spread distance, and scale invariance."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fissure._stats import (
    _Moments, _contrasts, _direction, _one_mode, _scale_distance, _scale_field,
    _shape_moments, _spread_distance,
)


def _mk_moments(rows: np.ndarray, idx: int = 0) -> _Moments:
    mean = rows.mean(axis=0)
    diff = rows - mean
    r2 = np.einsum("ij,ij->i", diff, diff)
    return _Moments(len(rows), mean, diff.T @ diff, (idx,), radial=diff.T @ r2)


@pytest.mark.parametrize("k,d", [(2, 1), (3, 7), (9, 2), (9, 9), (22, 7)])
def test_contrasts_and_scale_field_orthonormality(k, d):
    rng = np.random.default_rng(32703 + k + d)
    counts = rng.integers(7, 40, size=k)
    means = rng.normal(size=(k, d))
    means -= np.average(means, axis=0, weights=counts)
    root_counts, directions, power, axes = _contrasts(counts, means)
    assert root_counts.shape == (k,)
    assert directions.shape[0] == k
    if directions.shape[1] > 0:
        np.testing.assert_allclose(directions.T @ directions, np.eye(directions.shape[1]), atol=1e-12)
        np.testing.assert_allclose(directions.T @ root_counts, 0.0, atol=1e-12)
    parts = []
    for i in range(k):
        x = rng.normal(size=(int(counts[i]), d))
        x -= x.mean(axis=0)
        parts.append(_Moments(int(counts[i]), means[i], x.T @ x, (i,)))
    sf = _scale_field(parts, 1.5)
    assert sf.shape == (k,) and np.all(np.isfinite(sf))


def test_one_mode_bound_exact_properties():
    # Identical or unimodal split is never charged (affinity == 1.0)
    assert _one_mode(200, 100, 0.0, 1.0, 1.0) == 1.0
    assert _one_mode(200, 100, 1.0, 1.0, 1.0) == 1.0
    # Well-separated bimodal pair has strictly lower affinity in (0, 1)
    val = _one_mode(200, 100, 36.0, 0.5, 0.5)
    assert math.isfinite(val) and 0.0 < val < 1.0


def test_spread_distance_symmetry_sign_and_scale_invariance():
    rng = np.random.default_rng(902)
    x_l = rng.standard_normal((150, 5))
    x_r = rng.standard_normal((150, 5))
    x_l[:, 0] += 0.5 * np.sum(x_l[:, 1:] ** 2, axis=1)
    m_l, m_r = _mk_moments(x_l, 0), _mk_moments(x_r, 1)
    av, bv = float(m_l.trace() / m_l.count), float(m_r.trace() / m_r.count)
    length, axis = _direction(m_l.mean - m_r.mean)
    along = (m_l.quad(axis), m_r.quad(axis))
    line_fn = lambda: [x_l @ axis, x_r @ axis]
    val = _spread_distance(m_l, m_r, av, bv, along, length, axis, 5.0, line_fn)
    val_swap = _spread_distance(
        m_r, m_l, bv, av, (along[1], along[0]), length, -axis, 5.0,
        lambda: [x_r @ (-axis), x_l @ (-axis)],
    )
    assert math.isfinite(val) and val >= 0.0
    assert abs(val - val_swap) <= 1e-11
    # Scale invariance across 1e-40 .. 1e40
    for sc in (1e-20, 1e20):
        ml_s = _mk_moments(x_l * sc, 0)
        mr_s = _mk_moments(x_r * sc, 1)
        l_s, ax_s = _direction(ml_s.mean - mr_s.mean)
        al_s = (ml_s.quad(ax_s), mr_s.quad(ax_s))
        v_s = _spread_distance(
            ml_s, mr_s, av * sc * sc, bv * sc * sc, al_s, l_s, ax_s, 5.0,
            lambda sc=sc, ax_s=ax_s: [(x_l * sc) @ ax_s, (x_r * sc) @ ax_s],
        )
        assert abs(v_s - val) <= 1e-10


def test_shape_moments_axis_invariance():
    rng = np.random.default_rng(77)
    x = rng.standard_normal((120, 6))
    x[:, 0] *= 3.0
    within = x.T @ x
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    s1, o1 = _shape_moments(within, np.eye(6))
    s2, o2 = _shape_moments(within, q)
    assert abs(o1 - o2) <= 1e-12
    np.testing.assert_allclose(np.linalg.eigvalsh(s1), np.linalg.eigvalsh(s2), rtol=1e-11, atol=1e-12)


def test_v0140_contact_matches_explicit_dense_matrices():
    """Verify innovation, missing-information, and memory match explicit dense matrix inverses."""
    from functools import reduce
    from fissure._stats import _Background

    for seed, k, d in [(0, 6, 8), (1, 9, 12), (2, 12, 16), (3, 7, 10)]:
        r = np.random.default_rng(seed)
        counts = r.integers(max(3, d // 2), 60, size=k)
        means = r.normal(size=(k, d)) * r.uniform(0.2, 3.0)
        means -= np.average(means, axis=0, weights=counts)
        parts, raw = [], []
        for i in range(k):
            x = r.normal(size=(int(counts[i]), d)) * r.uniform(0.5, 2.0)
            x[:, 0] *= 2.0
            x -= x.mean(0)
            raw.append(x + means[i])
            q = (x**2).sum(1)
            parts.append(_Moments(int(counts[i]), means[i], x.T @ x, (i,), radial=x.T @ q))
        prior = 1.5
        eye = np.eye(d)
        W = sum(p.scatter for p in parts) + eye * prior / d
        rank = W.trace() ** 2 / np.sum(W**2)
        spec = np.linalg.eigvalsh(means.T @ (counts[:, None] * means) + W)
        spec = np.maximum(spec, 1e-12)
        spec /= spec.sum()
        lm = dict(
            km=1, pi=np.ones(1), means=np.zeros((1, d)), d=d,
            mod_of_cand=np.zeros(k, int), vol0=np.ones(k), pi0=np.full(k, 1.0 / k),
            diff0=np.zeros(k), var0=np.zeros(k), contr0=np.ones(k),
        )
        order = np.arange(int(counts.sum()))
        start = np.r_[0, np.cumsum(counts)]
        X = np.vstack(raw)

        class _M:
            def blocks(self, o):
                yield X[o]

        bg = _Background(prior, rank, spec, lm, *_contrasts(counts, means), _scale_field(parts, prior), (_M(), order, start))
        s = (k + 1) // 2
        a = reduce(_Moments.join, parts[:s])
        c = parts[-1]
        n = a.count + c.count
        mass = a.count * c.count / n
        delta = a.mean - c.mean
        got = bg.contact(a, c, 0.0, 0.3)

        obs = np.sqrt(mass) * delta
        P = a.scatter + c.scatter + 2.0 * prior / d * eye
        v = P.trace() / n / rank
        sph = P.trace() ** 2 / (d * np.sum(P**2))
        direc = 1.0 - sph
        other = means.T @ (counts[:, None] * means) - np.outer(obs, obs)
        C = direc * other / (k - 1)
        prec = np.linalg.inv(eye * v + C)
        A = v * prec
        ax = delta / np.linalg.norm(delta)
        along = ax @ (a.scatter + c.scatter) @ ax
        iso = 2.0 * prior / d
        lack = max(0.0, 1.0 - (along + iso) / (n * v))
        en = (obs @ prec @ obs - n * lack) / A.trace()
        ex = max(0.0, en - 1.0)
        gain = (n + 1) * math.log1p(ex / (n + 1)) - math.log1p(ex)
        info = 0.5 * np.trace(A @ A)
        innov = np.logaddexp(0.0, info * sph * gain - math.log(math.comb(n, c.count))) / mass
        f = np.log([(p.scatter.trace() + prior) / p.count for p in parts])
        fc = f - np.average(f, weights=counts)
        cs = np.average(f[:s], weights=counts[:s]) - f[-1]
        ff = (fc**2) @ counts
        miss = 1.0 - mass * cs**2 / (ff + 1.0 + rank)
        Tn = P / P.trace()
        H = eye - A
        jit = prior / rank / np.trace(A @ A)
        L = prec @ obs
        ph = math.exp(-0.5 * jit * (L @ L))
        cross = np.trace(H @ Tn @ H @ Tn) / np.trace(Tn @ Tn)
        m_val = ph**2 * cross
        mem = math.log((1.0 + m_val) / (1.0 - m_val))
        for val, ref in [(got.innovation, innov), (got.missing, miss), (got.memory, mem)]:
            assert abs(val - ref) / max(1e-12, abs(ref), 1e-6) < 1e-10
