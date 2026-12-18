"""Compare the thin contrast calculation against explicit feature-space models."""

from __future__ import annotations

import math
from functools import reduce

import numpy as np
import pytest
from scipy.special import expit
from scipy.optimize import minimize_scalar

from fissure._stats import (
    _Background, _Moments, _contrasts, _scale_distance, _scale_field, _shape_moments,
)


def _background(parts, radius, log_noise):
    means = np.stack([x.mean for x in parts])
    counts = [p.count for p in parts]
    d = means.shape[1]
    factors = _contrasts(counts, means)
    scatter = sum(x.scatter for x in parts) + np.eye(d) * radius / d
    rank = scatter.trace() ** 2 / np.sum(scatter**2)
    return _Background(
        radius, rank, np.full(d, 1 / d), log_noise,
        *factors, _scale_field(parts, radius),
    )


@pytest.mark.parametrize("k,d", [(2, 1), (3, 7), (9, 2), (9, 9), (22, 7)])
def test_held_out_displacement_against_dense_inverse(k, d):
    rng = np.random.default_rng(32703 + k + d)
    counts = rng.integers(7, 40, size=k)
    means = rng.normal(size=(k, d))
    means -= np.average(means, axis=0, weights=counts)
    parts = []
    for i in range(k):
        x = rng.normal(size=(counts[i], d))
        x[:, 0] *= 2
        x -= x.mean(axis=0)
        parts.append(_Moments(int(counts[i]), means[i], x.T @ x, (i,)))
    eye = np.eye(d)
    prior = 1.5
    scatter = sum(x.scatter for x in parts) + eye * prior / d
    rank = scatter.trace() ** 2 / np.sum(scatter**2)
    log_noise = -2.3
    background = _background(parts, prior, log_noise)
    # Compare subsets, not just partitions. The unused centres still carry
    # independent information about the covariance and the common scale.
    split = (k + 1) // 2
    a = reduce(_Moments.join, parts[:split])
    b = parts[-1]
    n = a.count + b.count
    mass = a.count * b.count / n
    delta = a.mean - b.mean
    observation = np.sqrt(mass) * delta
    pooled = a.scatter + b.scatter + 2 * prior / d * eye
    total = pooled.trace() / n
    variance = total / rank
    radial = pooled.trace() ** 2 / (d * np.sum(pooled**2))
    other = means.T @ (counts[:, None] * means) - np.outer(observation, observation)
    covariance = (1 - radial) * other / (k - 1)
    precision = np.linalg.inv(eye * variance + covariance)
    visible = variance * precision
    ratio = max(1.0, observation @ precision @ observation / visible.trace())
    gain = (n + 1) * math.log1p((ratio - 1) / (n + 1)) - math.log(ratio)
    information = 0.5 * np.trace(visible @ visible)
    location = radial * information * gain - math.log(math.comb(n, b.count))

    # Explicitly average Fisher information over the symmetric matrix basis.
    effects = []
    for i in range(d):
        for j in range(i + 1):
            direction = np.zeros_like(visible)
            direction[i, j] = direction[j, i] = 1
            effects.append(np.trace(visible @ direction @ visible @ direction) / (direction**2).sum())
    field = np.log([(p.scatter.trace() + prior) / p.count for p in parts])
    centered = field - np.average(field, weights=counts)
    jump = np.average(field[:split], weights=counts[:split]) - field[-1]
    error = 1 + rank + 2 * (k - 2) / rank
    missing = 1 - np.mean(effects) * mass * jump**2 / (centered**2 @ counts + error)
    noise = log_noise + np.log(missing)
    price = expit(-noise) * np.logaddexp(0, location) / mass

    # Evaluate both Gaussian energy covariances in feature space, with
    # no truncation, rank-one update or complementary trace identity.
    tensor = pooled / pooled.trace()
    predicted = eye - visible
    jitter = eye * (prior / rank / np.trace(visible @ visible))
    score = precision @ observation
    crossing = math.exp(-0.5 * score @ jitter @ score)
    assert np.trace(visible @ jitter @ visible) == pytest.approx(prior / rank)

    def integrated(second):
        cross = np.trace(predicted @ tensor @ predicted @ second)
        memory = crossing**2 * cross / np.trace(tensor @ tensor)
        return (1 + memory) / (1 - memory)

    duration = math.log(integrated(tensor) / integrated(eye / d))
    expected = price, missing, noise, duration
    np.testing.assert_allclose(background._innovation(a, b), expected, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(background._innovation(b, a), expected, atol=1e-11, rtol=1e-10)


def test_one_direction_cannot_explain_itself_even_at_extreme_separation():
    scores = []
    for distance in (1.0, 1e2, 1e10, 1e25):
        location = np.array([distance, 0.0])
        scatter = np.diag([20.0, 40.0])
        a = _Moments(30, location, scatter, (0,))
        b = _Moments(30, -location, scatter, (1,))
        model = _background([a, b], 1.0, -np.inf)
        price, missing, _, log_time = model._innovation(a, b)
        assert np.isfinite(price) and missing == 1.0
        assert log_time == pytest.approx(0, abs=1e-15)
        scores.append(price)
    assert np.all(np.diff(scores) > 0)


@pytest.mark.parametrize("offset", [1.0, 1e8, 1e16, 1e30])
def test_near_perfect_covariance_memory_keeps_a_finite_clock(offset):
    # The two queried centres coincide. The other four produce the same
    # prediction of *each* feature, so both response matrices are scalar.
    origin = np.zeros((2, 2))
    means = np.vstack((origin, np.eye(2) * offset, -np.eye(2) * offset))
    residual = np.diag([1.0, 0.0])
    parts = [_Moments(20, x, residual, (i,)) for i, x in enumerate(means)]
    model = _background(parts, 1.0, -np.inf)
    price, missing, _, duration = model._innovation(parts[0], parts[1])
    # a and 1-a are scalar precision and prediction. Compute 1-(1-a)^2
    # as a(2-a): at 1e8 separation the naive subtraction already fails.
    rank = 7.0**2 / (6.5**2 + 0.5**2)
    pair_rank = 4.0**2 / (3.0**2 + 1.0**2)
    reference = 2.0 / (20 * rank)
    anisotropy = 1 - 4.0**2 / (2 * (3.0**2 + 1.0**2))
    observed = 40 * offset**2 * anisotropy / 5
    a = reference / (reference + observed)
    gap = a * (2 - a)
    radial = pair_rank * (1 - a) ** 2 / 2
    expected = math.log((2 - gap) / gap) - math.log((1 + radial) / (1 - radial))
    assert np.isfinite(price) and missing == 1.0
    assert duration == pytest.approx(expected, abs=1e-11)


def test_covariance_path_does_not_depend_on_the_chosen_axes_or_site_ids():
    rng = np.random.default_rng(62071)
    d = 9
    counts = np.array([13, 8, 29, 31, 11])
    means = rng.normal(size=(len(counts), d))
    means -= np.average(means, axis=0, weights=counts)
    factors = rng.normal(size=(len(counts), d, d))

    def compare(axes, ids):
        parts = []
        for i, j in enumerate(ids):
            x = factors[j] @ axes
            parts.append(_Moments(int(counts[j]), means[j] @ axes, x.T @ x, (i,)))
        model = _background(parts, 0.75, -2.0)
        a, b, c = [parts[list(ids).index(i)] for i in range(3)]
        return model._innovation(a.join(b), c)

    base = compare(np.eye(d), np.arange(len(counts)))
    transform, _ = np.linalg.qr(rng.normal(size=(d, d)))
    check = compare(transform, rng.permutation(len(counts)))
    np.testing.assert_allclose(base, check, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("a,b", [(1, 1), (1, 200), (37, 6), (1210, 4023)])
def test_profiled_scale_affinity_matches_a_direct_fit(a, b):
    # Minimize over log(u/v) numerically after maximizing residual
    # likelihood over the common multiplier. This does not use the
    # estimator's quadratic, and includes both directions of imbalance.
    rank = 5.75
    for ratio in (1e-12, 0.2, 1.0, 5.0, 1e10):
        def loss(logratio):
            u = (a * ratio + b * math.exp(logratio)) / (a + b)
            v = u * math.exp(-logratio)
            affinity = math.sqrt(2 * math.sqrt(u * v) / (u + v))
            residual = a * math.log(u / ratio) + b * math.log(v)
            return rank * (0.5 * residual - math.log(affinity))

        observed = math.log(ratio)
        result = minimize_scalar(
            loss, bounds=(observed - 3, observed + 3), method="bounded", options={"xatol": 1e-12}
        )
        value = _scale_distance(ratio, 1.0, a, b, rank)
        assert result.success and value >= 0
        assert value == pytest.approx(result.fun, abs=1e-8)
        assert _scale_distance(1.0, ratio, b, a, rank) == pytest.approx(value)
        assert _scale_distance(1e-22 * ratio, 1e-22, a, b, rank) == pytest.approx(value)
        if ratio == 1.0:
            assert value == 0
        else:
            assert value < loss(observed)


def test_information_about_the_two_scales_accumulates_with_repetition():
    rank = 7.1
    costs = [_scale_distance(4.0, 1.0, 3 * m, 2 * m, rank) for m in (1, 8, 128, 2**32)]
    known = -0.5 * rank * math.log(4.0 / 5.0)
    assert np.all(np.diff(costs) > 0)
    assert costs[-1] == pytest.approx(known, abs=1e-9)
