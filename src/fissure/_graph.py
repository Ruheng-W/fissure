"""Canonical empirical support, neighbourhood measure, and diffusion geometry."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import get_num_threads, njit

from ._knn import INDEX_TYPE, compute_knn


def _width(dist, pilot, dimension):
    """Balance relative sampling error k0/k with first-order boundary bias.

    Conditional on a uniform ball, mean log(R/r) estimates 1/d. Restrict d
    to [1, affine rank]. Estimate the local dilation beyond ambient using
    the fraction of the support not already covered by this pilot: an
    exhaustive neighbourhood observes the whole affine cloud, not a local
    tangent. This also defines the two-site graph, where no interior radius
    exists. The real-valued target is rounded up only for storage.
    """
    n = len(dist)
    inside = dist[:, :pilot - 1]
    ambient = 1.0 / dimension
    local = np.log(dist[:, pilot - 1:pilot] / inside).mean() if inside.size else ambient
    local = np.clip(local, ambient, 1.0)
    covered = pilot / (n - 1)
    inverse = covered * ambient + (1.0 - covered) * local
    pilot_mass = 2.0 * math.log(n)
    k = pilot_mass * (n / pilot_mass) ** (inverse / (1.0 + inverse))
    return min(n - 1, k), inverse


def _neighbours(x, device, dimension):
    n = len(x)
    pilot = min(n - 1, int(math.ceil(2 * math.log(n))))
    # Overfetch a prefix to avoid a second exhaustive search in most cases.
    # This is only an allocation estimate: the actual k is always honoured.
    capacity = min(n - 1, int(math.ceil(pilot * math.sqrt(pilot))))
    idx, dist = compute_knn(x, capacity, device)
    width, inverse = _width(dist, pilot, dimension)
    k = int(math.ceil(width))
    if k > capacity:
        idx, dist = compute_knn(x, k, device)
    return np.ascontiguousarray(idx[:, :k], dtype=INDEX_TYPE), dist[:, :k].copy(), width, inverse


def _resolution(x, count, first, radius2, width, inverse):
    """RMS change of squared distance resolvable by one occupied step.

    Let M be the midpoint of two independent empirical points. Conditional
    on the nearest displacement delta, the change in squared distance to M
    is the change in squared radius minus 2 delta' M. Integrate M exactly;
    its covariance is half the empirical covariance. A power-law ball of
    dimension d has E[R_min^2] = Gamma(1+2/d) Gamma(n) / Gamma(n+2/d)
    for n-1 draws. Extrapolate by this factor only on the unobserved share
    of the support; within the measured ball use the observed step itself.
    """
    n = len(x)
    p = count / count.sum()
    displacement = x - x[first]
    norm2 = np.einsum("ij,ij->i", x, x)
    change = norm2 - norm2[first]
    # Sum_ij p_i p_j <x_i, delta_j>². Contract the smaller pair of
    # axes, rather than allocating d-by-d matrices for a short wide table.
    if x.shape[1] > n:
        dots = x @ displacement.T
        cross = p @ ((dots * dots) @ p)
    else:
        covariance = (x.T * p) @ x
        steps = (displacement.T * p) @ displacement
        cross = np.sum(covariance * steps)
    spread = p @ (change * change) + 2.0 * cross
    exponent = 2.0 * inverse
    gain = math.exp(math.lgamma(n + exponent) - math.lgamma(n) - math.lgamma(1 + exponent))
    covered = width / (n - 1)
    observed = p @ (radius2 * radius2)
    return math.sqrt(covered * observed + (1.0 - covered) * gain * max(0.0, spread))


@njit(cache=True, nogil=True)
def _shared_block(idx, kernel, values, start, stop):
    """Dot products of the overlapping closed, directed neighbourhoods.

    Only materialize entries on the kNN union. A dense Gram matrix would
    cost n² memory. The mark vector is reset after every row.
    """
    n, k = idx.shape
    mark = np.zeros(n)
    for i in range(start, stop):
        mark[i] = 1.0
        for t in range(k):
            mark[idx[i, t]] = kernel[i, t]
        for t in range(k):
            j = idx[i, t]
            value = mark[j]
            for h in range(k):
                value += kernel[j, h] * mark[idx[j, h]]
            values[i, t] = value
        mark[i] = 0.0
        for t in range(k):
            mark[idx[i, t]] = 0.0


def _shared(idx, kernel):
    n, k = idx.shape
    values = np.empty_like(kernel)
    # Rows are independent. Keep each thread's scatter table private and
    # preserve the same arithmetic order regardless of thread count.
    jobs = min(get_num_threads(), math.ceil(n * k**2 / 2**20))
    block = math.ceil(n / jobs)
    if jobs == 1:
        _shared_block(idx, kernel, values, 0, n)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for f in [pool.submit(_shared_block, idx, kernel, values, j, min(n, j + block))
                      for j in range(0, n, block)]:
                f.result()
    return values


@njit(cache=True, nogil=True)
def _jumps(x, ip, ids, weights, count):
    n = len(x)
    variance = np.zeros(n)
    elapsed = 0.0
    biased = 0.0
    for i in range(n):
        degree = 0.0
        fourth = 0.0
        for p in range(ip[i], ip[i + 1]):
            j = ids[p]
            weights[p] *= 0.5 * (count[i] + count[j])
            d2 = 0.0
            for h in range(x.shape[1]):
                dx = x[i, h] - x[j, h]
                d2 += dx * dx
            degree += weights[p]
            variance[i] += weights[p] * d2
            fourth += weights[p] * d2 * d2
        elapsed += variance[i]
        variance[i] /= degree
        if variance[i] > 0.0:
            biased += fourth / variance[i]
    # In a clock that advances by squared displacement, an observed jump
    # is length-biased by d². Its mean duration relative to the local
    # mean is E[d⁴ / V_i] / E[d²], V_i = E[d² | i]. Coincident sites
    # contribute no time to either expectation.
    return variance, biased / elapsed if elapsed else 1.0


def graph(x, count, device, dimension):
    """Return the reversible contact measure W, energy E, variation T, radii and clock."""
    idx, dist, width, inverse = _neighbours(x, device, dimension)
    n, k = idx.shape
    d2 = dist * dist
    resolution = _resolution(x, count, idx[:, 0], d2[:, 0], width, inverse)
    excess = d2 - d2[:, :1]
    scale = np.minimum(np.median(excess, axis=1, keepdims=True), resolution)
    # The zero-temperature limit keeps all tied minima and nothing else.
    ratio = np.divide(excess, scale, out=np.where(excess == 0.0, 0.0, np.inf), where=scale > 0)
    kernel = np.exp(-0.5 * ratio)
    directed = sp.csr_matrix(
        (_shared(idx, kernel).ravel(), idx.ravel(), np.arange(n + 1) * k), shape=(n, n)
    )
    w = directed.maximum(directed.T).tocsr()
    w.eliminate_zeros()
    w.sort_indices()
    v, clock = _jumps(x, w.indptr, w.indices, w.data, count)
    # A coincident-only neighbourhood carries no length information. Give it
    # the empirical unit of squared length; changing units cancels in c² tau.
    positive = v > 0
    if positive.any():
        v /= v[positive].mean()
    v[~positive] = 1.0
    squared = 0.5 * (np.repeat(v, np.diff(w.indptr)) + v[w.indices])
    energy = sp.csr_matrix((w.data / squared, w.indices, w.indptr), shape=w.shape)
    variation = sp.csr_matrix((w.data / np.sqrt(squared), w.indices, w.indptr), shape=w.shape)
    return w, energy, variation, dist, clock


def shell(dist):
    """Frozen local scale for prediction; it plays no role in selecting groups."""
    rho = dist[:, 0]
    shell2 = np.median((dist - rho[:, None]) * (dist + rho[:, None]), axis=1)
    # At an exact point mass, use one unit of floating point resolution.
    eps = np.finfo(np.float64).eps
    return rho.copy(), np.maximum(shell2, eps * (rho**2 + eps))
