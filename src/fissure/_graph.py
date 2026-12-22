"""Canonical empirical support, neighbourhood measure, and diffusion geometry."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import get_num_threads, njit

from ._scope import contacts, resolution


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


def _contacts(x, device, dimension, spread=None):
    """Run biconnected pilot scope and k-NN search (GPU-capable stage)."""
    return contacts(x, device, dimension, _width, spread=spread)


def _build_graph(x, count, idx, dist, width, population, inverse, state, frozen, return_state=False):
    """Assemble reversible contact measure W, energy E, variation T, frozen radii and clock."""
    n, k = idx.shape
    rows = np.arange(n)
    sizes = np.ceil(width).astype(np.int64)
    d2 = dist * dist
    cap = resolution(x, count, idx[:, 0], d2[:, 0], width, population, inverse, state)
    excess = d2 - d2[:, :1]
    # Exact median within each sorted prefix, not the padded rectangle.
    middle = 0.5 * (excess[rows, (sizes - 1) // 2] + excess[rows, sizes // 2])
    scale = np.minimum(middle, cap)[:, None]
    ratio = np.divide(excess, scale, out=np.where(excess == 0.0, 0.0, np.inf), where=scale > 0)
    kernel = np.exp(-0.5 * ratio)
    inactive = np.arange(k)[None, :] >= sizes[:, None]
    kernel[inactive] = 0.0
    shared = _shared(idx, kernel)
    shared[inactive] = 0.0
    directed = sp.csr_matrix((shared.ravel(), idx.ravel(), np.arange(n + 1) * k), shape=(n, n))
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
    if return_state:
        return w, energy, variation, frozen, clock, state
    return w, energy, variation, frozen, clock


def graph(x, count, device, dimension, return_state=False, spread=None):
    """Return the reversible contact measure W, energy E, variation T, frozen radii, clock and pilot state."""
    idx, dist, width, population, inverse, state, frozen = _contacts(x, device, dimension, spread=spread)
    return _build_graph(
        x, count, idx, dist, width, population, inverse, state, frozen, return_state=return_state
    )


def shell(dist):
    """Frozen local scale for prediction; it plays no role in selecting groups."""
    rho = dist[:, 0]
    shell2 = np.median((dist - rho[:, None]) * (dist + rho[:, None]), axis=1)
    # At an exact point mass, use one unit of floating point resolution.
    eps = np.finfo(np.float64).eps
    return rho.copy(), np.maximum(shell2, eps * (rho**2 + eps))
