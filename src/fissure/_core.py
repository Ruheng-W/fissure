"""Public FISSURE estimator and its frozen label-transfer reference."""

from __future__ import annotations

import heapq
import math
import operator
from typing import Optional, Tuple

import numpy as np
from numba import njit
from scipy import sparse

from ._graph import graph, shell
from ._support import Rows, _read, quadrature, tiles
from ._knn import query_knn, resolve_device
from ._propose import contract, propose
from ._stats import coarsen


def _contact_order(w, z):
    """Greedy normalized contacts, without a dense leaf-by-leaf array.

    Until its numerator changes, each contact can only get weaker as its
    endpoints absorb more mass. The heap stores these upper bounds; only
    a changed numerator needs an immediate insertion. Discard obsolete
    pairs and refresh loose bounds on removal.
    """
    a = contract(w, z)
    volume = np.asarray(a.sum(axis=1)).ravel()
    links = [dict() for _ in volume]
    triples = a.tocoo()
    for i, j, v in zip(triples.row, triples.col, triples.data):
        if i != j and v > 0.0:
            links[i][j] = v

    def entry(i, j, v):
        return -v / math.sqrt(volume[i] * volume[j]), min(i, j), max(i, j), v

    def rebuild():
        heap = [entry(i, j, v) for i, row in enumerate(links) for j, v in row.items() if i < j]
        heapq.heapify(heap)
        return heap

    heap = rebuild()
    capacity = len(heap)
    while heap:
        bound, i, j, value = heapq.heappop(heap)
        if links[i].get(j) != value:
            continue
        current = entry(i, j, value)
        if current[0] > bound:
            heapq.heappush(heap, current)
            continue
        yield i, j
        volume[i] += volume[j]
        del links[i][j]
        del links[j][i]
        for h, extra in links[j].items():
            del links[h][j]
            cut = links[i].get(h, 0.0) + extra
            links[i][h] = links[h][i] = cut
            heapq.heappush(heap, entry(i, h, cut))
        links[j].clear()
        # Never let stale entries exceed the original graph storage.
        if len(heap) > capacity:
            heap = rebuild()


@njit(cache=True, nogil=True)
def _ward(mass, centres):
    """Nearest-neighbour chains for weighted Ward linkage between components.

    Ward increases are reducible: merging reciprocal nearest neighbours
    cannot create a smaller increase. Record these merges and order them
    by variance increase before returning. Ties favour the preceding link,
    so every chain ends in a mutual pair. O(k² d) time, O(k) extra space.
    """
    k = len(mass)
    height = np.empty(k - 1)
    last = np.zeros(k)
    joins = np.empty((k - 1, 2), np.int64)
    chain = np.empty(k, np.int64)
    length = 0
    for step in range(k - 1):
        if not length:
            chain[0] = 0  # the smaller index always survives
            length = 1
        while True:
            i = chain[length - 1]
            previous = chain[length - 2] if length > 1 else -1
            best, j = np.inf, -1
            for other in range(k):
                if other == i or not mass[other]:
                    continue
                squared = 0.0
                for t in range(centres.shape[1]):
                    dx = centres[i, t] - centres[other, t]
                    squared += dx * dx
                cost = squared / (1.0 / mass[i] + 1.0 / mass[other])
                if cost < best or (cost == best and other == previous):
                    best, j = cost, other
            if j == previous:
                break
            chain[length] = j
            length += 1
        length -= 2
        if i > j:
            i, j = j, i
        joins[step, 0], joins[step, 1] = i, j
        # A pair cannot be joined before either of its children. Enforce
        # the Ward monotonicity identity even at a round-off tie.
        last[i] = max(best, last[i], last[j])
        height[step] = last[i]
        mass[i] += mass[j]
        centres[i] += (centres[j] - centres[i]) * (mass[j] / mass[i])
        mass[j] = 0
    return joins, height


def _hierarchy(w, z, sites, count):
    """Join reported leaves by normalized contact, then by Ward.

    Heights encode the resulting order, not p-values. The hierarchy cannot
    feed back into either the inferred leaf count or their membership.
    """
    k = int(z.max()) + 1
    mass = np.bincount(z, weights=count)
    sums = np.zeros((k, sites.shape[1]))
    np.add.at(sums, z, sites * count[:, None])
    centres = sums / mass[:, None]
    order = np.lexsort(tuple(centres.T[::-1]))
    z = np.argsort(order).astype(np.int32)[z]
    mass, centres = mass[order], centres[order]
    tree = np.empty((k - 1, 4))
    nodes = np.arange(k)
    leaves = np.ones(k, dtype=np.int64)
    step = 0

    def link(i, j):
        nonlocal step
        leaves[i] += leaves[j]
        tree[step] = nodes[i], nodes[j], step + 1, leaves[i]
        nodes[i] = step + k
        step += 1

    for i, j in _contact_order(w, z):
        link(i, j)
        mass[i] += mass[j]
        centres[i] += (centres[j] - centres[i]) * (mass[j] / mass[i])
        mass[j] = 0
    active = np.flatnonzero(mass)
    if len(active) > 1:
        pairs, increase = _ward(mass[active], centres[active])
        for i, j in pairs[np.argsort(increase, kind="stable")]:
            link(active[i], active[j])
    return z, tree


class Fissure:
    """Infer connected populations and a hierarchy without a resolution knob.

    ``device`` may be ``"cpu"``, ``"cuda"`` or ``"auto"``. CUDA accelerates
    Euclidean neighbour searches; the graph and its decisions are shared.
    All observations participate in fitting. Beyond the packed graph capacity
    (65,536 sites) the graph is a deterministic Voronoi approximation.
    """

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self.labels_ = None
        self.n_clusters_ = 0
        self.linkage_ = None
        self.stats_ = {}
        self._X_ref = None
        self._labels_ref = None
        self._rho_ref = None
        self._tau2_ref = None
        self._counts_ref = None
        self._k_ref = 0
        self._origin_ = None
        self._scale_ = 1.0
        self._mean_ = None
        self._device_resolved_ = "cpu"
        self._is_megascale = False

    def fit(self, X: np.ndarray) -> "Fissure":
        """Fit on a finite, non-empty observations-by-features matrix."""
        array = X.tocsr() if sparse.issparse(X) else np.asarray(X)
        if array.ndim != 2 or not all(array.shape):
            raise ValueError(f"X must be a non-empty 2D array, got shape {array.shape}.")
        dev = resolve_device(self.device)
        x = Rows(array)
        sites, owner, count = quadrature(x, dev)
        if len(sites) == 1:
            # The entire empirical support is one point. No interface exists.
            z = np.zeros(len(sites), dtype=np.int32)
            tree = np.empty((0, 4))
            rho, tau = np.zeros(len(z)), np.ones(len(z))
            width, comparisons, candidates = 0, 0, 1
        else:
            eigenvalues = x.span()
            w, energy, variation, dist, clock = graph(sites, count, dev, len(eigenvalues))
            width = dist.shape[1]
            rho, tau = shell(dist)
            z = propose(w)
            candidates = int(z.max()) + 1
            z, comparisons = coarsen(x, eigenvalues, owner, z, w, energy, variation, clock)
            z, tree = _hierarchy(w, z, sites, count)
            del w, energy, variation, dist

        origin, unit, mean = x.origin, x.unit, x.mean
        del x
        labels = np.empty(len(owner), dtype=np.int32)
        for slot in tiles(len(owner), 1):
            labels[slot] = z[owner[slot]]
        self.labels_ = labels
        self.n_clusters_ = int(z.max()) + 1
        self.linkage_ = tree
        self.stats_ = {
            "K": self.n_clusters_,
            "n_observations": len(owner),
            "n_graph_sites": len(sites),
            "n_candidates": candidates,
            "n_merges_tested": comparisons,
            "n_certified_splits": self.n_clusters_ - 1,
        }
        self._origin_, self._scale_, self._mean_ = origin, unit, mean
        self._device_resolved_ = dev
        self._is_megascale = len(sites) < len(owner)
        self._X_ref = sites
        self._labels_ref, self._counts_ref = z, count
        self._rho_ref, self._tau2_ref = rho, tau
        self._k_ref = width
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return leaf IDs in the input row order."""
        return self.fit(X).labels_

    def _leaf_to_coarse_map(self, n_clusters: int) -> np.ndarray:
        requested = operator.index(n_clusters)
        if requested < 1:
            raise ValueError("n_clusters must be >= 1.")
        k = self.n_clusters_
        # Every child precedes its parent. Visit parents in reverse order
        # to map the original leaves without rescanning them at every join.
        joins = self.linkage_[:max(0, k - requested), :2].astype(np.intp)
        ids = np.arange(k + len(joins), dtype=np.int32)
        for i in reversed(range(len(joins))):
            ids[joins[i]] = ids[k + i]
        return np.unique(ids[:k], return_inverse=True)[1].astype(np.int32)

    def cut(self, n_clusters: int) -> np.ndarray:
        """Return exactly n_clusters groups, up to the inferred leaf count."""
        if self.labels_ is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        return self._leaf_to_coarse_map(n_clusters)[self.labels_]

    def _transform(self, x):
        # Reject an unrepresentable distance before ranking; overflowing
        # all squared distances would silently turn every site into a tie.
        with np.errstate(over="ignore"):
            q = (x - self._origin_) / self._scale_ - self._mean_
        if not np.isfinite(q).all():
            raise ValueError("X_new is outside the numerical range of this reference.")
        return q

    def _vote(self, x):
        """Shepard interpolation of closed-neighbourhood affinities."""
        # Squared distances, accumulated over all features and relative
        # to the narrowest reference shell, must fit in binary64. This is
        # a representability check; no distance or novelty is clipped.
        bound = math.sqrt(np.finfo(float).max / x.shape[1] / max(1, self._k_ref))
        bound *= min(1.0, math.sqrt(self._tau2_ref.min()))
        if np.max(np.abs(x)) >= bound - np.max(np.abs(self._X_ref)):
            raise ValueError("X_new is outside the numerical range of this reference.")
        if not self._k_ref:
            distance = np.linalg.norm(x - self._X_ref[0], axis=1)
            return np.ones((len(x), 1), np.float32), distance
        ids, dist = query_knn(self._X_ref, x, self._k_ref, self._device_resolved_)
        rho, width = shell(dist)
        d2 = dist * dist
        floor2 = self._rho_ref[ids] ** 2
        shell2 = self._tau2_ref[ids]
        local = (d2 - rho[:, None]**2) / width[:, None]
        reference = np.maximum(0.0, d2 - floor2) / shell2
        score = np.log(self._counts_ref[ids]) - 0.5 * (local + reference)
        # Multiply d^-2 by the common factor rho^2 before normalizing.
        # At contact this is 1 on the exact matches and 0 elsewhere.
        ratio = np.divide(rho[:, None], dist, out=np.ones_like(dist), where=dist > 0)
        weight = np.exp(score - score.max(axis=1, keepdims=True)) * ratio**2
        probs = np.zeros((len(x), self.n_clusters_))
        np.add.at(probs, (np.arange(len(x))[:, None], self._labels_ref[ids]), weight)
        probs /= probs.sum(axis=1, keepdims=True)
        # Ratio of total query energy to the neighbours' reference energy.
        novelty = np.sqrt(d2.sum(axis=1) / (floor2 + shell2).sum(axis=1))
        return probs.astype(np.float32), novelty

    def _transfer(self, X_new, *, probabilities):
        if self._X_ref is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        array = X_new.tocsr() if sparse.issparse(X_new) else np.asarray(X_new)
        d = self._X_ref.shape[1]
        if array.ndim != 2 or array.shape[1] != d:
            raise ValueError(f"X_new must have shape (Nq, {d}), got {array.shape}.")
        n = array.shape[0]
        if probabilities:
            pred = np.empty((n, self.n_clusters_), dtype=np.float32)
            conf = None
        else:
            pred = np.empty(n, dtype=np.int32)
            conf = np.empty(n, dtype=np.float32)
        novelty = np.empty(n, dtype=np.float64)
        for slot in tiles(n, d + self.n_clusters_ + self._k_ref):
            raw = _read(array, slot)
            if not np.isfinite(raw).all():
                raise ValueError("X_new contains NaN or infinite values.")
            vote, novelty[slot] = self._vote(self._transform(raw))
            if probabilities:
                pred[slot] = vote
            else:
                pred[slot] = vote.argmax(axis=1)
                conf[slot] = vote.max(axis=1)
        return pred, conf, novelty

    def predict_proba(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return normalized leaf votes and relative distance, without refitting."""
        probs, _, novelty = self._transfer(X_new, probabilities=True)
        return probs, novelty

    def predict(self, X_new: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """Transfer labels, optionally mapped to the same IDs as ``cut(k)``."""
        labels, _, _ = self._transfer(X_new, probabilities=False)
        if n_clusters is not None:
            labels = self._leaf_to_coarse_map(n_clusters)[labels]
        return labels


def fissure(X: np.ndarray, device: str = "auto") -> np.ndarray:
    """Fit FISSURE and return flat cluster labels."""
    return Fissure(device=device).fit_predict(X)
