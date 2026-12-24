"""An indexed empirical measure over the caller's own matrix."""

from __future__ import annotations

import math
from ctypes import byref

import numpy as np

from . import _native

# Packed site ids address the whole quadrature mesh.
INDEX_TYPE = np.uint16
CAPACITY = int(np.iinfo(INDEX_TYPE).max) + 1
_TILE = 32 * 1024**2
_HELD = 2 * _TILE  # scatter matrices kept at once


def tiles(n, d, budget=_TILE):
    width = max(1, budget // (8 * d))
    for start in range(0, n, width):
        yield slice(start, min(n, start + width))


def _exact_mean(digits, n):
    """Column means from sums of signed digits of weight 2^-30, 2^-60, ...; rounded once."""
    last = digits.shape[1] - 1
    return np.array([sum(v << 30 * (last - q) for q, v in enumerate(row)) / (n << 30 * (last + 1)) for row in digits.tolist()])


class Rows:
    """Location, unit and canonical order shared by all reductions.

    The matrix stays where the caller keeps it; ``index`` selects the rows of
    one component. Every kernel normalizes the rows it reads as it reads them.
    """

    def __init__(self, raw, index=None, device=False):
        if np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError("Expected a real-valued matrix.")
        self.source = source = _native.Source(raw, index, device=device)
        self.shape = n, d = source.n, source.d
        low, high, finite = np.empty(d), np.empty(d), np.zeros(1, np.int32)
        _native.call("fissure_extent", source.ref, low, high, finite)
        if not finite[0]:
            raise ValueError("X contains NaN or infinite values.")
        origin = 0.5 * low + 0.5 * high
        unit = float(np.maximum(origin - low, high - origin).max()) or 1.0
        source.relocate(origin, unit, np.zeros(d))
        digits = np.empty((d, 4), np.int64)
        _native.call("fissure_totals", source.ref, digits)
        source.relocate(origin, unit, _exact_mean(digits, n))
        self.order = np.empty(n, np.uint32)
        repeated = np.empty(n, np.uint8)
        _native.call("fissure_order", source.ref, self.order, repeated)
        self.starts = np.flatnonzero(repeated == 0) if repeated.any() else None
        self.measure = _native.Measure(source, self.order)
        self.dimension = d
        self._held = {}

    def __len__(self):
        return self.shape[0]

    def span(self):
        """Squared singular values of all non-null directions, ascending."""
        n, d = self.shape
        room = min(n, d)
        values, axes = np.empty(room), np.empty(d * room)
        rank = _native.count("fissure_span", self.source.ref, self.order, n, values, axes)
        if rank < d:
            # Go on in the coordinates that vary. Their table is kept when it is
            # small beside the rows themselves; otherwise rows are turned as read.
            self.dimension = rank
            self.measure = _native.Measure(self.source, self.order, axes[: d * rank].reshape(d, rank).copy())
            if 8 * n * rank <= max(_TILE, n * d * (2 if self.source.narrow else 4)):
                table = np.empty((n, rank))
                self._call("fissure_read", table)
                self.measure = _native.Measure(_native.Source(table))
        return values[:rank]

    def _call(self, name, *args):
        """A kernel over the rows in canonical order, on the measured directions."""
        _native.call(name, byref(self.measure), *args)

    def _blocks(self, blocks):
        """Blocks as the kernels take them, with the scatter matrices at hand."""
        table = (_native.Block * len(blocks))()
        for entry, block in zip(table, blocks):
            held = self._held.get(id(block))
            entry.rows, entry.count, entry.mean = block.rows.ctypes.data, block.count, block.mean.ctypes.data
            entry.dense = None if held is None else held[1].ctypes.data
        return table

    def moments(self, owner, labels, count):
        """All blocks of a partition, with the scatter matrices of the largest."""
        k, d = len(count), self.dimension
        room = _HELD // (8 * d * d)
        dense = [b for b in np.argsort(-count, kind="stable")[:room].tolist() if 2 * count[b] >= d]
        scatter = [None] * k
        for b in dense:
            scatter[b] = np.empty((d, d))
        item, mean, radial, trace = np.empty(len(self), np.uint32), np.empty((k, d)), np.empty((k, d)), np.empty(k)
        self._call("fissure_moments", self.order, owner, labels, k, item, mean, radial, trace, _native.pointers(scatter))
        rows = np.split(item, np.cumsum(count)[:-1])
        blocks = [Block(self, rows[b], mean[b], float(trace[b]), radial[b], (b,)) for b in range(k)]
        self._held = {id(blocks[b]): (blocks[b], scatter[b]) for b in dense}
        return blocks

    def hold(self, block, matrix, busy=()):
        """Keep a scatter matrix; let go of the cheapest to form again when room is short."""
        self._held[id(block)] = block, matrix
        while len(self._held) > 2 and 8 * self.dimension**2 * len(self._held) > _HELD:
            idle = [b for b, _ in self._held.values() if b is not block and not any(b is other for other in busy)]
            del self._held[id(min(idle, key=lambda b: b.count))]

    def matrix(self, block, busy=()):
        """The scatter matrix of a block."""
        held = self._held.get(id(block))
        if held is None:
            out = np.empty((self.dimension, self.dimension))
            self._call("fissure_scatter", self._blocks([block]), out)
            self.hold(block, out, busy)
            return out
        return held[1]

    def unite(self, left, right, union, weight, change):
        """Carry the scatter matrices of two blocks over to their union: A + B + weight c c'."""
        if 2 * union.count >= self.dimension:
            a, b = self.matrix(left, (left, right)), self.matrix(right, (left, right))
            _native.call("fissure_join", a, b, weight, change, self.dimension, a)
            del self._held[id(left)], self._held[id(right)]
            self.hold(union, a)
        else:
            self._held.pop(id(left), None)
            self._held.pop(id(right), None)

    def ready(self, *blocks):
        """The same blocks for a product; from half as many rows as dimensions on, matrices are cheaper."""
        for block in blocks:
            if 2 * block.count >= self.dimension:
                self.matrix(block, blocks)
        return self._blocks(blocks)

    def whitened(self, owner, labels, mean, metric):
        """Sums of the squared radius in a metric, and of its square, over every block."""
        second, fourth = np.empty(len(mean)), np.empty(len(mean))
        self._call("fissure_whitened", self.order, owner, labels, len(mean), mean, metric.handle, second, fourth)
        return second, fourth

    def pooled(self, blocks):
        """Sum of the scatter matrices of all blocks."""
        out = np.empty((self.dimension, self.dimension))
        self._call("fissure_pooled", self._blocks(blocks), len(blocks), out)
        return out

    def concentration(self, blocks, metric, second, fourth, need_var):
        """Log radial excess of every block over a Gaussian one and, on request, its variance."""
        ratio, variance = np.empty(len(blocks)), np.empty(len(blocks)) if need_var else None
        self._call("fissure_concentration", self._blocks(blocks), len(blocks), metric.handle, second, fourth, ratio, variance)
        return (ratio, variance) if need_var else ratio


class Block:
    """Rows of the measure about their mean, with their third radial moment."""

    __slots__ = ("source", "rows", "count", "mean", "trace", "radial", "members", "square", "axial")

    def __init__(self, source, rows, mean, trace, radial, members):
        self.source, self.rows, self.count, self.mean = source, rows, len(rows), mean
        self.trace = trace
        self.radial = radial
        # A weighted contrast of these rows of the proposal table has exactly
        # the mean displacement of this block relative to another one.
        self.members = members
        # Squared norm of the scatter matrix, and its form along the direction
        # of the radial moment: measured when first needed.
        self.square = self.axial = None

    def forms(self, vectors):
        """Quadratic form of the scatter matrix for every vector."""
        out = np.empty(len(vectors))
        self.source._call("fissure_forms", self.source._blocks([self]), np.ascontiguousarray(vectors), len(vectors), out)
        return out


def quadrature(x):
    """All distinct sites, or a packed Voronoi quadrature of their support.

    Returns the sites (rows of the caller's matrix or, for a site that stands
    for several, their mean), the site of every row, the site masses and, when
    packed, the mean squared radius of the rows of each site.
    """
    n, d = x.shape
    starts, source = x.starts, x.source
    atoms = n if starts is None else len(starts)
    owner = np.empty(n, INDEX_TYPE)
    cap = CAPACITY
    if atoms <= cap:
        if starts is None:
            owner[x.order] = np.arange(n, dtype=INDEX_TYPE)
            return source.select(x.order), owner, np.ones(n, np.int64), None
        mass = np.diff(np.r_[starts, n]).astype(np.int64)
        owner[x.order] = np.repeat(np.arange(atoms, dtype=INDEX_TYPE), mass)
        return source.select(x.order[starts]), owner, mass, None
    first = x.order if starts is None else x.order[starts]
    chosen = np.empty(cap, np.int64)
    _native.call("fissure_landmarks", source.ref, first, atoms, math.isqrt(cap), cap, chosen)
    # Cells of one row stay where they are; the means of the others go to a table.
    # Matrices of other types or layouts are replaced by the table altogether.
    raw = source.raw
    whole = not (isinstance(raw, np.ndarray) and raw.dtype in (np.float32, np.float64) and raw.dtype.isnative and raw.flags.aligned)
    table = np.empty((cap, d))
    place, mass, spread = np.empty(cap, np.uint32), np.empty(cap, np.int64), np.empty(cap)
    _native.call("fissure_quadrature", source.ref, x.order, starts, atoms, n, chosen, cap, whole, table, place, mass,
                 spread, owner)
    if whole:
        place, raw = place - np.uint32(_native.OWN), table
    sites = _native.Source(raw, place, source.origin, source.unit, source.mean, None if whole else table, source._c.device)
    return sites, owner, mass, spread
