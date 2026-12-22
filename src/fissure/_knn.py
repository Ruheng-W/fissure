"""One Euclidean neighbour order on CPU and CUDA, including repeated points."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit


# Packed neighbour IDs address the entire quadrature mesh. The tiling budget
# limits temporary memory, never the reference set searched by a query.
INDEX_TYPE = np.uint16
CAPACITY = int(np.iinfo(INDEX_TYPE).max) + 1
_TILE_BYTES = 128 * 1024**2


def resolve_device(device: str = "auto") -> str:
    if device == "cpu":
        return device
    if device not in ("auto", "cuda"):
        raise ValueError(f"Unsupported device {device!r}; use 'auto', 'cpu' or 'cuda'.")
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    if device == "cuda":
        raise RuntimeError("CUDA device requested, but PyTorch with CUDA is not available.")
    return "cpu"


@njit(cache=True, nogil=True)
def _shortlist(blocks, spread_blocks, has_spread, nref, query, count, exclude):
    """Rank direct squared distances, keeping one bounded max heap per row.

    A column-major tile across reference sites makes the inner update SIMD
    friendly and avoids allocating a queries-by-reference score matrix.
    """
    n, d = query.shape
    width = blocks.shape[2]
    buf = np.empty(width)
    best = np.full((n, count), np.inf)
    out = np.full((n, count), -1, np.int32)
    for b in range(len(blocks)):
        offset = b * width
        for row in range(n):
            if has_spread:
                for t in range(width):
                    buf[t] = spread_blocks[b, t]
            else:
                buf[:] = 0.0
            for h in range(d):
                a = query[row, h]
                for t in range(width):
                    diff = blocks[b, h, t] - a
                    buf[t] += diff * diff
            if offset <= exclude[row] < offset + width:
                buf[exclude[row] - offset] = np.inf
            for t in range(min(width, nref - offset)):
                value = buf[t]
                if value >= best[row, 0]:
                    continue
                slot = 0
                while 2 * slot + 1 < count:
                    child = 2 * slot + 1
                    # Pop the largest (distance, ID) pair on a tie. IDs
                    # arrive in ascending order, so a later equal-distance
                    # candidate never beats the root and sinks no further
                    # than an equal-distance child.
                    other = child + 1
                    if other < count and (
                        best[row, other] > best[row, child]
                        or (best[row, other] == best[row, child] and out[row, other] > out[row, child])
                    ):
                        child = other
                    if value >= best[row, child]:
                        break
                    out[row, slot] = out[row, child]
                    best[row, slot] = best[row, child]
                    slot = child
                best[row, slot] = value
                out[row, slot] = offset + t
    return out


def _cpu_candidates(ref, query, count, exclude, ref_spread=None):
    # Cache tiling only: one KB per feature, 64 queries sharing each tile.
    # This honours NUMBA_NUM_THREADS without enabling a non-reentrant
    # parallel runtime or modifying the caller's BLAS thread settings.
    width = min(128, len(ref))
    rows = 64
    block_count, remainder = divmod(len(ref), width)
    blocks = np.zeros((block_count + bool(remainder), ref.shape[1], width))
    stop = block_count * width
    blocks[:block_count] = ref[:stop].reshape(block_count, width, -1).transpose(0, 2, 1)
    if remainder:
        blocks[-1, :, :remainder] = ref[stop:].T
    has_spread = ref_spread is not None
    spread_blocks = np.zeros((block_count + bool(remainder), width))
    if has_spread:
        spread_blocks[:block_count] = ref_spread[:stop].reshape(block_count, width)
        if remainder:
            spread_blocks[-1, :remainder] = ref_spread[stop:]

    def batch(lo):
        part = query[lo:lo + rows]
        return _shortlist(blocks, spread_blocks, has_spread, len(ref), part, count, exclude[lo:lo + rows])

    # Bound queued jobs as well as working storage for long query streams.
    workers = min(get_num_threads(), (len(query) + rows - 1) // rows)
    if not workers:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(query), rows * workers):
            end = min(start + rows * workers, len(query))
            ids = np.vstack(list(pool.map(batch, range(start, end, rows))))
            yield start, query[start:end], ids


@njit(cache=True, nogil=True)
def _direct(ref, query, ids, ref_spread, query_spread, has_spread):
    """Recompute the shortlisted distances without a difference of large norms."""
    dist2 = np.empty(ids.shape, np.float64)
    for i in range(len(query)):
        qi = query_spread[i] if has_spread else 0.0
        for t in range(ids.shape[1]):
            j = ids[i, t]
            s = qi + ref_spread[j] if has_spread else 0.0
            for k in range(ref.shape[1]):
                dx = ref[j, k] - query[i, k]
                s += dx * dx
            dist2[i, t] = s
    return dist2


def _cuda_candidates(ref, query, count, exclude_self, ref_spread=None):
    import torch

    # |x|^2 is constant within a query row. Subtracting large norms this
    # way is only used to form a shortlist, never for the reported radii.
    norm = np.einsum("ij,ij->i", ref, ref)
    if ref_spread is not None:
        norm = norm + ref_spread
    rows = max(1, _TILE_BYTES // (8 * (len(ref) + 3 * count)))
    x = torch.as_tensor(ref, device="cuda")
    bias = torch.as_tensor(norm, device="cuda")[None, :]
    # Transfer shortlists in blocks, even for a one-neighbour assignment:
    # a round trip for every score tile would synchronize thousands of
    # times. The query buffer and indices have a separate tile budget.
    block = max(1, _TILE_BYTES // (8 * (ref.shape[1] + count)))
    for start in range(0, len(query), block):
        q = query[start:start + block]
        batch = torch.as_tensor(q, device="cuda")
        result = torch.empty((len(q), count), dtype=torch.int32, device="cuda")
        for offset in range(0, len(q), rows):
            b = batch[offset:offset + rows]
            s = torch.addmm(bias, b, x.T, alpha=-2.0)
            if exclude_self:
                s.diagonal(start + offset).fill_(float("inf"))
            output = result[offset:offset + len(b)]
            if count == 2:
                # For a nearest site and its runner-up two direct minima
                # are cheaper than a general top-k. Exact reranking and
                # full-row tie resolution below apply to both algorithms.
                first = s.argmin(dim=1)
                output[:, 0] = first
                s.scatter_(1, first[:, None], float("inf"))
                output[:, 1] = s.argmin(dim=1)
            else:
                output[:] = s.topk(count, dim=1, largest=False, sorted=False).indices
            del s
        yield start, q, result.cpu().numpy()


@njit(cache=True, nogil=True)
def _sift(row, i, end):
    key = row[i]
    while 2 * i + 1 < end:
        j = 2 * i + 1
        if j + 1 < end and row[j + 1] > row[j]:
            j += 1
        if row[j] <= key:
            break
        row[i] = row[j]
        i = j
    row[i] = key


@njit(cache=True, nogil=True)
def _sort_ids(row):
    """In-place heapsort on equal distances, without allocating per tie."""
    for i in range(len(row) // 2 - 1, -1, -1):
        _sift(row, i, len(row))
    for end in range(len(row) - 1, 0, -1):
        row[0], row[end] = row[end], row[0]
        _sift(row, 0, end)


@njit(cache=True, nogil=True)
def _gather(ids, d2, order):
    # The initial order need not be stable. Sort by reference ID inside
    # each run of equal distances, regardless of the shortlist order.
    answer = np.empty_like(ids)
    dist = np.empty_like(d2)
    for i in range(len(order)):
        a = 0
        for j in range(order.shape[1]):
            h = order[i, j]
            v = d2[i, h]
            dist[i, j] = v
            answer[i, j] = ids[i, h]
            if j and dist[i, j - 1] != v:
                if j > a + 1:
                    _sort_ids(answer[i, a:j])
                a = j
        if order.shape[1] > a + 1:
            _sort_ids(answer[i, a:])
    return answer, dist


def _ordered(ref, query, ids, ref_spread=None, query_spread=None):
    has_spread = ref_spread is not None
    empty = np.empty(0, np.float64)
    d2 = _direct(
        ref,
        query,
        ids,
        ref_spread if has_spread else empty,
        query_spread if has_spread else empty,
        has_spread,
    )
    return _gather(ids, d2, np.argsort(d2, axis=1))


def _rank(ref, query, k, device, exclude_self, spread=None):
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float64)
    ref_spread = None if spread is None else np.ascontiguousarray(spread, dtype=np.float64)
    available = len(ref) - int(exclude_self)
    if not 1 <= k <= available:
        raise ValueError(f"Expected 1 to {available} neighbours, got {k}.")
    idx = np.empty((len(query), k), dtype=np.int32)
    dist = np.empty((len(query), k), dtype=np.float64)
    if device == "cpu":
        omit = np.arange(len(query)) if exclude_self else np.full(len(query), -1)
        for start, part, ids in _cpu_candidates(ref, query, k, omit, ref_spread=ref_spread):
            rows = slice(start, start + len(part))
            q_sp = None if ref_spread is None else ref_spread[rows]
            idx[rows], dist[rows] = _ordered(ref, part, ids, ref_spread, q_sp)
        np.sqrt(dist, out=dist)
        return idx, dist

    # A dot-product shortlist can lose a close competitor to cancellation
    # in the norms. Compare direct radii at its boundary with a forward
    # error bound, including both scores and both products. If unresolved,
    # re-rank the *whole* reference in a tiled direct-distance heap (also
    # resolves ties by ID without an O(n log n) full-row sort).
    gamma = (ref.shape[1] + 4) * np.finfo(np.float64).eps
    extra = min(k + 1, available)
    for start, block, ids in _cuda_candidates(ref, query, extra, exclude_self, ref_spread=ref_spread):
        target = slice(start, start + len(block))
        q_sp = None if ref_spread is None else ref_spread[target]
        ii, dd = _ordered(ref, block, ids, ref_spread, q_sp)
        if extra > k:
            bound = 2.0 * np.linalg.norm(block, axis=1) + np.sqrt(dd[:, -1])
            uncertain = np.flatnonzero(dd[:, -1] - dd[:, -2] <= 4 * gamma * bound**2)
            if len(uncertain):
                omit = start + uncertain if exclude_self else np.full(len(uncertain), -1)
                for lo, part, exact in _cpu_candidates(ref, block[uncertain], k, omit, ref_spread=ref_spread):
                    rows = uncertain[lo:lo + len(part)]
                    q_u = None if q_sp is None else q_sp[rows]
                    ii[rows, :k], dd[rows, :k] = _ordered(ref, part, exact, ref_spread, q_u)
        idx[target] = ii[:, :k]
        dist[target] = np.sqrt(dd[:, :k])
    return idx, dist


@njit(cache=True, nogil=True)
def _nearest_box(boxes, low, high, witness, ids, query):
    """Search all boxes not excluded by coordinate-wise lower bounds.

    Every bound is a sum of squares in the same feature order as the
    literal scan. Each absolute difference to the box is no greater than
    the difference to any site in it. Rounding, squaring and adding are
    monotone here. Equality cannot prune: a tied site can have a lower ID.
    """
    count, d, width = boxes.shape
    n = len(query)
    best = np.empty(n)
    labels = np.empty(n, np.int32)
    bound = np.zeros((n, count))
    upper = np.empty(count)
    for i in range(n):
        upper[:] = 0.0
        for j in range(d):
            x = query[i, j]
            for b in range(count):
                gap = max(low[j, b] - x, x - high[j, b], 0.0)
                bound[i, b] += gap * gap
                delta = witness[j, b] - x
                upper[b] += delta * delta
        box = np.argmin(upper)
        best[i] = upper[box]
        labels[i] = ids[box * width]
    values = np.empty(width)
    for b in range(count):
        first = b * width
        for i in range(n):
            if bound[i, b] > best[i]:
                continue
            values[:] = 0.0
            for j in range(d):
                x = query[i, j]
                for t in range(width):
                    delta = boxes[b, j, t] - x
                    values[t] += delta * delta
            distance, label = best[i], labels[i]
            for t in range(min(width, len(ids) - first)):
                value = values[t]
                if value > distance:
                    continue
                site = ids[first + t]
                if value < distance or site < label:
                    distance, label = value, site
            best[i], labels[i] = distance, label
    return labels


def voronoi(sites, device):
    """Build one reusable nearest-site query for a whole input stream."""
    if device == "cuda":
        return lambda q: query_knn(sites, q, 1, device)[0][:, 0]
    from scipy.spatial import cKDTree

    # As in the CPU heap, pack 128 doubles per coordinate per tile.
    # The tree is only a permutation, never a search radius or approximation.
    width = min(128, len(sites))
    rows = 64
    ids = cKDTree(sites, leafsize=width).indices.astype(np.int32)
    padding = np.repeat(ids[-1], -len(ids) % width)
    data = sites[np.concatenate((ids, padding))]
    boxes = np.ascontiguousarray(data.reshape(-1, width, sites.shape[1]).transpose(0, 2, 1))
    low = np.ascontiguousarray(boxes.min(axis=2).T)
    high = np.ascontiguousarray(boxes.max(axis=2).T)
    witness = np.ascontiguousarray(boxes[:, :, 0].T)

    def nearest(query):
        out = np.empty(len(query), dtype=np.int32)

        def batch(lo):
            q = query[lo:lo + rows]
            out[lo:lo + rows] = _nearest_box(boxes, low, high, witness, ids, q)

        with ThreadPoolExecutor(max_workers=get_num_threads()) as pool:
            list(pool.map(batch, range(0, len(query), rows)))
        return out

    return nearest


def query_knn(X_ref, X_query, k: int, device: str = "auto"):
    """Rank the whole reference for each query. Equal distances use row ID."""
    return _rank(X_ref, X_query, k, resolve_device(device), False)


def compute_knn(X, k: int, device: str = "auto", spread=None):
    """Leave the query itself out, not other rows with identical coordinates."""
    return _rank(X, X, k, resolve_device(device), True, spread=spread)
