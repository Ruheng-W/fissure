"""Canonical scale-free local-shell affinity graph and exact Paris modularity-resolution hierarchy."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import scipy.sparse as sp
from numba import njit

from ._knn import compute_knn


def canonical_k_graph(n_samples: int) -> int:
    """Random geometric graph connectivity scaling k_graph = max(6, min(N - 1, ceil(2 * ln(N))))."""
    if n_samples <= 1:
        return 0
    return max(1, min(n_samples - 1, max(6, int(math.ceil(2.0 * math.log(max(n_samples, 3)))))))


def canonical_row_order(X: np.ndarray) -> np.ndarray:
    """
    Exact row-order-invariant canonical ordering of rows via full-data principal coordinates.
    Signs of eigenvectors are fixed deterministically by largest-magnitude entry, guaranteeing
    identical row ordering (and exact bit-identical splits) under arbitrary row permutations.
    """
    N, D = X.shape
    if N <= 1:
        return np.arange(N, dtype=np.int32)
    X64 = X.astype(np.float64, copy=False)
    mean = X64.mean(axis=0)
    Xc = X64 - mean[None, :]
    n_pcs = min(3, D)
    if D <= 128:
        cov = (Xc.T @ Xc) / float(max(N, 1))
        evals, evecs = np.linalg.eigh(cov)
        V = evecs[:, ::-1][:, :n_pcs].copy()
    else:
        V = np.zeros((D, n_pcs), dtype=np.float64)
        for j in range(n_pcs):
            v = np.cos(np.arange(1, D + 1, dtype=np.float64) * float(j + 1))
            for k in range(j):
                v -= np.dot(v, V[:, k]) * V[:, k]
            nv = float(np.linalg.norm(v))
            v = v / nv if nv > 1e-12 else np.eye(D, dtype=np.float64)[j]
            for _ in range(12):
                v = Xc.T @ (Xc @ v)
                for k in range(j):
                    v -= np.dot(v, V[:, k]) * V[:, k]
                nv = float(np.linalg.norm(v))
                if nv <= 1e-15:
                    break
                v /= nv
            V[:, j] = v

    for j in range(n_pcs):
        col = V[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            V[:, j] = -col

    proj = Xc @ V
    n2 = np.sum(Xc * Xc, axis=1)
    keys = [n2] + [proj[:, j] for j in range(n_pcs - 1, -1, -1)]
    return np.lexsort(tuple(keys)).astype(np.int32)


def build_median_shell_graph(
    X: np.ndarray, k_graph: int | None = None, device: str = "auto"
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Canonical dimensionless inner-half median local-shell affinity graph:
      rho_i   = d_{i,(1)}
      tau_i^2 = median_{2 <= r <= inner_end} (d_{i,(r)}^2 - rho_i^2)
      e_ij    = max(0, d_ij^2 - rho_i^2)/(2*tau_i^2) + max(0, d_ij^2 - rho_j^2)/(2*tau_j^2)
      w_ij    = exp(-e_ij)  if e_ij <= 50.0  else 0 (dropped, no phantom floor edges).
    Returns (W_sym, idx, dist, rho, tau2).
    """
    N = X.shape[0]
    if k_graph is None:
        k_graph = canonical_k_graph(N)
    k_graph = min(k_graph, max(0, N - 1))
    if N <= 1 or k_graph == 0:
        return (
            sp.csr_matrix((N, N), dtype=np.float64),
            np.empty((N, 0), dtype=np.int32),
            np.empty((N, 0), dtype=np.float32),
            np.zeros(N, dtype=np.float64),
            np.ones(N, dtype=np.float64),
        )

    idx, dist = compute_knn(X, k_graph, device=device)
    d2 = dist.astype(np.float64) ** 2
    rho = np.maximum(dist[:, 0].astype(np.float64), 0.0)
    inner_end = max(2, min(k_graph, max(3, k_graph // 2)))
    if k_graph == 1:
        tau2 = np.maximum(d2[:, 0], 1e-12)
    else:
        tau2 = np.maximum(np.median(d2[:, 1:inner_end] - (rho * rho)[:, None], axis=1), 0.0)
    pos_tau = tau2[tau2 > 0.0]
    tau_floor = float(np.median(pos_tau)) * 1e-6 if len(pos_tau) > 0 else 1e-12
    tau2 = np.maximum(tau2, tau_floor)

    rows = np.repeat(np.arange(N, dtype=np.int32), k_graph)
    cols = idx.ravel().astype(np.int32)
    d2_flat = d2.ravel()
    term_i = np.maximum(0.0, d2_flat - rho[rows] ** 2) / (2.0 * tau2[rows])
    term_j = np.maximum(0.0, d2_flat - rho[cols] ** 2) / (2.0 * tau2[cols])
    expon = term_i + term_j
    keep = expon <= 50.0
    w_flat = np.exp(-expon[keep])

    W_dir = sp.csr_matrix((w_flat, (rows[keep], cols[keep])), shape=(N, N))
    W = W_dir.maximum(W_dir.T).tocsr()
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W, idx, dist, rho, tau2


def build_fermat_cost_graph(
    W: sp.csr_matrix, X: np.ndarray, tau2: np.ndarray
) -> sp.csr_matrix:
    """
    Build the symmetric Fermat edge-cost graph (c_uv = ||x_u - x_v||_2^2, matching W's exact
    sparsity pattern) for density-following geodesic shortest paths (alpha = 2).
    """
    N = X.shape[0]
    if W.nnz == 0:
        return sp.csr_matrix((N, N), dtype=np.float64)
    W_coo = W.tocoo()
    X64 = X.astype(np.float64, copy=False)
    # Chunked squared Euclidean distance to keep peak memory small for wide D
    nnz = W_coo.nnz
    c_data = np.empty(nnz, dtype=np.float64)
    blk = 131072
    pos_tau = tau2[tau2 > 0.0]
    c_floor = float(np.median(pos_tau)) * 1e-12 if len(pos_tau) > 0 else 0.0
    for s in range(0, nnz, blk):
        e = min(s + blk, nnz)
        diff = X64[W_coo.row[s:e]] - X64[W_coo.col[s:e]]
        c_data[s:e] = np.maximum(np.einsum("ij,ij->i", diff, diff), c_floor)
    return sp.csr_matrix((c_data, (W_coo.row, W_coo.col)), shape=(N, N), dtype=np.float64)


@njit(cache=True)
def _dsu_find(parent: np.ndarray, x: int) -> int:
    r = x
    while parent[r] != r:
        r = parent[r]
    while parent[x] != r:
        nx = parent[x]
        parent[x] = r
        x = nx
    return r


@njit(cache=True)
def _best_neighbor_paris(
    u: int,
    parent: np.ndarray,
    active: np.ndarray,
    vol: np.ndarray,
    tree_id: np.ndarray,
    head: np.ndarray,
    tail: np.ndarray,
    e_to: np.ndarray,
    e_w: np.ndarray,
    e_next: np.ndarray,
    mark: np.ndarray,
    accum: np.ndarray,
    vis: np.ndarray,
    stamp_arr: np.ndarray,
    best_nb: np.ndarray,
    best_tid: np.ndarray,
    best_sc: np.ndarray,
) -> Tuple[int, float]:
    """
    Return (best_neighbor_root, W(u, v) / (vol[u] * vol[v])) for active node u.
    Uses lazy cache invalidation (exact by Bruynooghe/Benzecri reducibility of Paris)
    and in-place adjacency-list compaction with zero heap allocation.
    """
    bn = best_nb[u]
    if bn == -2:
        return -1, -1.0
    if bn >= 0 and active[bn] and tree_id[bn] == best_tid[u]:
        return bn, best_sc[u]

    h = head[u]
    if h == -1 or vol[u] <= 0.0:
        best_nb[u] = -2
        best_sc[u] = -1.0
        return -1, -1.0

    vu = vol[u]
    stamp = stamp_arr[0] + 1
    stamp_arr[0] = stamp
    n_vis = 0
    e = h
    while e != -1:
        r = _dsu_find(parent, e_to[e])
        if r != u:
            w = e_w[e]
            if w > 0.0:
                if mark[r] != stamp:
                    mark[r] = stamp
                    accum[r] = w
                    vis[n_vis] = r
                    n_vis += 1
                else:
                    accum[r] += w
        e = e_next[e]

    if n_vis == 0:
        head[u] = -1
        tail[u] = -1
        best_nb[u] = -2
        best_sc[u] = -1.0
        return -1, -1.0

    s = h
    last_s = -1
    b_id = -1
    b_tid = 1 << 30
    b_sc = -1.0
    for k in range(n_vis):
        r = vis[k]
        w = accum[r]
        e_to[s] = r
        e_w[s] = w
        last_s = s
        s = e_next[s]
        sc = w / (vu * vol[r])
        rt = tree_id[r]
        if sc > b_sc or (sc == b_sc and rt < b_tid):
            b_sc = sc
            b_id = r
            b_tid = rt
    e_next[last_s] = -1
    tail[u] = last_s

    best_nb[u] = b_id
    best_tid[u] = b_tid
    best_sc[u] = b_sc
    return b_id, b_sc


@njit(cache=True)
def _paris_nn_chain_nb(
    n_nodes: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    vol_in: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact sparse Nearest-Neighbor Chain for the reducible Paris
    modularity-resolution score gamma*(A, B) = V * W(A, B) / (vol(A) * vol(B)).
    Returns (raw_a, raw_b, raw_sc, final_roots) where raw_a/raw_b index 0 .. 2*n_nodes - 2.
    """
    E = len(indices)
    head = np.full(n_nodes, -1, dtype=np.int32)
    tail = np.full(n_nodes, -1, dtype=np.int32)
    e_to = indices.astype(np.int32).copy()
    e_w = data.astype(np.float64).copy()
    e_next = np.full(E, -1, dtype=np.int32)
    for u in range(n_nodes):
        lo = indptr[u]
        hi = indptr[u + 1]
        if lo < hi:
            head[u] = lo
            tail[u] = hi - 1
            for e in range(lo, hi - 1):
                e_next[e] = e + 1

    parent = np.arange(n_nodes, dtype=np.int32)
    active = np.ones(n_nodes, dtype=np.bool_)
    vol = vol_in.astype(np.float64).copy()
    tree_id = np.arange(n_nodes, dtype=np.int32)
    comp_sz = np.ones(n_nodes, dtype=np.int32)

    best_nb = np.full(n_nodes, -1, dtype=np.int32)
    best_tid = np.full(n_nodes, -1, dtype=np.int32)
    best_sc = np.full(n_nodes, -1.0, dtype=np.float64)

    mark = np.zeros(n_nodes, dtype=np.int64)
    accum = np.zeros(n_nodes, dtype=np.float64)
    vis = np.empty(n_nodes, dtype=np.int32)
    stamp_arr = np.zeros(1, dtype=np.int64)

    chain = np.empty(n_nodes + 1, dtype=np.int32)
    in_chain = np.full(n_nodes, -1, dtype=np.int32)

    max_m = max(0, n_nodes - 1)
    raw_a = np.empty(max_m, dtype=np.int32)
    raw_b = np.empty(max_m, dtype=np.int32)
    raw_sc = np.empty(max_m, dtype=np.float64)
    n_m = 0
    next_id = n_nodes

    for start in range(n_nodes):
        if not active[start]:
            continue
        bn0, _ = _best_neighbor_paris(
            start, parent, active, vol, tree_id,
            head, tail, e_to, e_w, e_next,
            mark, accum, vis, stamp_arr,
            best_nb, best_tid, best_sc,
        )
        if bn0 < 0:
            continue
        top = 0
        chain[top] = start
        in_chain[start] = top
        while top >= 0:
            u = chain[top]
            if not active[u]:
                in_chain[u] = -1
                top -= 1
                continue
            v, sc = _best_neighbor_paris(
                u, parent, active, vol, tree_id,
                head, tail, e_to, e_w, e_next,
                mark, accum, vis, stamp_arr,
                best_nb, best_tid, best_sc,
            )
            if v < 0:
                in_chain[u] = -1
                top -= 1
                continue
            pos_v = in_chain[v]
            if pos_v >= 0:
                if pos_v == top - 1:
                    in_chain[u] = -1
                    in_chain[v] = -1
                    top = pos_v - 1
                else:
                    # Guard rare floating-point tie cycle (length >= 3) by removing u and v
                    in_chain[u] = -1
                    in_chain[v] = -1
                    w_pos = pos_v
                    for j in range(pos_v + 1, top):
                        nj = chain[j]
                        chain[w_pos] = nj
                        in_chain[nj] = w_pos
                        w_pos += 1
                    top = w_pos - 1

                ta = tree_id[u]
                tb = tree_id[v]
                if ta > tb:
                    raw_a[n_m] = tb
                    raw_b[n_m] = ta
                else:
                    raw_a[n_m] = ta
                    raw_b[n_m] = tb
                raw_sc[n_m] = sc
                n_m += 1

                if comp_sz[u] < comp_sz[v]:
                    u, v = v, u
                parent[v] = u
                active[v] = False
                vol[u] += vol[v]
                comp_sz[u] += comp_sz[v]
                tree_id[u] = next_id
                next_id += 1
                if head[v] != -1:
                    if head[u] == -1:
                        head[u] = head[v]
                        tail[u] = tail[v]
                    else:
                        e_next[tail[u]] = head[v]
                        tail[u] = tail[v]
                    head[v] = -1
                    tail[v] = -1
                best_nb[u] = -1
                best_tid[u] = -1
                best_sc[u] = -1.0
                if top < 0:
                    top = 0
                    chain[0] = u
                    in_chain[u] = 0
            else:
                top += 1
                chain[top] = v
                in_chain[v] = top

    n_rem = 0
    for i in range(n_nodes):
        if active[i]:
            n_rem += 1
    rem_roots = np.empty(n_rem, dtype=np.int32)
    k = 0
    for i in range(n_nodes):
        if active[i]:
            rem_roots[k] = i
            k += 1
    return raw_a[:n_m], raw_b[:n_m], raw_sc[:n_m], rem_roots


def _canonicalize_paris_merges(
    n_nodes: int, raw_a: np.ndarray, raw_b: np.ndarray, raw_sc: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sort NN-chain merges into canonical decreasing gamma* order with deterministic topological
    tie-breaking (depth, min_leaf_a, min_leaf_b) and remap internal IDs to n_nodes .. n_nodes+m-1.
    """
    n_m = len(raw_a)
    if n_m == 0:
        return (
            np.empty((0, 2), dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.arange(n_nodes, dtype=np.int32),
        )
    sc_mono = np.empty(n_m, dtype=np.float64)
    depth = np.zeros(n_nodes + n_m, dtype=np.int32)
    min_leaf = np.arange(n_nodes + n_m, dtype=np.int32)
    for i in range(n_m):
        a = int(raw_a[i])
        b = int(raw_b[i])
        s = float(raw_sc[i])
        if a >= n_nodes and sc_mono[a - n_nodes] < s:
            s = sc_mono[a - n_nodes]
        if b >= n_nodes and sc_mono[b - n_nodes] < s:
            s = sc_mono[b - n_nodes]
        sc_mono[i] = s
        v = n_nodes + i
        da = depth[a]
        db = depth[b]
        depth[v] = (da if da > db else db) + 1
        ma = min_leaf[a]
        mb = min_leaf[b]
        min_leaf[v] = ma if ma < mb else mb

    m_ma = np.minimum(min_leaf[raw_a], min_leaf[raw_b])
    m_mb = np.maximum(min_leaf[raw_a], min_leaf[raw_b])
    m_dep = depth[n_nodes : n_nodes + n_m]
    order = np.lexsort((m_mb, m_ma, m_dep, -sc_mono))

    remap = np.arange(n_nodes + n_m, dtype=np.int32)
    for new_i, old_i in enumerate(order):
        remap[n_nodes + int(old_i)] = n_nodes + new_i

    merges = np.empty((n_m, 2), dtype=np.int32)
    scores = np.empty(n_m, dtype=np.float64)
    for new_i, old_i in enumerate(order):
        oi = int(old_i)
        na = int(remap[raw_a[oi]])
        nb = int(remap[raw_b[oi]])
        if na > nb:
            na, nb = nb, na
        merges[new_i, 0] = na
        merges[new_i, 1] = nb
        scores[new_i] = sc_mono[oi]
    return merges, scores, remap


def build_exact_flow_tree(W: sp.csr_matrix, X: np.ndarray) -> np.ndarray:
    """
    Build a complete deterministic bottom-up binary merge tree over all N nodes via the exact
    reducible Paris modularity-resolution hierarchy (Nearest-Neighbor Chain,
    gamma*(A, B) = V * W(A, B) / (vol(A) * vol(B))), followed by nearest Euclidean centroid
    linkage for any remaining disconnected components.

    Zero contraction thresholds, zero supernode caps, and zero multi-tier schedules.
    Returns `merges` of shape (N - 1, 2) with internal node IDs N .. 2N - 2.
    """
    N, D = X.shape
    if N <= 1:
        return np.empty((0, 2), dtype=np.int32)

    W_cur = W.tocsr().astype(np.float64)
    W_cur.setdiag(0.0)
    W_cur.eliminate_zeros()
    vol = np.asarray(W_cur.sum(axis=1)).ravel().astype(np.float64)

    raw_a, raw_b, raw_sc, _ = _paris_nn_chain_nb(
        N, W_cur.indptr, W_cur.indices, W_cur.data, vol
    )
    conn_merges, _, _ = _canonicalize_paris_merges(N, raw_a, raw_b, raw_sc)
    n_m = len(conn_merges)

    merges = np.empty((N - 1, 2), dtype=np.int32)
    if n_m > 0:
        merges[:n_m] = conn_merges

    K = N - n_m
    if K > 1:
        # Compute centroid and size of each remaining connected component root
        has_parent = np.zeros(N + n_m, dtype=np.bool_)
        sums_all = np.zeros((N + n_m, D), dtype=np.float64)
        sz_all = np.zeros(N + n_m, dtype=np.int64)
        sums_all[:N] = X.astype(np.float64)
        sz_all[:N] = 1
        for i in range(n_m):
            a = int(conn_merges[i, 0])
            b = int(conn_merges[i, 1])
            has_parent[a] = True
            has_parent[b] = True
            v = N + i
            sums_all[v] = sums_all[a] + sums_all[b]
            sz_all[v] = sz_all[a] + sz_all[b]
        roots = np.where(~has_parent)[0].astype(np.int32)
        node_id = roots.copy()
        sums = sums_all[roots].copy()
        sz = sz_all[roots].copy()
        cents = sums / np.maximum(sz[:, None], 1)
        active = np.ones(len(roots), dtype=bool)
        next_id = N + n_m
        for _ in range(len(roots) - 1):
            act = np.where(active)[0]
            C_sub = cents[act]
            n2 = np.sum(C_sub * C_sub, axis=1)
            d2 = np.maximum(0.0, n2[:, None] + n2[None, :] - 2.0 * (C_sub @ C_sub.T))
            np.fill_diagonal(d2, np.inf)
            fb = int(np.argmin(d2))
            ia, ib = int(act[fb // len(act)]), int(act[fb % len(act)])
            if node_id[ia] > node_id[ib]:
                ia, ib = ib, ia
            merges[n_m, 0] = node_id[ia]
            merges[n_m, 1] = node_id[ib]
            n_m += 1
            node_id[ia] = next_id
            next_id += 1
            sums[ia] += sums[ib]
            sz[ia] += sz[ib]
            cents[ia] = sums[ia] / sz[ia]
            active[ib] = False

    return merges


def extract_leaves_per_node(
    n_leaves: int, merges: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Euler-tour flattening of a binary merge tree for O(1) subtree leaf range lookup."""
    n_merges = len(merges)
    n_total = n_leaves + n_merges
    left_c = np.full(n_total, -1, dtype=np.int32)
    right_c = np.full(n_total, -1, dtype=np.int32)
    for m in range(n_merges):
        v = n_leaves + m
        left_c[v] = merges[m, 0]
        right_c[v] = merges[m, 1]
    root = n_total - 1
    tin = np.empty(n_total, dtype=np.int32)
    tout = np.empty(n_total, dtype=np.int32)
    order = np.empty(n_leaves, dtype=np.int32)
    pos = 0
    stack = [(root, False)]
    while stack:
        u, visited = stack.pop()
        if u < n_leaves:
            tin[u] = pos
            order[pos] = u
            pos += 1
            tout[u] = pos
        elif not visited:
            tin[u] = pos
            stack.append((u, True))
            stack.append((int(right_c[u]), False))
            stack.append((int(left_c[u]), False))
        else:
            tout[u] = pos
    return order, tin, tout, left_c, right_c, root
