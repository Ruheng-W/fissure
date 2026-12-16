"""Canonical scale-free local-shell affinity graph and exact mutual-best-neighbor flow hierarchy."""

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
    # Deterministic lexicographic sort (primary = PC1, tie-breakers = PC2, PC3, norm^2)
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
      w_ij    = exp( -max(0, d_ij^2 - rho_i^2)/(2*tau_i^2) - max(0, d_ij^2 - rho_j^2)/(2*tau_j^2) )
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
    w_flat = np.exp(-np.minimum(term_i + term_j, 50.0))

    W_dir = sp.csr_matrix((w_flat, (rows, cols)), shape=(N, N))
    W = W_dir.maximum(W_dir.T).tocsr()
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W, idx, dist, rho, tau2


@njit(cache=True)
def _mutual_best_neighbor_step(
    n_nodes: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    vol: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find each active node's highest-affinity neighbor under symmetric normalized conductance
    s(a, b) = W(a, b) / sqrt(vol(a) * vol(b)), and return all strictly reciprocal pairs
    (best[best[a]] == a). Deterministic index tie-breaking, zero thresholds.
    """
    best_nb = np.full(n_nodes, -1, dtype=np.int32)
    best_sc = np.full(n_nodes, -1.0, dtype=np.float64)
    for a in range(n_nodes):
        va = vol[a]
        if va <= 0.0:
            continue
        b_id = -1
        b_s = -1.0
        for e in range(indptr[a], indptr[a + 1]):
            b = indices[e]
            if b == a:
                continue
            vb = vol[b]
            if vb <= 0.0:
                continue
            sc = data[e] / math.sqrt(va * vb)
            if sc > b_s + 1e-15 or (abs(sc - b_s) <= 1e-15 and b < b_id):
                b_s = sc
                b_id = b
        best_nb[a] = b_id
        best_sc[a] = b_s

    pa = np.empty(n_nodes // 2 + 1, dtype=np.int32)
    pb = np.empty(n_nodes // 2 + 1, dtype=np.int32)
    ps = np.empty(n_nodes // 2 + 1, dtype=np.float64)
    n_pairs = 0
    for a in range(n_nodes):
        b = best_nb[a]
        if b > a and best_nb[b] == a:
            pa[n_pairs] = a
            pb[n_pairs] = b
            ps[n_pairs] = best_sc[a]
            n_pairs += 1
    return pa[:n_pairs], pb[:n_pairs], ps[:n_pairs]


def build_exact_flow_tree(W: sp.csr_matrix, X: np.ndarray) -> np.ndarray:
    """
    Build a complete deterministic bottom-up binary merge tree over all N nodes via
    parallel reciprocal-best-neighbor contraction under symmetric normalized conductance
    W(A, B) / sqrt(vol(A) * vol(B)), followed by nearest Euclidean centroid linkage
    for any remaining disconnected components.

    Zero contraction thresholds, zero supernode caps, and zero multi-tier schedules.
    Returns `merges` of shape (N - 1, 2) with internal node IDs N .. 2N - 2.
    """
    N, D = X.shape
    if N <= 1:
        return np.empty((0, 2), dtype=np.int32)

    W_cur = W.tocsr().astype(np.float64)
    W_cur.setdiag(0.0)
    W_cur.eliminate_zeros()
    vol = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    sz = np.ones(N, dtype=np.int64)
    sums = X.astype(np.float64).copy()
    node_id = np.arange(N, dtype=np.int32)
    merges = np.empty((N - 1, 2), dtype=np.int32)
    n_m = 0
    next_id = N
    K = N

    while K > 1:
        pa, pb, ps = _mutual_best_neighbor_step(K, W_cur.indptr, W_cur.indices, W_cur.data, vol)
        if len(pa) == 0:
            break
        ord_p = np.lexsort((pa, -ps))
        new_id_map = np.full(K, -1, dtype=np.int32)
        new_K = 0
        merged_flag = np.zeros(K, dtype=np.bool_)
        for idx in ord_p:
            a, b = int(pa[idx]), int(pb[idx])
            merges[n_m, 0] = node_id[a]
            merges[n_m, 1] = node_id[b]
            n_m += 1
            merged_flag[a] = True
            merged_flag[b] = True
            new_id_map[a] = new_K
            new_id_map[b] = new_K
            new_K += 1
        for i in range(K):
            if not merged_flag[i]:
                new_id_map[i] = new_K
                new_K += 1

        new_node_id = np.empty(new_K, dtype=np.int32)
        new_vol = np.zeros(new_K, dtype=np.float64)
        new_sz = np.zeros(new_K, dtype=np.int64)
        new_sums = np.zeros((new_K, D), dtype=np.float64)
        cur_next = next_id
        for idx in ord_p:
            a, b = int(pa[idx]), int(pb[idx])
            cid = new_id_map[a]
            new_node_id[cid] = cur_next
            cur_next += 1
            new_vol[cid] = vol[a] + vol[b]
            new_sz[cid] = sz[a] + sz[b]
            new_sums[cid] = sums[a] + sums[b]
        for i in range(K):
            if not merged_flag[i]:
                cid = new_id_map[i]
                new_node_id[cid] = node_id[i]
                new_vol[cid] = vol[i]
                new_sz[cid] = sz[i]
                new_sums[cid] = sums[i]
        next_id = cur_next

        P = sp.csr_matrix(
            (np.ones(K, dtype=np.float64), (new_id_map, np.arange(K, dtype=np.int32))),
            shape=(new_K, K),
        )
        W_cur = (P @ W_cur @ P.T).tocsr()
        W_cur.setdiag(0.0)
        W_cur.eliminate_zeros()
        vol, sz, sums, node_id, K = new_vol, new_sz, new_sums, new_node_id, new_K

    if K > 1:
        cents = sums / np.maximum(sz[:, None], 1)
        active = np.ones(K, dtype=bool)
        for _ in range(K - 1):
            act = np.where(active)[0]
            C_sub = cents[act]
            n2 = np.sum(C_sub * C_sub, axis=1)
            d2 = np.maximum(0.0, n2[:, None] + n2[None, :] - 2.0 * (C_sub @ C_sub.T))
            np.fill_diagonal(d2, np.inf)
            fb = int(np.argmin(d2))
            ia, ib = int(act[fb // len(act)]), int(act[fb % len(act)])
            if ia > ib:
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
