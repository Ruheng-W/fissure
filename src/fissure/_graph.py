"""Canonical scale-free local-shell affinity graph and self-stopping Markov-flow hierarchy."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import scipy.sparse as sp
from numba import njit

from ._knn import compute_knn


def canonical_k_graph(n_samples: int) -> int:
    """Connectivity degree heuristic k_graph = max(6, min(N - 1, ceil(2 * ln(N))))."""
    if n_samples <= 1:
        return 0
    return max(1, min(n_samples - 1, max(6, int(math.ceil(2.0 * math.log(max(n_samples, 3)))))))


def canonical_row_order(X: np.ndarray) -> np.ndarray:
    """
    Row-order-invariant canonical permutation of rows of X via full-data PCA projections.
    Computes exact full-data mean and covariance (summed in float64 chunks for large N, zero
    row-order-dependent striding), canonicalizes eigenvector signs deterministically, and
    returns a permutation sorting rows by (PC1, PC2, ..., row_norm2).
    """
    N, D = X.shape
    if N <= 1:
        return np.arange(N, dtype=np.int64)

    # Exact full-data mean and covariance in float64 (strictly permutation-invariant up to FP rounding;
    # batch sum uses float64 accumulation over all rows so striding never depends on input order)
    batch = 65536
    total_sum = np.zeros(D, dtype=np.float64)
    for s in range(0, N, batch):
        total_sum += X[s : min(s + batch, N)].sum(axis=0, dtype=np.float64)
    mu = total_sum / float(N)

    cov = np.zeros((D, D), dtype=np.float64)
    for s in range(0, N, batch):
        xc = X[s : min(s + batch, N)].astype(np.float64) - mu[None, :]
        cov += xc.T @ xc
    cov /= float(N)

    _, evecs = np.linalg.eigh(cov)
    # Canonical sign orientation: largest-magnitude entry positive
    keys = []
    # Tie-breaker: squared norm from mean (permutation invariant!)
    n2 = np.empty(N, dtype=np.float64)
    for s in range(0, N, batch):
        xc = X[s : min(s + batch, N)].astype(np.float64) - mu[None, :]
        n2[s : min(s + batch, N)] = np.einsum("ij,ij->i", xc, xc)
    keys.append(n2)

    n_pcs = min(3, D)
    for j in range(n_pcs - 1, -1, -1):
        v = evecs[:, D - 1 - j].copy()
        if v[int(np.argmax(np.abs(v)))] < 0:
            v = -v
        proj = np.empty(N, dtype=np.float64)
        for s in range(0, N, batch):
            xc = X[s : min(s + batch, N)].astype(np.float64) - mu[None, :]
            proj[s : min(s + batch, N)] = xc @ v
        keys.append(proj)

    return np.lexsort(tuple(keys)).astype(np.int64)


def deterministic_two_fold_split(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Seed-free, row-order-invariant 50/50 stratified parity split along canonical principal coordinates.
    """
    order = canonical_row_order(X)
    s1_idx = np.sort(order[0::2]).astype(np.int32)
    s2_idx = np.sort(order[1::2]).astype(np.int32)
    return s1_idx, s2_idx


def build_median_shell_graph(
    X: np.ndarray, k_graph: int | None = None, device: str = "auto"
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Inner-half median local-shell affinity graph:
      rho_i   = d_(1)(i)
      tau_i^2 = median_{m in [2..floor(k_graph/2)]} (d_(m)(i)^2 - rho_i^2)
      a_ij    = exp(-max(0, d_ij^2 - rho_i^2)/(2*tau_i^2) - max(0, d_ij^2 - rho_j^2)/(2*tau_j^2))
    Handles N <= 2 cleanly without NaN or empty-slice warnings.
    """
    N = X.shape[0]
    if N <= 1:
        empty_csr = sp.csr_matrix((N, N), dtype=np.float64)
        return (
            empty_csr,
            np.empty((N, 0), dtype=np.int32),
            np.empty((N, 0), dtype=np.float32),
            np.zeros(N, dtype=np.float64),
            np.ones(N, dtype=np.float64),
        )

    if k_graph is None:
        k_graph = canonical_k_graph(N)
    k_graph = max(1, min(k_graph, N - 1))
    knn_idx, knn_dist = compute_knn(X, k_graph, device=device)

    d2 = knn_dist.astype(np.float64) ** 2
    rho2 = d2[:, 0]
    if k_graph >= 2:
        inner_end = max(2, min(k_graph, max(3, k_graph // 2)))
        shells = np.maximum(0.0, d2[:, 1:inner_end] - rho2[:, None])
        tau2 = np.median(shells, axis=1)
    else:
        tau2 = rho2.copy()

    pos_tau = tau2[tau2 > 0]
    pos_rho = rho2[rho2 > 0]
    if len(pos_tau) > 0:
        eps_tau = float(np.min(pos_tau)) * 1e-6
    elif len(pos_rho) > 0:
        eps_tau = float(np.min(pos_rho)) * 1e-6
    else:
        eps_tau = 1e-12
    tau2 = np.maximum(tau2, eps_tau)

    rows = np.repeat(np.arange(N, dtype=np.int32), k_graph)
    cols = knn_idx.ravel().astype(np.int32)
    d2_flat = d2.ravel()
    term_i = np.maximum(0.0, d2_flat - rho2[rows]) / (2.0 * tau2[rows])
    term_j = np.maximum(0.0, d2_flat - rho2[cols]) / (2.0 * tau2[cols])
    w_flat = np.exp(-np.minimum(term_i + term_j, 50.0))

    W_dir = sp.csr_matrix((w_flat, (rows, cols)), shape=(N, N))
    W_sym = W_dir.maximum(W_dir.T).tocsr()
    W_sym.eliminate_zeros()
    return W_sym, knn_idx, knn_dist, np.sqrt(rho2), tau2


@njit(cache=True)
def refine_labels_markov_flow(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, labels: np.ndarray, n_iters: int = 2
) -> np.ndarray:
    """
    Zero-parameter deterministic synchronous Markov-flow boundary refinement:
    each node moves to the cluster maximizing sum_{j in N(i), lbl[j]==c} W_ij.
    """
    N = len(labels)
    cur = labels.copy()
    nxt = np.empty(N, dtype=np.int32)
    for _ in range(n_iters):
        changed = 0
        for i in range(N):
            start = indptr[i]
            end = indptr[i + 1]
            if start == end:
                nxt[i] = cur[i]
                continue
            best_c = cur[i]
            best_w = -1.0
            for e1 in range(start, end):
                c1 = cur[indices[e1]]
                seen = False
                for prev in range(start, e1):
                    if cur[indices[prev]] == c1:
                        seen = True
                        break
                if seen:
                    continue
                wsum = 0.0
                for e2 in range(e1, end):
                    if cur[indices[e2]] == c1:
                        wsum += data[e2]
                if wsum > best_w or (wsum == best_w and c1 < best_c):
                    best_w = wsum
                    best_c = c1
            nxt[i] = best_c
            if best_c != cur[i]:
                changed += 1
        cur = nxt.copy()
        if changed == 0:
            break
    return cur


@njit(cache=True)
def _uf_find(uf: np.ndarray, x: int) -> int:
    while uf[x] != x:
        uf[x] = uf[uf[x]]
        x = uf[x]
    return x


@njit(cache=True)
def _markov_escape_contraction_step(
    K: int, rows: np.ndarray, cols: np.ndarray, weights: np.ndarray, vol_c: np.ndarray, max_super: int
) -> Tuple[np.ndarray, int]:
    """
    Numba-compiled Markov-escape Borůvka contraction round.
    Each component selects its strongest escape partner argmax_b W(a,b)/vol(a), and the top half
    of pairs with single-neighbor escape >= 0.40 (or all pairs while K > max_super) are merged.
    """
    best_s = np.full(K, -1.0, dtype=np.float64)
    best_n = np.full(K, -1, dtype=np.int32)
    m = len(rows)
    for e in range(m):
        a = rows[e]
        b = cols[e]
        wv = weights[e]
        va = vol_c[a] if vol_c[a] > 1e-12 else 1e-12
        vb = vol_c[b] if vol_c[b] > 1e-12 else 1e-12
        sa = wv / va
        sb = wv / vb
        if sa > best_s[a] or (sa == best_s[a] and (best_n[a] < 0 or b < best_n[a])):
            best_s[a] = sa
            best_n[a] = b
        if sb > best_s[b] or (sb == best_s[b] and (best_n[b] < 0 or a < best_n[b])):
            best_s[b] = sb
            best_n[b] = a

    cand_a = np.empty(K, dtype=np.int32)
    cand_b = np.empty(K, dtype=np.int32)
    cand_s = np.empty(K, dtype=np.float64)
    n_cand = 0
    n_elig = 0
    for a in range(K):
        b = best_n[a]
        if b >= 0:
            if best_n[b] == a and a > b:
                continue
            cand_a[n_cand] = a
            cand_b[n_cand] = b
            cand_s[n_cand] = best_s[a]
            if best_s[a] >= 0.40:
                n_elig += 1
            n_cand += 1

    uf = np.arange(K, dtype=np.int32)
    if n_cand == 0:
        return uf, 0
    if n_elig == 0 and K <= max_super:
        return uf, 0

    order = np.argsort(-cand_s[:n_cand], kind="mergesort")
    if n_elig > 0:
        cap = n_elig if n_elig <= 4 else max(1, n_elig // 2)
    else:
        cap = max(1, n_cand // 2)

    n_merged = 0
    for idx_o in range(cap):
        i_c = order[idx_o]
        ra = _uf_find(uf, cand_a[i_c])
        rb = _uf_find(uf, cand_b[i_c])
        if ra != rb:
            if ra > rb:
                ra, rb = rb, ra
            uf[rb] = ra
            n_merged += 1

    for i in range(K):
        uf[i] = _uf_find(uf, i)
    return uf, n_merged


def build_self_stopping_flow_tree(
    W: sp.csr_matrix, X: np.ndarray | None = None, max_super: int = 512
) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """
    Multiscale Markov-Flow Supernode Tree:
    - Phase A: alternates top-half Markov-escape contraction (stopping when max single-neighbor
      escape < 0.40 and K <= max_super) with 2-step Markov-flow boundary refinement on W.
    - Phase B: exact symmetric normalized conductance W(A,B) / sqrt(vol_A * vol_B) agglomerative
      tree over the Km supernodes (preventing asymmetric chip-by-chip boundary absorption), with
      nearest Euclidean centroid linkage when remaining components are disconnected.
    """
    N = W.shape[0]
    labels = np.arange(N, dtype=np.int32)
    indptr = W.indptr.astype(np.int32)
    indices = W.indices.astype(np.int32)
    data = W.data.astype(np.float64)
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)

    prev_K = N + 1
    while True:
        uniq, labels = np.unique(labels, return_inverse=True)
        labels = labels.astype(np.int32)
        K = len(uniq)
        if K <= 2 or K >= prev_K:
            break
        prev_K = K
        R = sp.csr_matrix((np.ones(N, dtype=np.float64), (labels, np.arange(N))), shape=(K, N))
        W_c = (R @ W @ R.T).tocsr()
        W_c.setdiag(0.0)
        W_c.eliminate_zeros()
        if W_c.nnz == 0:
            break
        vol_c = np.bincount(labels, weights=deg, minlength=K).astype(np.float64)
        coo = sp.triu(W_c, k=1).tocoo()
        uf, n_merged = _markov_escape_contraction_step(
            K,
            coo.row.astype(np.int32),
            coo.col.astype(np.int32),
            coo.data.astype(np.float64),
            vol_c,
            max_super,
        )
        if n_merged == 0:
            break
        labels = uf[labels]
        labels = refine_labels_markov_flow(indptr, indices, data, labels, 2)

    uniq, micro_labels = np.unique(labels, return_inverse=True)
    micro_labels = micro_labels.astype(np.int32)
    Km = len(uniq)
    if Km <= 1:
        return micro_labels, Km, np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float64)

    R = sp.csr_matrix((np.ones(N, dtype=np.float64), (micro_labels, np.arange(N))), shape=(Km, N))
    W_m = (R @ W @ R.T).tocsr()
    W_m.setdiag(0.0)
    W_m.eliminate_zeros()
    vol_m = np.bincount(micro_labels, weights=deg, minlength=Km).astype(np.float64)
    sz_m = np.bincount(micro_labels, minlength=Km).astype(np.int64)
    cents = None
    if X is not None:
        sums = np.zeros((Km, X.shape[1]), dtype=np.float64)
        np.add.at(sums, micro_labels, X.astype(np.float64))
        cents = sums / np.maximum(sz_m[:, None], 1)

    W_dense = W_m.toarray()
    active = np.ones(Km, dtype=bool)
    comp_node = np.arange(Km, dtype=np.int32)
    merges = np.empty((Km - 1, 2), dtype=np.int32)
    merge_scores = np.empty(Km - 1, dtype=np.float64)
    next_node = Km
    n_merges = 0
    for _ in range(Km - 1):
        act_idx = np.where(active)[0]
        if len(act_idx) <= 1:
            break
        W_sub = W_dense[np.ix_(act_idx, act_idx)]
        v_sub = vol_m[act_idx]
        # Symmetric normalized conductance W(A,B)/sqrt(vol_A * vol_B) prevents giant-vs-chip cannibalism
        S_mat = W_sub / np.maximum(np.sqrt(v_sub[:, None] * v_sub[None, :]), 1e-12)
        np.fill_diagonal(S_mat, -1.0)
        fb = int(np.argmax(S_mat))
        ia_l, ib_l = fb // len(act_idx), fb % len(act_idx)
        best_sc = float(S_mat[ia_l, ib_l])
        a, b = int(act_idx[ia_l]), int(act_idx[ib_l])
        if best_sc <= 0.0:
            if cents is not None:
                c_sub = cents[act_idx]
                d2 = np.sum((c_sub[:, None, :] - c_sub[None, :, :]) ** 2, axis=2)
                np.fill_diagonal(d2, np.inf)
                fb_d = int(np.argmin(d2))
                a, b = int(act_idx[fb_d // len(act_idx)]), int(act_idx[fb_d % len(act_idx)])
            else:
                ord_s = np.argsort(sz_m[act_idx], kind="mergesort")
                a, b = int(act_idx[ord_s[0]]), int(act_idx[ord_s[1]])
            best_sc = 0.0
        if a > b:
            a, b = b, a
        merges[n_merges, 0] = comp_node[a]
        merges[n_merges, 1] = comp_node[b]
        merge_scores[n_merges] = best_sc
        n_merges += 1
        W_dense[a, :] += W_dense[b, :]
        W_dense[:, a] += W_dense[:, b]
        W_dense[a, a] = 0.0
        new_sz = sz_m[a] + sz_m[b]
        if cents is not None:
            cents[a] = (cents[a] * sz_m[a] + cents[b] * sz_m[b]) / max(new_sz, 1)
        vol_m[a] += vol_m[b]
        sz_m[a] = new_sz
        active[b] = False
        comp_node[a] = next_node
        next_node += 1

    return micro_labels, Km, merges[:n_merges], merge_scores[:n_merges]


def extract_leaves_per_node(
    n_nodes: int, merges: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Euler-tour post-order traversal giving O(1) contiguous slice [tin[v], tout[v]) per subtree."""
    n_merges = len(merges)
    n_total = n_nodes + n_merges
    left = np.full(n_total, -1, dtype=np.int32)
    right = np.full(n_total, -1, dtype=np.int32)
    for m in range(n_merges):
        v = n_nodes + m
        left[v] = merges[m, 0]
        right[v] = merges[m, 1]
    root = n_total - 1
    tin = np.zeros(n_total, dtype=np.int32)
    tout = np.zeros(n_total, dtype=np.int32)
    order = np.empty(n_nodes, dtype=np.int32)
    stack = [(root, 0)]
    cur = 0
    while stack:
        v, state = stack.pop()
        if v < n_nodes:
            tin[v] = cur
            order[cur] = v
            cur += 1
            tout[v] = cur
        elif state == 0:
            tin[v] = cur
            stack.append((v, 1))
            stack.append((right[v], 0))
            stack.append((left[v], 0))
        else:
            tout[v] = cur
    return order, tin, tout, left, right, root
