"""Core FISSURE estimator: parameter-free multiscale statistical-flow hierarchical clustering."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster
from scipy.special import ndtri

from ._graph import (
    build_median_shell_graph,
    build_self_stopping_flow_tree,
    canonical_k_graph,
    canonical_row_order,
    extract_leaves_per_node,
)
from ._knn import query_knn, resolve_device
from ._stats import (
    dw_critical_exact,
    dw_valley_between_medians,
    h_hop_mask,
    isoperimetric_ball_null_B,
    propose_connected_leaf_splits,
    schaefer_strimmer_fisher_axis,
    smooth_intrinsic_arc_length,
)

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


def _build_certified_linkage(
    X: np.ndarray, labels: np.ndarray, W_full: sp.csr_matrix
) -> np.ndarray:
    """
    Build a SciPy-compatible (K-1, 4) hierarchical linkage matrix over the K certified leaf clusters
    with strictly increasing merge heights so fcluster(..., criterion='maxclust') returns exactly k
    clusters for every 1 <= k <= K.
    """
    K = int(labels.max()) + 1
    if K <= 1:
        return np.empty((0, 4), dtype=np.float64)

    N = len(labels)
    R = sp.csr_matrix((np.ones(N, dtype=np.float64), (labels, np.arange(N))), shape=(K, N))
    W_c = (R @ W_full @ R.T).toarray()
    deg = np.asarray(W_full.sum(axis=1)).ravel()
    vol = np.bincount(labels, weights=deg, minlength=K).astype(np.float64)
    sz = np.bincount(labels, minlength=K).astype(np.int64)
    np.fill_diagonal(W_c, 0.0)

    sums = np.zeros((K, X.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, X.astype(np.float64))
    cents = sums / np.maximum(sz[:, None], 1)

    active = np.ones(K, dtype=bool)
    comp_node = np.arange(K, dtype=np.int64)
    leaf_cnt = np.ones(K, dtype=np.int64)
    linkage = np.empty((K - 1, 4), dtype=np.float64)
    next_node = K
    last_height = 0.0
    max_conn_height = 0.0
    eps_step = 1e-6

    for step in range(K - 1):
        act = np.where(active)[0]
        W_sub = W_c[np.ix_(act, act)]
        v_sub = vol[act]
        S_mat = W_sub / np.maximum(np.minimum(v_sub[:, None], v_sub[None, :]), 1e-12)
        np.fill_diagonal(S_mat, -1.0)
        fb = int(np.argmax(S_mat))
        ia_l, ib_l = fb // len(act), fb % len(act)
        best_sc = float(S_mat[ia_l, ib_l])

        if best_sc > 0.0:
            a, b = int(act[ia_l]), int(act[ib_l])
            raw_h = -math.log(min(best_sc, 1.0))
            h = max(last_height + eps_step, raw_h)
            max_conn_height = max(max_conn_height, h)
        else:
            c_sub = cents[act]
            s_sub = sz[act].astype(np.float64)
            d2 = np.sum((c_sub[:, None, :] - c_sub[None, :, :]) ** 2, axis=2)
            ward = d2 * (s_sub[:, None] * s_sub[None, :]) / np.maximum(s_sub[:, None] + s_sub[None, :], 1.0)
            np.fill_diagonal(ward, np.inf)
            fb_w = int(np.argmin(ward))
            ia_l, ib_l = fb_w // len(act), fb_w % len(act)
            a, b = int(act[ia_l]), int(act[ib_l])
            raw_h = max_conn_height + 1.0 + math.sqrt(max(float(d2[ia_l, ib_l]), 0.0))
            h = max(last_height + eps_step, raw_h)

        if a > b:
            a, b = b, a
        new_sz = sz[a] + sz[b]
        new_leaves = leaf_cnt[a] + leaf_cnt[b]
        linkage[step, 0] = float(comp_node[a])
        linkage[step, 1] = float(comp_node[b])
        linkage[step, 2] = h
        linkage[step, 3] = float(new_leaves)
        leaf_cnt[a] = new_leaves
        last_height = h

        W_c[a, :] += W_c[b, :]
        W_c[:, a] += W_c[:, b]
        W_c[a, a] = 0.0
        vol[a] += vol[b]
        cents[a] = (cents[a] * sz[a] + cents[b] * sz[b]) / max(new_sz, 1)
        sz[a] = new_sz
        active[b] = False
        comp_node[a] = next_node
        next_node += 1

    return linkage


def _megascale_voronoi_coarsen(
    X_canon: np.ndarray, n_cells: int, device: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic Voronoi micro-quantization for N > 150,000 (expects canonically ordered X_canon).
    Compresses all N points into <= n_cells unweighted micro-cell centroids via 3 Lloyd passes.
    """
    N, D = X_canon.shape
    M = min(n_cells, N)
    # Since X_canon is already sorted along canonical principal coordinates, linspace gives exact
    # deterministic, row-order-invariant initial centroids!
    seed_idx = np.linspace(0, N - 1, M, dtype=np.int64)

    if device == "cuda" and _HAS_TORCH and torch.cuda.is_available():
        dev = torch.device("cuda")
        X_t = torch.as_tensor(np.ascontiguousarray(X_canon, dtype=np.float32), device=dev)
        centroids = X_t[torch.as_tensor(seed_idx, device=dev)].clone()

        x_norm2 = (X_t * X_t).sum(dim=1)
        assign = torch.empty(N, dtype=torch.int32, device=dev)
        batch = 32768
        for _ in range(3):
            c_norm2 = (centroids * centroids).sum(dim=1)
            new_sum = torch.zeros((M, D), dtype=torch.float64, device=dev)
            new_cnt = torch.zeros(M, dtype=torch.float64, device=dev)
            for s in range(0, N, batch):
                e = min(s + batch, N)
                xb = X_t[s:e]
                best_d2 = torch.full((e - s,), float("inf"), dtype=torch.float32, device=dev)
                best_lbl = torch.zeros(e - s, dtype=torch.int64, device=dev)
                c_step = 8192
                for cs in range(0, M, c_step):
                    ce = min(cs + c_step, M)
                    d2 = x_norm2[s:e, None] + c_norm2[None, cs:ce] - 2.0 * (xb @ centroids[cs:ce].T)
                    mv, mi = torch.min(d2, dim=1)
                    imp = mv < best_d2
                    best_d2[imp] = mv[imp]
                    best_lbl[imp] = mi[imp] + cs
                assign[s:e] = best_lbl.to(torch.int32)
                new_sum.index_add_(0, best_lbl, xb.to(torch.float64))
                new_cnt.index_add_(0, best_lbl, torch.ones(e - s, dtype=torch.float64, device=dev))
            ne = new_cnt > 0
            centroids[ne] = (new_sum[ne] / new_cnt[ne, None]).to(torch.float32)

        assign_np = assign.cpu().numpy()
        uniq, inv = np.unique(assign_np, return_inverse=True)
        cents_np = centroids[torch.as_tensor(uniq, device=dev)].cpu().numpy().astype(np.float32)
        return cents_np, inv.astype(np.int32)

    X32 = np.ascontiguousarray(X_canon, dtype=np.float32)
    centroids = X32[seed_idx].copy()
    x_norm2 = np.einsum("ij,ij->i", X32, X32)
    assign = np.empty(N, dtype=np.int32)
    for _ in range(3):
        c_norm2 = np.einsum("ij,ij->i", centroids, centroids)
        new_sum = np.zeros((M, D), dtype=np.float64)
        new_cnt = np.zeros(M, dtype=np.int64)
        for s in range(0, N, 8192):
            e = min(s + 8192, N)
            d2 = x_norm2[s:e, None] + c_norm2[None, :] - 2.0 * (X32[s:e] @ centroids.T)
            lbl = np.argmin(d2, axis=1).astype(np.int32)
            assign[s:e] = lbl
            np.add.at(new_sum, lbl, X32[s:e])
            np.add.at(new_cnt, lbl, 1)
        ne = new_cnt > 0
        centroids[ne] = (new_sum[ne] / new_cnt[ne, None]).astype(np.float32)
    uniq, inv = np.unique(assign, return_inverse=True)
    return centroids[uniq].astype(np.float32), inv.astype(np.int32)


class Fissure:
    """
    FISSURE: Parameter-Free Multiscale Statistical-Flow Hierarchical Clustering.

    Discovers a statistically certified cell-type hierarchy and canonical default flat partition
    with zero resolution parameter, exact determinism and row-order invariance, resolution-limit-free
    rare population detection, and online predict(X_new) with OOD novelty scores.

    Parameters
    ----------
    device : {'auto', 'cpu', 'cuda'}, default='auto'
        Execution backend. 'auto' uses CUDA GPU when PyTorch+CUDA is available, else CPU.
    """

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self.labels_: Optional[np.ndarray] = None
        self.n_clusters_: int = 0
        self.linkage_: Optional[np.ndarray] = None
        self.stats_: Dict[str, int] = {}
        self._mean_: Optional[np.ndarray] = None
        self._X_ref: Optional[np.ndarray] = None
        self._labels_ref: Optional[np.ndarray] = None
        self._rho_ref: Optional[np.ndarray] = None
        self._tau2_ref: Optional[np.ndarray] = None
        self._k_ref: int = 15
        self._is_megascale: bool = False
        self._resolved_device: str = "cpu"

    def _fit_core(
        self, X32_canon: np.ndarray, dev: str
    ) -> Tuple[np.ndarray, sp.csr_matrix, np.ndarray, np.ndarray, int, Dict[str, int]]:
        """Core FISSURE fit on centered, canonically ordered float32 array X32_canon."""
        N, D = X32_canon.shape
        if N < 16:
            k_g = canonical_k_graph(N)
            W_full, _, _, rho, tau2 = build_median_shell_graph(X32_canon, k_graph=k_g, device=dev)
            return np.zeros(N, dtype=np.int32), W_full, rho, tau2, max(1, k_g), {
                "K": 1, "Km": 1, "n_dw": 0, "n_rare": 0, "n_div": 0, "n_rej_arc": 0
            }

        # 1. Stratified parity 2-fold split along canonical coordinate order (exact, zero RNG)
        s1_idx = np.arange(0, N, 2, dtype=np.int32)
        s2_idx = np.arange(1, N, 2, dtype=np.int32)
        X1, X2 = X32_canon[s1_idx], X32_canon[s2_idx]
        N1, N2 = len(s1_idx), len(s2_idx)

        # 2. Canonical median-shell graph + self-stopping Markov-flow supernode tree strictly on S1
        k_g = canonical_k_graph(N1)
        W1, _, _, _, _ = build_median_shell_graph(X1, k_graph=k_g, device=dev)
        deg1 = np.asarray(W1.sum(axis=1)).ravel()

        micro1, Km, merges, _ = build_self_stopping_flow_tree(W1, X=X1, max_super=512)

        # 3. Held-out S2 median-shell graph (used ONLY for Key 2 conductance/spacing) + frozen 1-NN map s2_to_s1
        W2, _, _, rho2, _ = build_median_shell_graph(X2, k_graph=k_g, device=dev)
        s2_to_s1, _ = query_knn(X1, X2, k=1, device=dev)
        s2_to_s1 = s2_to_s1[:, 0]

        def map_s1_subset_to_s2(s1_subset: np.ndarray) -> np.ndarray:
            """Map an S1-frozen node set strictly to its corresponding S2 points via frozen s2_to_s1."""
            # Fast vectorized boolean mask on S1 (O(N1) avoided via lookup on s2_to_s1 for small subsets)
            mask1 = np.zeros(N1, dtype=bool)
            mask1[s1_subset] = True
            return np.where(mask1[s2_to_s1])[0].astype(np.int32)

        M_cand = 0
        if Km > 1:
            ord_m, tin_m, tout_m, _, _, root_m = extract_leaves_per_node(Km, merges)
            pos_m = np.empty(Km, dtype=np.int32)
            pos_m[ord_m] = np.arange(Km, dtype=np.int32)
            s1_m_pos = pos_m[micro1]
            s1_ord = np.argsort(s1_m_pos, kind="mergesort")
            s1_es = s1_m_pos[s1_ord]
            tin1 = np.searchsorted(s1_es, tin_m, side="left")
            tout1 = np.searchsorted(s1_es, tout_m, side="left")

            s2_m_pos = pos_m[micro1[s2_to_s1]]
            s2_ord = np.argsort(s2_m_pos, kind="mergesort")
            s2_es = s2_m_pos[s2_ord]
            tin2 = np.searchsorted(s2_es, tin_m, side="left")
            tout2 = np.searchsorted(s2_es, tout_m, side="left")

            M_cand = sum(
                1
                for m in range(len(merges))
                if min(tout1[merges[m, 0]] - tin1[merges[m, 0]], tout1[merges[m, 1]] - tin1[merges[m, 1]]) >= 5
                and min(tout2[merges[m, 0]] - tin2[merges[m, 0]], tout2[merges[m, 1]] - tin2[merges[m, 1]]) >= 5
            )

        M_eff = max(M_cand, int(math.ceil(N1 / float(k_g))))
        alpha_per_merge = (0.5 / (math.log(max(N, 10)) ** 2)) / float(max(1, M_eff))
        scale_1hop = k_g * k_g

        def get_s1_idx(node_list: List[int]) -> np.ndarray:
            if len(node_list) == 1:
                u = node_list[0]
                return s1_ord[tin1[u] : tout1[u]]
            return np.concatenate([s1_ord[tin1[u] : tout1[u]] for u in node_list])

        def get_s2_idx(node_list: List[int]) -> np.ndarray:
            if len(node_list) == 1:
                u = node_list[0]
                return s2_ord[tin2[u] : tout2[u]]
            return np.concatenate([s2_ord[tin2[u] : tout2[u]] for u in node_list])

        ball_null_cache: Dict[tuple, Tuple[float, float]] = {}

        def test_index_pair(
            idx_a1: np.ndarray,
            idx_b1: np.ndarray,
            idx_a2: np.ndarray,
            idx_b2: np.ndarray,
            alpha_test: float,
            cache_key_b: Optional[tuple] = None,
            allow_rare_key: bool = True,
        ) -> Tuple[bool, str, float]:
            na1, nb1 = len(idx_a1), len(idx_b1)
            na2, nb2 = len(idx_a2), len(idx_b2)
            if min(na1, nb1, na2, nb2) < 5:
                return False, "small", 0.0
            if na1 > nb1:
                idx_a1, idx_b1 = idx_b1, idx_a1
                idx_a2, idx_b2 = idx_b2, idx_a2
                na1, nb1 = nb1, na1
                na2, nb2 = nb2, na2

            # Strictly S1-frozen adaptive seam collar (determined solely on S1 via phi1_ab >= 0.001):
            # Uses 2-hop collar within canonical 6*k_g^2 Moore budget (retaining cores of mid-sized
            # biological clusters) and 1-hop above; S2 points map strictly via frozen 1-NN s2_to_s1.
            pa1, pb1 = idx_a1, idx_b1
            pa2, pb2 = idx_a2, idx_b2
            W1_ab = W1[idx_a1][:, idx_b1]
            if na1 > scale_1hop and W1_ab.nnz > 0:
                cut1 = float(W1_ab.sum())
                vol1_min = min(float(deg1[idx_a1].sum()), float(deg1[idx_b1].sum()))
                phi1_ab = cut1 / max(vol1_min, 1e-12)
                if phi1_ab >= 0.001:
                    coo1 = W1_ab.tocoo()
                    W1_aa = W1[idx_a1][:, idx_a1]
                    W1_bb = W1[idx_b1][:, idx_b1]
                    ka2h = h_hop_mask(W1_aa, np.unique(coo1.row), 2)
                    kb2h = h_hop_mask(W1_bb, np.unique(coo1.col), 2)
                    if len(ka2h) + len(kb2h) <= 6 * scale_1hop:
                        ka1, kb1 = ka2h, kb2h
                    else:
                        ka1 = h_hop_mask(W1_aa, np.unique(coo1.row), 1)
                        kb1 = h_hop_mask(W1_bb, np.unique(coo1.col), 1)
                    if len(ka1) >= 10 and len(kb1) >= 10:
                        pa1, pb1 = idx_a1[ka1], idx_b1[kb1]
                        pa2 = map_s1_subset_to_s2(pa1)
                        pb2 = map_s1_subset_to_s2(pb1)
                        if min(len(pa2), len(pb2)) < 5:
                            return False, "small", 0.0

            pa1_f = pa1[:: max(1, len(pa1) // 512)]
            pb1_f = pb1[:: max(1, len(pb1) // 512)]
            Xa1_fit, Xb1_fit = X1[pa1_f], X1[pb1_f]
            w = schaefer_strimmer_fisher_axis(Xa1_fit, Xb1_fit)
            if w is None:
                return False, "zero_diff", 0.0
            za1, zb1 = Xa1_fit @ w, Xb1_fit @ w
            z_a_med, z_b_med = float(np.median(za1)), float(np.median(zb1))
            if z_b_med <= z_a_med:
                return False, "flipped", 0.0

            # One-sided separation guard on S1: rejects core-vs-annulus concentric cuts for Key 1
            is_enclosing = (float(np.mean(zb1 <= z_a_med)) >= 0.20) or (float(np.mean(za1 >= z_b_med)) >= 0.20)

            za2, zb2 = X2[pa2] @ w, X2[pb2] @ w
            z2_all = np.concatenate([za2, zb2])
            T_lin, _, _ = dw_valley_between_medians(
                np.sort(z2_all.astype(np.float64)), z_a_med, z_b_med
            )
            crit = dw_critical_exact(len(z2_all), alpha_test)

            if (not is_enclosing) and T_lin > crit:
                # Conjunction with S1-frozen Fiedler-Ordered Smooth Intrinsic Arc-Length coordinate
                # (gated strictly on S1 connectivity W1_ab.nnz > 0, never on W2!)
                if min(len(pa1), len(pb1)) >= 20 and W1_ab.nnz > 0 and (len(pa1) + len(pb1) <= 3000):
                    p1_cat = np.concatenate([pa1, pb1])
                    W1_col = W1[p1_cat][:, p1_cat].tocsr()
                    X1_col = X1[p1_cat]
                    X2_cat = np.vstack([X2[pa2], X2[pb2]])
                    s2_all, s_lo, s_hi = smooth_intrinsic_arc_length(
                        W1_col, X1_col, len(pa1), w, X2_cat, k_interp=3, device=dev
                    )
                    T_s, _, _ = dw_valley_between_medians(np.sort(s2_all), s_lo, s_hi)
                    if T_s <= crit:
                        return False, "arc_rej", T_s
                    return True, "dw", min(T_lin, T_s)
                return True, "dw", T_lin

            # Key 2 (ISO-RG): Self-calibrated opposite-tail quantile + tail-anchor Cheeger ball null
            W2_ab = W2[idx_a2][:, idx_b2]
            is_disconn = (W1_ab.nnz == 0) and (W2_ab.nnz == 0)
            if allow_rare_key and ((na2 >= 7 and nb2 >= max(4 * na2, 10 * k_g)) or (is_disconn and na2 >= 5)):
                Xa1_full = X1[idx_a1[:: max(1, na1 // 512)]]
                Xb1_full = X1[idx_b1[:: max(1, nb1 // 512)]]
                w_full = schaefer_strimmer_fisher_axis(Xa1_full, Xb1_full)
                if w_full is not None:
                    za2_f, zb2_f = X2[idx_a2] @ w_full, X2[idx_b2] @ w_full
                    med_a2 = float(np.median(za2_f))
                    med_b2 = float(np.median(zb2_f))
                    mad_a2 = 1.4826 * float(np.median(np.abs(za2_f - med_a2)))
                    mad_b2 = 1.4826 * float(np.median(np.abs(zb2_f - med_b2)))
                    # Empirical opposite-tail Gaussian-equivalent scale of bulk B (auto-calibrates heavy tails!)
                    p_tail = min(0.01, max(3.0 / float(nb2), 1e-4))
                    z_pt = float(ndtri(1.0 - p_tail))
                    tail_b = max(0.0, float(np.quantile(zb2_f, 1.0 - p_tail)) - med_b2) / max(z_pt, 1.0)
                    tail_a = max(0.0, med_a2 - float(np.quantile(za2_f, 0.10))) / 1.2815515655446004
                    scale_b = max(mad_b2, tail_b)
                    scale_sym = max(mad_a2, tail_a, scale_b)
                    if scale_b > 0.0 and scale_sym > 0.0 and math.isfinite(scale_sym):
                        sep_b = (med_b2 - med_a2) / scale_b
                        sep_sym = (med_b2 - med_a2) / scale_sym
                        z_b_hi = math.sqrt(2.0 * math.log(max(nb2, 10)))
                        z_b_lo = math.sqrt(math.log(max(nb2, 10)))
                        if sep_b >= z_b_hi and sep_sym >= z_b_lo:
                            if is_disconn:
                                return True, "iso_rare", sep_b
                            W_aa = W2[idx_a2][:, idx_a2]
                            cut_ab = float(W2_ab.sum())
                            phi_a = cut_ab / max(cut_ab + float(W_aa.sum()), 1e-12)
                            if phi_a < 0.50:
                                na_bucket = int(2 ** round(math.log2(max(8, na2))))
                                ckey = (cache_key_b, nb2, na_bucket)
                                if cache_key_b is not None and ckey in ball_null_cache:
                                    _, min_b = ball_null_cache[ckey]
                                else:
                                    W_bb = W2[idx_b2][:, idx_b2].tocsr()
                                    med_b, min_b = isoperimetric_ball_null_B(
                                        W_bb, na2, X_B=X2[idx_b2], rho_B=rho2[idx_b2], n_trials=12
                                    )
                                    if cache_key_b is not None:
                                        ball_null_cache[ckey] = (med_b, min_b)
                                if phi_a < 0.50 * min_b:
                                    return True, "iso_rare", sep_b
            return False, "merge", T_lin

        # Stage 1: Bottom-up active-cluster certification over the Km-1 supernode merges
        n_dw, n_rare, n_div, n_rej_arc = 0, 0, 0, 0
        if Km <= 1:
            # Always proceed to Stage 2 even when Phase A contracts to 1 supernode (catches overlapping 50D modes!)
            queue = [(np.arange(N1, dtype=np.int32), np.arange(N2, dtype=np.int32))]
        else:
            active_clusters: Dict[int, List[List[int]]] = {}
            for m_idx in range(len(merges)):
                v = Km + m_idx
                a, b = int(merges[m_idx, 0]), int(merges[m_idx, 1])
                ca = active_clusters.pop(a, [[a]])
                cb = active_clusters.pop(b, [[b]])

                if len(ca) == 1 and len(cb) == 1:
                    sz_a1 = sum(int(tout1[u] - tin1[u]) for u in ca[0])
                    sz_b1 = sum(int(tout1[u] - tin1[u]) for u in cb[0])
                    if min(sz_a1, sz_b1) < 5:
                        active_clusters[v] = [[v]]
                        continue
                    ck_b = (tuple(cb[0][:3]), len(cb[0])) if sz_b1 >= sz_a1 else (tuple(ca[0][:3]), len(ca[0]))
                    ok, why, _ = test_index_pair(
                        get_s1_idx(ca[0]), get_s1_idx(cb[0]),
                        get_s2_idx(ca[0]), get_s2_idx(cb[0]),
                        alpha_per_merge, ck_b, allow_rare_key=True,
                    )
                    if ok:
                        if why == "dw":
                            n_dw += 1
                        else:
                            n_rare += 1
                        active_clusters[v] = [ca[0], cb[0]]
                    else:
                        if why == "arc_rej":
                            n_rej_arc += 1
                        active_clusters[v] = [[v]]
                else:
                    idx_a_list = [get_s1_idx(cl) for cl in ca]
                    idx_b_list = [get_s1_idx(cl) for cl in cb]
                    vol_a_list = [float(deg1[idx].sum()) for idx in idx_a_list]
                    vol_b_list = [float(deg1[idx].sum()) for idx in idx_b_list]
                    all_a = np.concatenate(idx_a_list)
                    all_b = np.concatenate(idx_b_list)
                    cid_a = np.repeat(np.arange(len(ca), dtype=np.int32), [len(x) for x in idx_a_list])
                    cid_b = np.repeat(np.arange(len(cb), dtype=np.int32), [len(x) for x in idx_b_list])
                    W_ab_sub = W1[all_a][:, all_b].tocoo()
                    pair_w: Dict[Tuple[int, int], float] = {}
                    for r_i, c_i, val in zip(W_ab_sub.row, W_ab_sub.col, W_ab_sub.data):
                        key = (int(cid_a[r_i]), int(cid_b[c_i]))
                        pair_w[key] = pair_w.get(key, 0.0) + float(val)
                    ranked = [
                        (wv / max(min(vol_a_list[ia], vol_b_list[ib]), 1e-12), ia, ib)
                        for (ia, ib), wv in pair_w.items()
                    ]
                    ranked.sort(reverse=True)

                    merged_a, merged_b = set(), set()
                    new_clusters: List[List[int]] = []
                    for _, ia, ib in ranked[: min(len(ranked), 3)]:
                        if ia in merged_a or ib in merged_b:
                            continue
                        sz_a1, sz_b1 = len(idx_a_list[ia]), len(idx_b_list[ib])
                        if min(sz_a1, sz_b1) < 5:
                            new_clusters.append(ca[ia] + cb[ib])
                            merged_a.add(ia)
                            merged_b.add(ib)
                            continue
                        ck_b = (tuple(cb[ib][:3]), len(cb[ib])) if sz_b1 >= sz_a1 else (tuple(ca[ia][:3]), len(ca[ia]))
                        ok, why, _ = test_index_pair(
                            idx_a_list[ia], idx_b_list[ib],
                            get_s2_idx(ca[ia]), get_s2_idx(cb[ib]),
                            alpha_per_merge, ck_b, allow_rare_key=True,
                        )
                        if not ok:
                            if why == "arc_rej":
                                n_rej_arc += 1
                            new_clusters.append(ca[ia] + cb[ib])
                            merged_a.add(ia)
                            merged_b.add(ib)
                        else:
                            if why == "dw":
                                n_dw += 1
                            else:
                                n_rare += 1
                            break
                    for ia in range(len(ca)):
                        if ia not in merged_a:
                            new_clusters.append(ca[ia])
                    for ib in range(len(cb)):
                        if ib not in merged_b:
                            new_clusters.append(cb[ib])
                    active_clusters[v] = new_clusters

            queue = [(get_s1_idx(cl), get_s2_idx(cl)) for cl in active_clusters[root_m]]

        # Stage 2: Graph-connected Marchenko-Pastur spiked-PC divisive check on surviving leaves
        final_leaf_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        alpha_div = (0.5 / (math.log(max(N, 10)) ** 2)) / float(max(M_eff, 12 * len(queue)))

        while queue:
            idx1, idx2 = queue.pop(0)
            if len(idx1) < 40 or len(idx2) < 40:
                final_leaf_pairs.append((idx1, idx2))
                continue
            W1_leaf = W1[idx1][:, idx1].tocsr()
            props = propose_connected_leaf_splits(X1[idx1], W1_leaf, lcc_min=0.75)
            if not props:
                final_leaf_pairs.append((idx1, idx2))
                continue
            local_pos = np.full(N1, -1, dtype=np.int32)
            local_pos[idx1] = np.arange(len(idx1), dtype=np.int32)
            s2_loc = local_pos[s2_to_s1[idx2]]
            valid_s2 = s2_loc >= 0
            idx2_v, s2_loc_v = idx2[valid_s2], s2_loc[valid_s2]

            best_split, best_score = None, -1e9
            for mask_s1 in props:
                ia1, ib1 = idx1[mask_s1], idx1[~mask_s1]
                m2 = mask_s1[s2_loc_v]
                ia2, ib2 = idx2_v[m2], idx2_v[~m2]
                if min(len(ia1), len(ib1), len(ia2), len(ib2)) < 10:
                    continue
                ok, _, score = test_index_pair(ia1, ib1, ia2, ib2, alpha_div, allow_rare_key=True)
                if ok and score > best_score:
                    best_score = score
                    best_split = (ia1, ib1, ia2, ib2)
            if best_split is not None:
                ia1, ib1, ia2, ib2 = best_split
                n_div += 1
                queue.append((ia1, ia2))
                queue.append((ib1, ib2))
            else:
                final_leaf_pairs.append((idx1, idx2))

        K = len(final_leaf_pairs)
        labels1 = np.empty(N1, dtype=np.int32)
        for cid, (idx1, _) in enumerate(final_leaf_pairs):
            labels1[idx1] = cid
        labels_full = np.empty(N, dtype=np.int32)
        labels_full[s1_idx] = labels1
        labels_full[s2_idx] = labels1[s2_to_s1]

        k_full = canonical_k_graph(N)
        W_full, _, _, rho_f, tau2_f = build_median_shell_graph(X32_canon, k_graph=k_full, device=dev)

        if K > 1:
            deg = np.asarray(W_full.sum(axis=1)).ravel()
            P_full = sp.diags(np.where(deg > 1e-15, 1.0 / np.maximum(deg, 1e-15), 0.0)) @ W_full
            if K <= 512:
                Y = np.zeros((N, K), dtype=np.float32)
                Y[np.arange(N), labels_full] = 1.0
                for _ in range(3):
                    Y = P_full @ Y
                lp = np.argmax(Y, axis=1).astype(np.int32)
            else:
                Y = sp.csr_matrix((np.ones(N, dtype=np.float32), (np.arange(N), labels_full)), shape=(N, K))
                for _ in range(3):
                    Y = (P_full @ Y).tocsr()
                lp = np.asarray(Y.argmax(axis=1)).ravel().astype(np.int32)
            u = np.unique(lp)
            rm = np.zeros(int(u.max()) + 1, dtype=np.int32)
            rm[u] = np.arange(len(u), dtype=np.int32)
            labels_full = rm[lp]
            K = len(u)

        if K > 1:
            cnts = np.bincount(labels_full, minlength=K)
            first_idx = np.array([int(np.argmax(labels_full == c)) for c in range(K)], dtype=np.int64)
            order_c = np.lexsort((first_idx, -cnts))
            inv_c = np.empty(K, dtype=np.int32)
            inv_c[order_c] = np.arange(K, dtype=np.int32)
            labels_full = inv_c[labels_full]

        info = {"K": K, "Km": Km, "n_dw": n_dw, "n_rare": n_rare, "n_div": n_div, "n_rej_arc": n_rej_arc}
        return labels_full, W_full, rho_f, tau2_f, k_full, info

    def _leaf_to_coarse_map(self, n_clusters: int) -> np.ndarray:
        """
        Canonical deterministic leaf-to-coarse ID map in 0..(n_clusters - 1) ordered by descending
        coarse cluster size on the fitted reference labels. Guarantees identical IDs between
        cut(n_clusters) and predict(X_new, n_clusters) regardless of query batch composition.
        """
        if self.n_clusters_ <= 1 or n_clusters <= 1:
            return np.zeros(max(1, self.n_clusters_), dtype=np.int32)
        if n_clusters >= self.n_clusters_:
            return np.arange(self.n_clusters_, dtype=np.int32)
        raw = fcluster(self.linkage_, t=n_clusters, criterion="maxclust").astype(np.int32) - 1
        uniq = np.unique(raw)
        # Order coarse IDs canonically by descending total cell count in self.labels_
        leaf_counts = np.bincount(self.labels_, minlength=self.n_clusters_)
        coarse_counts = np.array([int(leaf_counts[raw == u].sum()) for u in uniq], dtype=np.int64)
        first_leaf = np.array([int(np.argmax(raw == u)) for u in uniq], dtype=np.int64)
        ord_u = np.lexsort((first_leaf, -coarse_counts))
        remap = np.empty(int(raw.max()) + 1, dtype=np.int32)
        for new_id, old_pos in enumerate(ord_u):
            remap[uniq[old_pos]] = new_id
        return remap[raw].astype(np.int32)

    def fit(self, X: np.ndarray) -> "Fissure":
        """Fit FISSURE clustering and multi-scale hierarchy to data matrix X (N, D)."""
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_features), got shape {X_arr.shape}.")
        if X_arr.shape[0] == 0:
            raise ValueError("Input X has 0 samples.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Input X contains NaN or Inf values.")

        dev = resolve_device(self.device)
        self._resolved_device = dev
        N, D = X_arr.shape

        # Center in float64 before casting to float32 (exact shift invariance, eliminates catastrophic cancellation!)
        batch = 65536
        total_sum = np.zeros(D, dtype=np.float64)
        for s in range(0, N, batch):
            total_sum += X_arr[s : min(s + batch, N)].sum(axis=0, dtype=np.float64)
        mean64 = total_sum / float(N)
        self._mean_ = mean64

        X32_centered = np.empty((N, D), dtype=np.float32)
        for s in range(0, N, batch):
            e = min(s + batch, N)
            X32_centered[s:e] = (X_arr[s:e].astype(np.float64) - mean64[None, :]).astype(np.float32)

        # Canonical row ordering guarantees exact 1.0000 row-order invariance across all paths!
        canon_ord = canonical_row_order(X32_centered)
        X32_canon = np.ascontiguousarray(X32_centered[canon_ord], dtype=np.float32)

        if N <= 150_000:
            labels_c, W_full, rho_f, tau2_f, k_full, info = self._fit_core(X32_canon, dev)
            labels_orig = np.empty(N, dtype=np.int32)
            labels_orig[canon_ord] = labels_c
            self.labels_ = labels_orig
            self.n_clusters_ = int(info["K"])
            self.stats_ = info
            self.linkage_ = _build_certified_linkage(X32_canon, labels_c, W_full)
            self._X_ref = X32_canon
            self._labels_ref = labels_c
            self._rho_ref = rho_f
            self._tau2_ref = tau2_f
            self._k_ref = k_full
            self._is_megascale = False
        else:
            # Megascale approximate Voronoi micro-quantization (unweighted micro-cell centroids, M <= 65,536)
            n_micro = 65_536
            cents, cell_to_micro = _megascale_voronoi_coarsen(X32_canon, n_cells=n_micro, device=dev)
            # Canonically order micro-centroids too
            c_ord = canonical_row_order(cents)
            cents_c = np.ascontiguousarray(cents[c_ord], dtype=np.float32)
            inv_c_ord = np.empty(len(c_ord), dtype=np.int32)
            inv_c_ord[c_ord] = np.arange(len(c_ord), dtype=np.int32)
            cell_to_micro_c = inv_c_ord[cell_to_micro]

            micro_labels, W_m, rho_m, tau2_m, k_m, info = self._fit_core(cents_c, dev)
            labels_c = micro_labels[cell_to_micro_c]
            K = int(info["K"])
            if K > 1:
                cnts = np.bincount(labels_c, minlength=K)
                first_idx = np.array([int(np.argmax(labels_c == c)) for c in range(K)], dtype=np.int64)
                order_k = np.lexsort((first_idx, -cnts))
                inv_k = np.empty(K, dtype=np.int32)
                inv_k[order_k] = np.arange(K, dtype=np.int32)
                labels_c = inv_k[labels_c]
                micro_labels = inv_k[micro_labels]
            labels_orig = np.empty(N, dtype=np.int32)
            labels_orig[canon_ord] = labels_c
            self.labels_ = labels_orig
            self.n_clusters_ = K
            self.stats_ = {**info, "megascale_micro_cells": int(len(cents_c))}
            self.linkage_ = _build_certified_linkage(cents_c, micro_labels, W_m)
            self._X_ref = cents_c
            self._labels_ref = micro_labels
            self._rho_ref = rho_m
            self._tau2_ref = tau2_m
            self._k_ref = k_m
            self._is_megascale = True

        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit FISSURE to X and return canonical cluster labels."""
        return self.fit(X).labels_

    def cut(self, n_clusters: int) -> np.ndarray:
        """
        Cut the discovered multi-scale hierarchy at any coarser level 1 <= n_clusters <= n_clusters_.
        Returns exactly n_clusters cluster labels in 0..(n_clusters-1) with zero refitting.
        """
        if self.labels_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit(X) first.")
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        if self.n_clusters_ <= 1 or n_clusters == 1:
            return np.zeros(len(self.labels_), dtype=np.int32)
        if n_clusters >= self.n_clusters_:
            return self.labels_.copy()
        coarse_map = self._leaf_to_coarse_map(n_clusters)
        return coarse_map[self.labels_].astype(np.int32)

    def predict_proba(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Online assignment of unseen points X_new into the frozen reference clusters without
        mutating fitted reference labels.

        Returns
        -------
        probs : ndarray of shape (N_new, n_clusters_)
            Local-shell affinity scores normalized to sum to 1 per sample.
        novelty : ndarray of shape (N_new,)
            Dimensionless out-of-distribution novelty score: max(0, d_1^2 - rho_ref^2) / (2 * tau_ref^2).
        """
        if self._X_ref is None or self._labels_ref is None or self._mean_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit(X) first.")
        X_arr = np.asarray(X_new)
        if X_arr.ndim != 2 or X_arr.shape[1] != self._X_ref.shape[1]:
            raise ValueError(
                f"Expected X_new with {self._X_ref.shape[1]} features, got shape {X_arr.shape}."
            )
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Input X_new contains NaN or Inf values.")
        if X_arr.shape[0] == 0:
            return np.empty((0, max(1, self.n_clusters_)), dtype=np.float32), np.empty((0,), dtype=np.float32)

        Xq = np.ascontiguousarray((X_arr.astype(np.float64) - self._mean_[None, :]).astype(np.float32))
        k_q = max(1, min(self._k_ref, len(self._X_ref)))
        nn_idx, nn_dist = query_knn(self._X_ref, Xq, k=k_q, device=self._resolved_device)
        d2 = nn_dist.astype(np.float64) ** 2
        rho_n = self._rho_ref[nn_idx]
        tau2_n = self._tau2_ref[nn_idx]

        novelty = np.maximum(0.0, d2[:, 0] - (rho_n[:, 0] ** 2)) / np.maximum(2.0 * tau2_n[:, 0], 1e-24)

        K = self.n_clusters_
        if K <= 1:
            return np.ones((len(Xq), 1), dtype=np.float32), novelty.astype(np.float32)

        rho_q2 = d2[:, 0:1]
        if k_q >= 2:
            inner_end = max(2, min(k_q, max(3, k_q // 2)))
            tau_q2 = np.median(np.maximum(0.0, d2[:, 1:inner_end] - rho_q2), axis=1, keepdims=True)
        else:
            tau_q2 = rho_q2.copy()
        tau_q2 = np.maximum(tau_q2, 1e-12)
        expon = np.maximum(0.0, d2 - rho_q2) / (2.0 * tau_q2) + np.maximum(0.0, d2 - rho_n ** 2) / np.maximum(
            2.0 * tau2_n, 1e-24
        )
        w = np.exp(-np.minimum(expon, 50.0))
        nbr_lbls = self._labels_ref[nn_idx]

        probs = np.zeros((len(Xq), K), dtype=np.float64)
        row_ids = np.repeat(np.arange(len(Xq), dtype=np.int32), k_q)
        np.add.at(probs, (row_ids, nbr_lbls.ravel()), w.ravel())
        row_sums = probs.sum(axis=1, keepdims=True)
        zero_rows = row_sums[:, 0] <= 1e-15
        if np.any(zero_rows):
            probs[zero_rows, nbr_lbls[zero_rows, 0]] = 1.0
            row_sums = probs.sum(axis=1, keepdims=True)
        probs /= row_sums
        return probs.astype(np.float32), novelty.astype(np.float32)

    def predict(self, X_new: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """
        Assign unseen cells X_new to frozen certified clusters (or coarser hierarchy level).
        Coarse IDs match cut(n_clusters) identically regardless of which clusters appear in X_new.
        """
        probs, _ = self.predict_proba(X_new)
        leaf_pred = np.argmax(probs, axis=1).astype(np.int32)
        if n_clusters is None or n_clusters >= self.n_clusters_ or self.n_clusters_ <= 1:
            return leaf_pred
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        if n_clusters == 1:
            return np.zeros(len(leaf_pred), dtype=np.int32)
        coarse_map = self._leaf_to_coarse_map(n_clusters)
        return coarse_map[leaf_pred].astype(np.int32)

    def novelty_score(self, X_new: np.ndarray) -> np.ndarray:
        """Compute dimensionless out-of-distribution novelty scores for unseen cells X_new."""
        _, novelty = self.predict_proba(X_new)
        return novelty


def fissure(X: np.ndarray, device: str = "auto") -> np.ndarray:
    """Functional convenience wrapper: fit FISSURE on X and return canonical cluster labels."""
    return Fissure(device=device).fit_predict(X)
