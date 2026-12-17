"""Unified statistical valley inference and Fermat-geodesic principal-curve arc-length for FISSURE."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.stats import binom


@njit(cache=True)
def _kl_bern(p_hat: float, p0: float) -> float:
    """One-sided Bernoulli KL divergence for p_hat < p0."""
    if p_hat >= p0:
        return 0.0
    if p_hat <= 0.0:
        return -math.log(max(1.0 - p0, 1e-300))
    return p_hat * math.log(p_hat / p0) + (1.0 - p_hat) * math.log((1.0 - p_hat) / (1.0 - p0))


@njit(cache=True)
def _select_s1_valley_triple_nb(
    vals: np.ndarray,
    cnts_l: np.ndarray,
    cnts_r: np.ndarray,
    ma: float,
    mb: float,
    tol: float,
) -> Tuple[bool, float, float, float, float]:
    """
    Strictly on S1: select the single 3-interval valley triple (a, b, c, d) with
    a <= ma <= b < c <= mb <= d maximizing the Laplace-buffered binomial Chernoff
    valley divergence against both flanking modes.
    """
    nq = len(vals)
    best_stat = 0.0
    ba = 0.0
    bb = 0.0
    bc = 0.0
    bd = 0.0
    found = False
    for ib in range(nq):
        vb = vals[ib]
        if vb < ma - tol or vb >= mb - tol:
            continue
        kb = cnts_l[ib]
        for ic in range(ib + 1, nq):
            vc = vals[ic]
            if vc <= ma + tol or vc > mb + tol:
                continue
            Lm = vc - vb
            if Lm <= tol:
                continue
            kc = cnts_l[ic]
            n_m = kc - kb
            if n_m < 0:
                n_m = 0
            nm_eff = float(n_m) + 1.0

            best_L = 0.0
            cand_a = 0.0
            ok_L = False
            for ia in range(ib):
                va = vals[ia]
                if va > ma + tol:
                    break
                La = vb - va
                if La <= tol:
                    continue
                n_l = kb - cnts_l[ia]
                if n_l < 3:
                    continue
                tot_l = float(n_l) + nm_eff
                p0 = Lm / (La + Lm)
                ph = nm_eff / tot_l
                if ph < p0:
                    st = tot_l * _kl_bern(ph, p0)
                    if st > best_L:
                        best_L = st
                        cand_a = va
                        ok_L = True
            if not ok_L or best_L <= best_stat:
                continue

            best_R = 0.0
            cand_d = 0.0
            ok_R = False
            for id_ in range(ic + 1, nq):
                vd = vals[id_]
                if vd < mb - tol:
                    continue
                Ld = vd - vc
                if Ld <= tol:
                    continue
                n_r = cnts_r[id_] - kc
                if n_r < 3:
                    continue
                tot_r = nm_eff + float(n_r)
                p0 = Lm / (Lm + Ld)
                ph = nm_eff / tot_r
                if ph < p0:
                    st = tot_r * _kl_bern(ph, p0)
                    if st > best_R:
                        best_R = st
                        cand_d = vd
                        ok_R = True
            if not ok_R:
                continue

            sc = best_L if best_L < best_R else best_R
            if sc > best_stat:
                best_stat = sc
                ba = cand_a
                bb = vb
                bc = vc
                bd = cand_d
                found = True
    return found, ba, bb, bc, bd


_Q_VALLEY_GRID = np.array([0.001, 0.005, 0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98, 0.995, 0.999])


def fit_s1_valley_triple(
    z1_a: np.ndarray, z1_b: np.ndarray
) -> Optional[Tuple[float, float, float, float]]:
    """Fit the single optimal 3-interval valley (a, b, c, d) strictly on S1 (scale-invariant)."""
    if len(z1_a) < 3 or len(z1_b) < 3:
        return None
    ma = float(np.median(z1_a))
    mb = float(np.median(z1_b))
    if mb <= ma:
        return None
    z1 = np.sort(np.concatenate([z1_a, z1_b]))
    vals = np.unique(
        np.concatenate(
            [np.quantile(z1_a, _Q_VALLEY_GRID), np.quantile(z1_b, _Q_VALLEY_GRID), np.linspace(ma, mb, 19)]
        )
    )
    if len(vals) < 4:
        return None
    span = float(vals[-1] - vals[0])
    if span <= 0.0:
        return None
    tol = span * 1e-12
    cnts_l = np.searchsorted(z1, vals, side="left").astype(np.int64)
    cnts_r = np.searchsorted(z1, vals, side="right").astype(np.int64)
    ok, a, b, c, d = _select_s1_valley_triple_nb(vals, cnts_l, cnts_r, ma, mb, tol)
    return (a, b, c, d) if ok else None


def eval_s2_valley_pval(
    z2_sorted: np.ndarray, quad: Optional[Tuple[float, float, float, float]]
) -> float:
    """
    Exact finite-sample, distribution-free unimodality p-value on held-out S2 for one
    S1-frozen 3-interval triple (a, b, c, d).

    Under ANY unimodal density f on R, the average density on the valley [b, c] satisfies
    f_bar([b, c]) >= min(f_bar([a, b]), f_bar([c, d])), yielding exact union-intersection
    binomial control max(BinomCDF(n_M; n_L + n_M, L_M/(L_L + L_M)),
                         BinomCDF(n_M; n_M + n_R, L_M/(L_M + L_R))).
    """
    if quad is None:
        return 1.0
    a, b, c, d = quad
    La, Lm, Ld = b - a, c - b, d - c
    if La <= 0.0 or Lm <= 0.0 or Ld <= 0.0:
        return 1.0
    ia = int(np.searchsorted(z2_sorted, a, side="left"))
    ib = int(np.searchsorted(z2_sorted, b, side="left"))
    ic = int(np.searchsorted(z2_sorted, c, side="left"))
    id_ = int(np.searchsorted(z2_sorted, d, side="right"))
    n_l = max(0, ib - ia)
    n_m = max(0, ic - ib)
    n_r = max(0, id_ - ic)
    if n_l + n_m == 0 or n_m + n_r == 0:
        return 1.0
    p_left = float(binom.cdf(n_m, n_l + n_m, Lm / (La + Lm)))
    p_right = float(binom.cdf(n_m, n_m + n_r, Lm / (Lm + Ld)))
    return max(p_left, p_right)


def schaefer_strimmer_fisher_axis(X_a: np.ndarray, X_b: np.ndarray) -> Optional[np.ndarray]:
    """
    Closed-form Schäfer-Strimmer (2005) shrunk-correlation pooled Fisher discriminant direction w*.
    Coordinate-scale equivariant and strictly data-driven (zero tuning constants).
    Uses the exact Woodbury matrix identity when n < D to avoid O(D^3) dense solves on wide matrices.
    """
    na, D = X_a.shape
    nb = X_b.shape[0]
    mu_a = X_a.mean(axis=0, dtype=np.float64)
    mu_b = X_b.mean(axis=0, dtype=np.float64)
    diff = mu_b - mu_a
    norm_d = float(np.linalg.norm(diff))
    if norm_d <= 0.0:
        return None
    Ra = X_a.astype(np.float64) - mu_a
    Rb = X_b.astype(np.float64) - mu_b
    R = np.vstack([Ra, Rb])
    n = na + nb
    if n <= 3:
        return (diff / norm_d).astype(np.float64)

    var = np.mean(R * R, axis=0)
    pos_v = var[var > 0.0]
    if len(pos_v) == 0:
        return (diff / norm_d).astype(np.float64)
    v_floor = float(np.min(pos_v)) * 1e-6
    sd = np.sqrt(np.maximum(var, v_floor))
    Z = R / sd[None, :]
    diff_std = diff / sd

    if n < D:
        G = Z @ Z.T
        diag_c = np.mean(Z * Z, axis=0)
        sum_c_all2 = float(np.sum(G * G)) / float(n * n)
        sum_c_diag2 = float(np.sum(diag_c * diag_c))
        denom = max(sum_c_all2 - sum_c_diag2, 0.0)
        z_row_n2 = np.sum(Z * Z, axis=1)
        z_row_n4 = np.sum((Z * Z) ** 2, axis=1)
        sum_z2z2_off = float(np.mean(z_row_n2 * z_row_n2 - z_row_n4))
        sum_v_off = (sum_z2z2_off - denom) / float(max(n - 1, 1))
        lam = 1.0 if denom <= 1e-15 else min(max(sum_v_off / denom, 0.0), 1.0)
        if lam >= 1.0 - 1e-15:
            w_std = diff_std
        else:
            lam_eff = max(lam, 1e-9)
            alpha_w = (1.0 - lam_eff) / (lam_eff * float(n))
            M_dual = np.eye(n, dtype=np.float64) + alpha_w * G
            Zd = Z @ diff_std
            w_std = (diff_std - alpha_w * (Z.T @ np.linalg.solve(M_dual, Zd))) / lam_eff
    else:
        C = (Z.T @ Z) / float(n)
        Z2 = Z * Z
        V_mat = ((Z2.T @ Z2) / float(n) - C * C) / float(max(n - 1, 1))
        np.fill_diagonal(V_mat, 0.0)
        C_off = C.copy()
        np.fill_diagonal(C_off, 0.0)
        denom = float(np.sum(C_off * C_off))
        lam = 1.0 if denom <= 1e-15 else min(max(float(np.sum(V_mat)) / denom, 0.0), 1.0)
        lam_eff = max(lam, 1e-9)
        C_sh = (1.0 - lam_eff) * C + lam_eff * np.eye(D, dtype=np.float64)
        w_std = np.linalg.solve(C_sh, diff_std)

    w = w_std / sd
    nw = float(np.linalg.norm(w))
    if nw <= 0.0 or not math.isfinite(nw):
        return (diff / norm_d).astype(np.float64)
    return w / nw


@njit(cache=True)
def _heap_push(hk: np.ndarray, hv: np.ndarray, size: int, key: float, val: int) -> int:
    i = size
    hk[i] = key
    hv[i] = val
    while i > 0:
        p = (i - 1) >> 1
        if hk[i] < hk[p] or (hk[i] == hk[p] and hv[i] < hv[p]):
            tk = hk[p]
            tv = hv[p]
            hk[p] = hk[i]
            hv[p] = hv[i]
            hk[i] = tk
            hv[i] = tv
            i = p
        else:
            break
    return size + 1


@njit(cache=True)
def _heap_pop(hk: np.ndarray, hv: np.ndarray, size: int) -> Tuple[float, int, int]:
    rk = hk[0]
    rv = hv[0]
    size -= 1
    if size > 0:
        hk[0] = hk[size]
        hv[0] = hv[size]
        i = 0
        while True:
            l = (i << 1) + 1
            if l >= size:
                break
            r = l + 1
            sm = l
            if r < size and (hk[r] < hk[l] or (hk[r] == hk[l] and hv[r] < hv[l])):
                sm = r
            if hk[sm] < hk[i] or (hk[sm] == hk[i] and hv[sm] < hv[i]):
                tk = hk[i]
                tv = hv[i]
                hk[i] = hk[sm]
                hv[i] = hv[sm]
                hk[sm] = tk
                hv[sm] = tv
                i = sm
            else:
                break
    return rk, rv, size


@njit(cache=True)
def _bidir_dijkstra_sub_nb(
    src: int,
    dst: int,
    ia1: np.ndarray,
    ib1: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    sub_stamp: np.ndarray,
    dist_f: np.ndarray,
    dist_b: np.ndarray,
    par_f: np.ndarray,
    par_b: np.ndarray,
    stamp_f: np.ndarray,
    stamp_b: np.ndarray,
    hk_f: np.ndarray,
    hv_f: np.ndarray,
    hk_b: np.ndarray,
    hv_b: np.ndarray,
    stamp_arr: np.ndarray,
) -> np.ndarray:
    """
    Exact deterministic bidirectional Dijkstra shortest path restricted to the induced subgraph
    ia1 union ib1 using timestamped preallocated workspace (zero CSR slicing or heap allocation).
    Returns global S1 vertex indices [src, ..., dst], or empty array if disconnected.
    """
    st_a = stamp_arr[0] + 1
    st_b = st_a + 1
    stamp_arr[0] = st_b
    for i in range(len(ia1)):
        sub_stamp[ia1[i]] = st_a
    for i in range(len(ib1)):
        sub_stamp[ib1[i]] = st_b

    # Fast check for any positive-weight cross-edge between ia1 and ib1
    has_cross = False
    if len(ia1) <= len(ib1):
        for i in range(len(ia1)):
            u = ia1[i]
            for e in range(indptr[u], indptr[u + 1]):
                if sub_stamp[indices[e]] == st_b:
                    has_cross = True
                    break
            if has_cross:
                break
    else:
        for i in range(len(ib1)):
            u = ib1[i]
            for e in range(indptr[u], indptr[u + 1]):
                if sub_stamp[indices[e]] == st_a:
                    has_cross = True
                    break
            if has_cross:
                break
    if not has_cross:
        return np.empty(0, dtype=np.int32)

    if src == dst:
        out = np.empty(1, dtype=np.int32)
        out[0] = src
        return out

    stamp_f[src] = st_a
    dist_f[src] = 0.0
    par_f[src] = -1
    stamp_b[dst] = st_a
    dist_b[dst] = 0.0
    par_b[dst] = -1

    sz_f = _heap_push(hk_f, hv_f, 0, 0.0, src)
    sz_b = _heap_push(hk_b, hv_b, 0, 0.0, dst)
    best_d = np.inf
    meet = -1

    while sz_f > 0 and sz_b > 0:
        if hk_f[0] + hk_b[0] >= best_d:
            break
        if hk_f[0] <= hk_b[0]:
            du, u, sz_f = _heap_pop(hk_f, hv_f, sz_f)
            if du > dist_f[u]:
                continue
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                sv = sub_stamp[v]
                if sv != st_a and sv != st_b:
                    continue
                nd = du + data[e]
                if stamp_f[v] != st_a or nd < dist_f[v] or (nd == dist_f[v] and du < nd and u < par_f[v]):
                    stamp_f[v] = st_a
                    dist_f[v] = nd
                    par_f[v] = u
                    sz_f = _heap_push(hk_f, hv_f, sz_f, nd, v)
                    if stamp_b[v] == st_a:
                        tot = nd + dist_b[v]
                        if tot < best_d or (tot == best_d and v < meet):
                            best_d = tot
                            meet = v
        else:
            du, u, sz_b = _heap_pop(hk_b, hv_b, sz_b)
            if du > dist_b[u]:
                continue
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                sv = sub_stamp[v]
                if sv != st_a and sv != st_b:
                    continue
                nd = du + data[e]
                if stamp_b[v] != st_a or nd < dist_b[v] or (nd == dist_b[v] and du < nd and u < par_b[v]):
                    stamp_b[v] = st_a
                    dist_b[v] = nd
                    par_b[v] = u
                    sz_b = _heap_push(hk_b, hv_b, sz_b, nd, v)
                    if stamp_f[v] == st_a:
                        tot = dist_f[v] + nd
                        if tot < best_d or (tot == best_d and v < meet):
                            best_d = tot
                            meet = v

    if meet < 0 or not math.isfinite(best_d):
        return np.empty(0, dtype=np.int32)

    len_f = 0
    cur = meet
    while cur != -1:
        len_f += 1
        cur = par_f[cur]
    len_b = 0
    cur = par_b[meet]
    while cur != -1:
        len_b += 1
        cur = par_b[cur]

    path = np.empty(len_f + len_b, dtype=np.int32)
    cur = meet
    idx = len_f - 1
    while cur != -1:
        path[idx] = cur
        cur = par_f[cur]
        idx -= 1
    cur = par_b[meet]
    idx = len_f
    while cur != -1:
        path[idx] = cur
        cur = par_b[cur]
        idx += 1
    return path


@njit(cache=True)
def _project_polyline_nb(
    X: np.ndarray, knots: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project rows of X onto the unclamped-end-ray Euclidean polyline defined by `knots`.
    Returns (s [n], r_perp [n], s_knots [K]).
    """
    n, D = X.shape
    K = knots.shape[0]
    n_seg = K - 1
    segs = np.empty((n_seg, D), dtype=np.float64)
    seg_l = np.empty(n_seg, dtype=np.float64)
    seg_l2 = np.empty(n_seg, dtype=np.float64)
    s_knots = np.empty(K, dtype=np.float64)
    s_knots[0] = 0.0
    for k in range(n_seg):
        l2 = 0.0
        for d in range(D):
            sd = knots[k + 1, d] - knots[k, d]
            segs[k, d] = sd
            l2 += sd * sd
        seg_l2[k] = l2
        sl = math.sqrt(l2)
        seg_l[k] = sl
        s_knots[k + 1] = s_knots[k] + sl

    s_out = np.empty(n, dtype=np.float64)
    r_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        best_d2 = np.inf
        best_s = 0.0
        for k in range(n_seg):
            dot = 0.0
            for d in range(D):
                dot += (X[i, d] - knots[k, d]) * segs[k, d]
            t = dot / seg_l2[k]
            if n_seg == 1:
                pass
            elif k == 0:
                if t > 1.0:
                    t = 1.0
            elif k == n_seg - 1:
                if t < 0.0:
                    t = 0.0
            else:
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            d2 = 0.0
            for d in range(D):
                res = (X[i, d] - knots[k, d]) - t * segs[k, d]
                d2 += res * res
            if d2 < best_d2:
                best_d2 = d2
                best_s = s_knots[k] + t * seg_l[k]
        s_out[i] = best_s
        r_out[i] = math.sqrt(max(best_d2, 0.0))
    return s_out, r_out, s_knots


def _dedup_knots(knots: np.ndarray) -> Optional[np.ndarray]:
    """Drop degenerate near-coincident interior knots while always preserving both endpoints."""
    K = len(knots)
    if K < 2:
        return None
    seg_l = np.linalg.norm(knots[1:] - knots[:-1], axis=1)
    total_l = float(np.sum(seg_l))
    if total_l <= 0.0:
        return None
    min_seg = 1e-3 * total_l / float(K)
    keep = [0]
    for k in range(1, K - 1):
        if float(np.linalg.norm(knots[k] - knots[keep[-1]])) > min_seg:
            keep.append(k)
    if float(np.linalg.norm(knots[-1] - knots[keep[-1]])) <= min_seg and len(keep) > 1:
        keep[-1] = K - 1
    else:
        keep.append(K - 1)
    if len(keep) < 2:
        return None
    out = np.ascontiguousarray(knots[keep], dtype=np.float64)
    if float(np.min(np.linalg.norm(out[1:] - out[:-1], axis=1))) <= 0.0:
        return None
    return out


class GeodesicWorkspace:
    """Reusable preallocated scratch buffers for bidirectional Dijkstra on a fixed S1 graph."""

    def __init__(self, n_nodes: int, nnz: int) -> None:
        heap_cap = max(int(nnz) + 4, 2 * n_nodes + 4)
        self.sub_stamp = np.zeros(n_nodes, dtype=np.int64)
        self.dist_f = np.empty(n_nodes, dtype=np.float64)
        self.dist_b = np.empty(n_nodes, dtype=np.float64)
        self.par_f = np.empty(n_nodes, dtype=np.int32)
        self.par_b = np.empty(n_nodes, dtype=np.int32)
        self.stamp_f = np.zeros(n_nodes, dtype=np.int64)
        self.stamp_b = np.zeros(n_nodes, dtype=np.int64)
        self.hk_f = np.empty(heap_cap, dtype=np.float64)
        self.hv_f = np.empty(heap_cap, dtype=np.int32)
        self.hk_b = np.empty(heap_cap, dtype=np.float64)
        self.hv_b = np.empty(heap_cap, dtype=np.int32)
        self.stamp_arr = np.zeros(1, dtype=np.int64)


def fermat_principal_curve_arclength(
    W1: sp.csr_matrix,
    C1: sp.csr_matrix,
    X1_64: np.ndarray,
    ia1: np.ndarray,
    ib1: np.ndarray,
    X2_sub64: np.ndarray,
    ws: GeodesicWorkspace,
    q_tube: float = 0.25,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Isometric central-tube arc-length projection along a Fermat-geodesic-initialized
    Hastie-Stuetzle (1989) principal curve, evaluated identically across all connected pairs.

    1. Picks canonical centroid-nearest points (sample medoids) x_A in A_1 and x_B in B_1 (tie-break by S1 index).
    2. Traces the exact shortest Fermat geodesic (edge cost d_uv^2, alpha = 2) on the induced
       subgraph W1[A_1 U B_1] via bidirectional Dijkstra. Returns None if disconnected (caller
       certifies directly along the Fisher axis w*).
    3. Denoises interior vertices via W1-weighted subgraph averaging (pinning x_A in A_1 and
       x_B in B_1), applies 4 passes of endpoint-pinned 1D Laplacian smoothing, and resamples
       K <= 21 knots at equal Euclidean arc length (eliminating equal-count knot erasure on
       imbalanced pairs and 2-to-1 spectral folding on closed loops).
    4. Runs 2 iterations of Hastie-Stuetzle (1989) principal-curve refinement over the median
       inner tube (r_perp <= max(q_0.50(r_A), q_0.50(r_B))), pulling knots to local cross-section
       centroids while keeping the two endpoint knots confined to their own side's bin mean (when >= 3 points) and preserving single-arc topology.
    5. Restricts the 1D density check to the S1-frozen central quartile tube
       r_perp(x) <= max(q_0.25(r_A), q_0.25(r_B)) on the unclamped Euclidean polyline.
    """
    na1 = len(ia1)
    nb1 = len(ib1)
    m1 = na1 + nb1
    D = X1_64.shape[1]

    Xa = X1_64[ia1]
    Xb = X1_64[ib1]
    mu_a = Xa.mean(axis=0)
    mu_b = Xb.mean(axis=0)
    da = Xa - mu_a[None, :]
    db = Xb - mu_b[None, :]
    src = int(ia1[int(np.lexsort((ia1, np.einsum("ij,ij->i", da, da)))[0])])
    dst = int(ib1[int(np.lexsort((ib1, np.einsum("ij,ij->i", db, db)))[0])])

    path = _bidir_dijkstra_sub_nb(
        src, dst, ia1, ib1,
        C1.indptr.astype(np.int32, copy=False),
        C1.indices.astype(np.int32, copy=False),
        C1.data,
        ws.sub_stamp, ws.dist_f, ws.dist_b, ws.par_f, ws.par_b,
        ws.stamp_f, ws.stamp_b, ws.hk_f, ws.hv_f, ws.hk_b, ws.hv_b,
        ws.stamp_arr,
    )
    if len(path) < 2:
        return None

    # sub_stamp currently holds st_a for ia1 and st_b for ib1 from _bidir_dijkstra_sub_nb
    st_b = int(ws.stamp_arr[0])
    st_a = st_b - 1
    sub_stamp = ws.sub_stamp
    w_indptr = W1.indptr
    w_indices = W1.indices
    w_data = W1.data

    mp = len(path)
    pts = np.empty((mp, D), dtype=np.float64)
    for j in range(mp):
        v = int(path[j])
        lo, hi = int(w_indptr[v]), int(w_indptr[v + 1])
        acc = X1_64[v].copy()
        wsum = 1.0
        if hi > lo:
            nbs = w_indices[lo:hi]
            ws_v = w_data[lo:hi]
            sv = sub_stamp[nbs]
            if j == 0:
                mask = sv == st_a
            elif j == mp - 1:
                mask = sv == st_b
            else:
                mask = (sv == st_a) | (sv == st_b)
            if np.any(mask):
                acc += ws_v[mask] @ X1_64[nbs[mask]]
                wsum += float(ws_v[mask].sum())
        pts[j] = acc / wsum

    if mp >= 3:
        for _ in range(4):
            nxt = pts.copy()
            nxt[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
            pts = nxt

    seg_l = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    total_l = float(np.sum(seg_l))
    if total_l <= 0.0:
        return None
    cum = np.concatenate([[0.0], np.cumsum(seg_l)])

    K_res = min(21, max(2, mp))
    s_tgt = np.linspace(0.0, total_l, K_res)
    knots = np.empty((K_res, D), dtype=np.float64)
    knots[0] = pts[0]
    knots[-1] = pts[-1]
    j = 0
    for k in range(1, K_res - 1):
        st = s_tgt[k]
        while j < mp - 2 and cum[j + 1] < st:
            j += 1
        dl = cum[j + 1] - cum[j]
        if dl > 0.0:
            knots[k] = pts[j] + ((st - cum[j]) / dl) * (pts[j + 1] - pts[j])
        else:
            knots[k] = pts[j]

    knots = _dedup_knots(knots)
    if knots is None:
        return None

    X1_sub = np.ascontiguousarray(np.vstack([Xa, Xb]), dtype=np.float64)
    is_a = np.zeros(m1, dtype=np.bool_)
    is_a[:na1] = True

    # Two iterations of Hastie-Stuetzle (1989) median-tube principal-curve refinement
    for _ in range(2):
        s1, r1, sk = _project_polyline_nb(X1_sub, knots)
        r_loc = max(float(np.quantile(r1[:na1], 0.50)), float(np.quantile(r1[na1:], 0.50)))
        in_r = r1 <= r_loc
        K = len(knots)
        new_k = knots.copy()
        for k in range(K):
            lo = -np.inf if k == 0 else 0.5 * (sk[k - 1] + sk[k])
            hi = np.inf if k == K - 1 else 0.5 * (sk[k] + sk[k + 1])
            mk = in_r & (s1 >= lo) & (s1 <= hi)
            if k == 0:
                mk &= is_a
            elif k == K - 1:
                mk &= ~is_a
            if int(mk.sum()) >= 3:
                new_k[k] = X1_sub[mk].mean(axis=0)
        refined = _dedup_knots(new_k)
        if refined is None:
            break
        knots = refined

    s1, r1, _ = _project_polyline_nb(X1_sub, knots)
    s2, r2, _ = _project_polyline_nb(X2_sub64, knots)
    r_thr = max(float(np.quantile(r1[:na1], q_tube)), float(np.quantile(r1[na1:], q_tube)))
    return s1[:na1][r1[:na1] <= r_thr], s1[na1:][r1[na1:] <= r_thr], s2[r2 <= r_thr]
