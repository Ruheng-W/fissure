"""Statistical certification kernels for FISSURE."""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from numba import njit

from ._knn import query_knn

# Empirical Uniform[0,1] 99th-percentile quantiles for the factorized exact-interior dyadic
# Dumbgen-Walther valley statistic (monotone-enveloped from 140,000 Monte Carlo draws),
# paired with the unit-slope sqrt(log(1/alpha)) tail extrapolation for min(best_L, best_R).
_DW_Q99_TABLE = (
    (16, 1.05),
    (32, 1.54),
    (64, 1.55),
    (128, 1.56),
    (256, 1.57),
    (1024, 1.61),
    (4096, 1.64),
)


def dw_critical_exact(m: int, alpha: float) -> float:
    """Calibrated Uniform[0,1] critical value with sqrt(log(1/alpha)) min-flank tail."""
    lm = math.log2(max(16, m))
    if m <= 16:
        q99 = _DW_Q99_TABLE[0][1]
    elif m >= 4096:
        # Gentle logarithmic growth above 4096 (0.015 per doubling, matching 1024->4096 slope)
        q99 = _DW_Q99_TABLE[-1][1] + 0.015 * (lm - 12.0)
    else:
        q99 = _DW_Q99_TABLE[-1][1]
        for i in range(len(_DW_Q99_TABLE) - 1):
            m0, q0 = _DW_Q99_TABLE[i]
            m1, q1 = _DW_Q99_TABLE[i + 1]
            l0, l1 = math.log2(m0), math.log2(m1)
            if l0 <= lm <= l1:
                q99 = q0 + ((lm - l0) / (l1 - l0)) * (q1 - q0)
                break
    alpha_c = max(min(alpha, 0.01), 1e-15)
    return q99 + max(0.0, math.sqrt(math.log(1.0 / alpha_c)) - math.sqrt(math.log(100.0)))


@njit(cache=True)
def _kl_bern(p_hat: float, p0: float) -> float:
    if p_hat <= 0.0:
        return math.log(1.0 / max(1.0 - p0, 1e-15))
    if p_hat >= 1.0:
        return math.log(1.0 / max(p0, 1e-15))
    return p_hat * math.log(p_hat / max(p0, 1e-15)) + (1.0 - p_hat) * math.log(
        (1.0 - p_hat) / max(1.0 - p0, 1e-15)
    )


@njit(cache=True)
def _signed_binom_lrt(n_flank: int, n_val: int, p0_flank: float) -> float:
    n_tot = n_flank + n_val
    if n_tot <= 0 or p0_flank <= 1e-12 or p0_flank >= 1.0 - 1e-12:
        return -1e9
    p_hat = n_flank / n_tot
    if p_hat <= p0_flank:
        return 0.0
    return math.sqrt(max(0.0, 2.0 * n_tot * _kl_bern(p_hat, p0_flank)))


@njit(cache=True)
def _build_dyadic_anchors(m: int) -> np.ndarray:
    """Dyadic + 20-quantile order-statistic anchor grid."""
    if m <= 44:
        return np.arange(m, dtype=np.int32)
    tmp = np.empty(128, dtype=np.int32)
    cnt = 0
    tmp[cnt] = 0
    cnt += 1
    p = 1
    while p < m - 1:
        tmp[cnt] = p
        cnt += 1
        if p >= 4 and int(p * 1.5) < m - 1:
            tmp[cnt] = int(p * 1.5)
            cnt += 1
        p *= 2
    tmp[cnt] = m - 1
    cnt += 1
    p = 1
    while p < m - 1:
        tmp[cnt] = m - 1 - p
        cnt += 1
        p *= 2
    n_q = 20
    for i in range(1, n_q):
        tmp[cnt] = int(round(i * (m - 1) / n_q))
        cnt += 1
    arr = np.sort(tmp[:cnt])
    uniq = np.empty(cnt, dtype=np.int32)
    u = 0
    for i in range(cnt):
        if i == 0 or arr[i] != arr[i - 1]:
            uniq[u] = arr[i]
            u += 1
    return uniq[:u]


@njit(cache=True)
def dw_valley_between_medians(
    z_sorted: np.ndarray, z_lo_bound: float, z_hi_bound: float
) -> Tuple[float, float, float]:
    """
    Scale-invariant factorized exact-interior dyadic Dumbgen-Walther (2008) multiscale valley test
    restricted to valleys whose midpoint lies between S1 medians [z_lo_bound, z_hi_bound].
    Returns (T_dw, barrier_nats, z_valley_mid).
    """
    m = len(z_sorted)
    if m < 8:
        return -1e9, 0.0, 0.0
    span = z_sorted[m - 1] - z_sorted[0]
    if span <= 0.0 or not math.isfinite(span):
        return -1e9, 0.0, 0.0
    # Normalize to [0, 1] for exact scale invariance down to machine subnormals
    z0 = z_sorted[0]
    inv_span = 1.0 / span
    z_norm = (z_sorted - z0) * inv_span
    lo_n = (z_lo_bound - z0) * inv_span
    hi_n = (z_hi_bound - z0) * inv_span

    anchors = _build_dyadic_anchors(m)
    G = len(anchors)
    best_T = -1e9
    best_bar = 0.0
    best_mid_n = 0.5 * (lo_n + hi_n)
    for bi in range(1, G - 2):
        rb = anchors[bi]
        zb = z_norm[rb]
        for ci in range(bi + 1, G - 1):
            rc = anchors[ci]
            zc = z_norm[rc]
            w_v = zc - zb
            if w_v <= 1e-12:
                continue
            mid = 0.5 * (zb + zc)
            if mid < lo_n or mid > hi_n:
                continue
            n_v = rc - rb - 1
            f_v = (n_v + 0.5) / w_v
            best_L = -1e9
            f_l_best = f_v
            for ai in range(0, bi):
                ra = anchors[ai]
                za = z_norm[ra]
                w_l = zb - za
                if w_l <= 1e-12:
                    continue
                n_l = rb - ra - 1
                if n_l <= 0:
                    continue
                p0_l = w_l / (w_l + w_v)
                s_lv = (rc - ra) / float(m)
                val = _signed_binom_lrt(n_l, n_v, p0_l) - math.sqrt(
                    2.0 * math.log(math.e / max(s_lv, 1e-12))
                )
                if val > best_L:
                    best_L = val
                    f_l_best = n_l / w_l
            if best_L <= best_T:
                continue
            best_R = -1e9
            f_r_best = f_v
            for di in range(ci + 1, G):
                rd = anchors[di]
                zd = z_norm[rd]
                w_r = zd - zc
                if w_r <= 1e-12:
                    continue
                n_r = rd - rc - 1
                if n_r <= 0:
                    continue
                p0_r = w_r / (w_r + w_v)
                s_rv = (rd - rb) / float(m)
                val = _signed_binom_lrt(n_r, n_v, p0_r) - math.sqrt(
                    2.0 * math.log(math.e / max(s_rv, 1e-12))
                )
                if val > best_R:
                    best_R = val
                    f_r_best = n_r / w_r
            score = best_L if best_L < best_R else best_R
            if score > best_T:
                best_T = score
                f_min_flank = f_l_best if f_l_best < f_r_best else f_r_best
                best_bar = math.log(max(f_min_flank / max(f_v, 1e-15), 1.0))
                best_mid_n = mid
    return best_T, best_bar, z0 + best_mid_n * span


def schaefer_strimmer_fisher_axis(X_a: np.ndarray, X_b: np.ndarray) -> Optional[np.ndarray]:
    """
    Scale-equivariant Schäfer-Strimmer (2005) closed-form MSE-optimal shrunk correlation
    Fisher discriminant axis (zero hyperparameters, exact coordinate-scale equivariance).
    """
    _, D = X_a.shape
    mu_a = X_a.mean(axis=0, dtype=np.float64)
    mu_b = X_b.mean(axis=0, dtype=np.float64)
    diff = mu_b - mu_a
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= 0.0 or not math.isfinite(diff_norm):
        return None
    R = np.vstack([X_a.astype(np.float64) - mu_a, X_b.astype(np.float64) - mu_b])
    n = R.shape[0]
    if n <= 3:
        return diff / diff_norm
    var = np.mean(R * R, axis=0)
    pos_v = var[var > 0]
    if len(pos_v) == 0:
        return diff / diff_norm
    v_floor = float(np.min(pos_v)) * 1e-6
    sd = np.sqrt(np.maximum(var, v_floor))
    Z = R / sd[None, :]
    C = (Z.T @ Z) / n
    Z2 = Z * Z
    V_mat = ((Z2.T @ Z2) / n - C * C) / max(n - 1, 1)
    np.fill_diagonal(V_mat, 0.0)
    C_off = C.copy()
    np.fill_diagonal(C_off, 0.0)
    denom = float(np.sum(C_off * C_off))
    lam = 1.0 if denom <= 1e-15 else min(max(float(np.sum(V_mat)) / denom, 0.0), 1.0)
    C_shrunk = (1.0 - lam) * C
    C_shrunk[np.diag_indices(D)] = 1.0 + 1e-9
    rhs = diff / sd
    try:
        u = np.linalg.solve(C_shrunk, rhs)
    except np.linalg.LinAlgError:
        u = rhs
    w = u / sd
    wn = float(np.linalg.norm(w))
    if wn <= 0.0 or not math.isfinite(wn):
        w = diff
        wn = diff_norm
    w = w / wn
    if float(np.dot(w, diff)) < 0:
        w = -w
    return w


def h_hop_mask(W_sub: sp.csr_matrix, seam_local: np.ndarray, h: int = 1) -> np.ndarray:
    """Return local indices within h hops of seam_local inside W_sub."""
    n = W_sub.shape[0]
    mask = np.zeros(n, dtype=np.float32)
    mask[seam_local] = 1.0
    for _ in range(h):
        nxt = W_sub @ mask
        mask = np.where((mask > 0) | (nxt > 0), 1.0, 0.0).astype(np.float32)
    return np.where(mask > 0)[0]


def _deterministic_v0(n: int) -> np.ndarray:
    """Deterministic, zero-RNG starting vector for ARPACK eigsh (orthogonal to constant vector)."""
    t = np.linspace(0.0, math.pi, n, dtype=np.float64)
    v0 = np.cos(t) + 0.37 * np.cos(2.0 * t)
    nrm = float(np.linalg.norm(v0))
    return v0 / max(nrm, 1e-12)


def smooth_intrinsic_arc_length(
    W1_col: Optional[sp.csr_matrix],
    X1_col: np.ndarray,
    na1: int,
    w_axis: np.ndarray,
    X2_col: np.ndarray,
    k_interp: int = 3,
    device: str = "auto",
) -> Tuple[np.ndarray, float, float]:
    """
    S1-frozen Fiedler-Ordered Smooth Intrinsic Arc-Length coordinate in full R^D
    with deterministic eigsh initialization and anti-chord-shortening arc steps.
    """
    m1, D = X1_col.shape
    K = min(13, max(4, int(math.sqrt(max(m1, 16)) / 2.0)))
    K = min(K, max(3, m1 // 15))

    order_vals = None
    if m1 >= 24 and W1_col is not None:
        n_comp, _ = sp.csgraph.connected_components(W1_col, directed=False)
        if n_comp == 1:
            try:
                deg = np.asarray(W1_col.sum(axis=1)).ravel()
                d_is = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
                L_sym = sp.eye(m1, format="csr") - (sp.diags(d_is) @ W1_col @ sp.diags(d_is))
                L_sym = 0.5 * (L_sym + L_sym.T)
                if m1 <= 140:
                    _, evecs = np.linalg.eigh(L_sym.toarray())
                    phi2 = d_is * evecs[:, 1]
                else:
                    evals, evecs = eigsh(
                        L_sym, k=2, which="SM", v0=_deterministic_v0(m1), tol=1e-4, maxiter=400
                    )
                    phi2 = d_is * evecs[:, int(np.argsort(evals)[1])]
                if float(np.median(phi2[na1:])) < float(np.median(phi2[:na1])):
                    phi2 = -phi2
                order_vals = phi2
            except Exception:
                order_vals = None
    if order_vals is None:
        order_vals = X1_col.astype(np.float64) @ w_axis

    ord1 = np.argsort(order_vals, kind="mergesort")
    edges = np.linspace(0, m1, K + 1, dtype=np.int32)
    knots = np.empty((K, D), dtype=np.float64)
    slices = []
    for k in range(K):
        sl = ord1[edges[k] : edges[k + 1]]
        slices.append(sl)
        knots[k] = X1_col[sl].mean(axis=0, dtype=np.float64)

    projs = []
    spans = np.empty(K, dtype=np.float64)
    for k in range(K):
        if k == 0:
            tk = knots[1] - knots[0]
        elif k == K - 1:
            tk = knots[-1] - knots[-2]
        else:
            tk = knots[k + 1] - knots[k - 1]
        tn = float(np.linalg.norm(tk))
        if tn > 0.0:
            tk = tk / tn
        pk = (X1_col[slices[k]].astype(np.float64) - knots[k][None, :]) @ tk
        projs.append(pk)
        spans[k] = math.sqrt(12.0) * float(np.std(pk))

    chord_len = np.linalg.norm(knots[1:] - knots[:-1], axis=1)
    span_len = 0.5 * (spans[:-1] + spans[1:])
    seg_len = np.maximum(chord_len, span_len)
    cum_L = np.concatenate([[0.0], np.cumsum(seg_len)])

    s1 = np.empty(m1, dtype=np.float64)
    for k in range(K):
        s1[slices[k]] = cum_L[k] + projs[k]

    k_use = min(k_interp, m1)
    nn_idx, nn_dist = query_knn(X1_col, X2_col, k=k_use, device=device)
    sigma = np.maximum(nn_dist[:, -1:], 1e-12)
    wts = np.exp(-0.5 * (nn_dist / sigma) ** 2)
    wts /= np.maximum(wts.sum(axis=1, keepdims=True), 1e-12)
    s2 = np.sum(wts * s1[nn_idx], axis=1)

    s_lo, s_hi = float(np.median(s1[:na1])), float(np.median(s1[na1:]))
    if s_hi < s_lo:
        s_lo, s_hi = s_hi, s_lo
    return s2, s_lo, s_hi


def isoperimetric_ball_null_B(
    W_B: sp.csr_matrix,
    n_a: int,
    X_B: Optional[np.ndarray] = None,
    rho_B: Optional[np.ndarray] = None,
    n_trials: int = 12,
) -> Tuple[float, float]:
    """
    Self-calibrated empirical Cheeger isoperimetric conductance profile Phi_B(n_a)
    measured strictly inside bulk B, anchoring at:
      (1) B's 2-sweep graph-diameter endpoints (calibrating 1D trajectories & manifolds),
      (2) B's farthest Euclidean-radius & sparsest-spacing tail points (calibrating heavy tails),
      (3) stratified degree-ordered anchors across B.
    Returns (median_phi, min_phi).
    """
    n_b = W_B.shape[0]
    if n_b <= n_a + 4:
        return 1.0, 1.0
    deg = np.asarray(W_B.sum(axis=1)).ravel()
    s0 = int(np.argmin(deg))
    d1 = dijkstra(W_B, directed=False, indices=s0, unweighted=True)
    fin1 = np.where(np.isfinite(d1))[0]
    if len(fin1) > 1:
        e1 = int(fin1[np.argmax(d1[fin1])])
        d2 = dijkstra(W_B, directed=False, indices=e1, unweighted=True)
        fin2 = np.where(np.isfinite(d2))[0]
        e2 = int(fin2[np.argmax(d2[fin2])])
        anchors = [e1, e2, s0]
    else:
        anchors = [s0]
    if X_B is not None:
        med_B = np.median(X_B.astype(np.float64), axis=0)
        rad2 = np.sum((X_B.astype(np.float64) - med_B[None, :]) ** 2, axis=1)
        anchors.extend(np.argsort(-rad2, kind="mergesort")[:3].tolist())
    if rho_B is not None:
        anchors.extend(np.argsort(-rho_B, kind="mergesort")[:3].tolist())
    ord_d = np.argsort(deg, kind="mergesort")
    anchors.extend([int(x) for x in ord_d[np.linspace(0, n_b - 1, 4, dtype=np.int32)]])
    anc = list(dict.fromkeys(anchors))[:n_trials]

    indptr, indices, data = W_B.indptr, W_B.indices, W_B.data
    phis = []
    for start in anc:
        in_ball = np.zeros(n_b, dtype=bool)
        in_ball[start] = True
        ball_sz = 1
        aff = {}
        heap = []
        vol_u = float(deg[start])
        w_int = 0.0
        for e in range(indptr[start], indptr[start + 1]):
            j = int(indices[e])
            if j != start:
                aff[j] = float(data[e])
                heapq.heappush(heap, (-aff[j], j))
        while ball_sz < n_a and heap:
            neg_w, u = heapq.heappop(heap)
            if in_ball[u]:
                continue
            cur_a = aff.get(u, 0.0)
            if abs(-neg_w - cur_a) > 1e-11:
                continue
            in_ball[u] = True
            ball_sz += 1
            vol_u += float(deg[u])
            w_int += 2.0 * cur_a
            for e in range(indptr[u], indptr[u + 1]):
                v = int(indices[e])
                if not in_ball[v]:
                    nv = aff.get(v, 0.0) + float(data[e])
                    aff[v] = nv
                    heapq.heappush(heap, (-nv, v))
        phis.append(max(0.0, vol_u - w_int) / max(vol_u, 1e-12))
    arr = np.asarray(phis, dtype=np.float64)
    return float(np.median(arr)), float(np.min(arr))


def _is_connected_bipartition(W1_leaf: sp.csr_matrix, mask: np.ndarray, lcc_min: float = 0.75) -> bool:
    ia_l = np.where(mask)[0]
    ib_l = np.where(~mask)[0]
    if min(len(ia_l), len(ib_l)) < 10:
        return False
    _, ca = sp.csgraph.connected_components(W1_leaf[ia_l][:, ia_l], directed=False)
    _, cb = sp.csgraph.connected_components(W1_leaf[ib_l][:, ib_l], directed=False)
    return (np.bincount(ca).max() / len(ia_l) >= lcc_min) and (
        np.bincount(cb).max() / len(ib_l) >= lcc_min
    )


def propose_connected_leaf_splits(
    X1_leaf: np.ndarray, W1_leaf: sp.csr_matrix, lcc_min: float = 0.75
) -> List[np.ndarray]:
    """
    Deterministic graph-connected top-down split proposals on S1 leaf C:
    1. Coifman-Lafon (alpha=1/2) Fiedler Cheeger sweep-cuts (top 3 non-trivial eigenvectors, pinned v0).
    2. Marchenko-Pastur spiked-PC 1D 2-means cuts strictly above the MP bulk edge.
    """
    n, D = X1_leaf.shape
    proposals: List[np.ndarray] = []
    if n < 36:
        return proposals

    # 1. Connected Fiedler sweep-cuts (handles disconnected components cleanly; runs Fiedler on LCC if tiny outliers)
    n_comp, comp = sp.csgraph.connected_components(W1_leaf, directed=False)
    run_fiedler_idx = np.arange(n, dtype=np.int32)
    if n_comp > 1:
        vals, cnts = np.unique(comp, return_counts=True)
        big_c = vals[np.argmax(cnts)]
        mc = comp == big_c
        if min(int(mc.sum()), n - int(mc.sum())) >= 8:
            proposals.append(mc)
        else:
            run_fiedler_idx = np.where(mc)[0].astype(np.int32)

    if len(run_fiedler_idx) >= 36 and (n_comp == 1 or len(proposals) == 0):
        W_lcc = W1_leaf if len(run_fiedler_idx) == n else W1_leaf[run_fiedler_idx][:, run_fiedler_idx].tocsr()
        nl = W_lcc.shape[0]
        d0 = np.asarray(W_lcc.sum(axis=1)).ravel()
        d0_is = np.where(d0 > 1e-15, 1.0 / np.sqrt(np.maximum(d0, 1e-15)), 0.0)
        Wh = sp.diags(d0_is) @ W_lcc @ sp.diags(d0_is)
        d1 = np.asarray(Wh.sum(axis=1)).ravel()
        d1_is = np.where(d1 > 1e-15, 1.0 / np.sqrt(np.maximum(d1, 1e-15)), 0.0)
        L_sym = sp.eye(nl, format="csr") - (sp.diags(d1_is) @ Wh @ sp.diags(d1_is))
        L_sym = 0.5 * (L_sym + L_sym.T)
        k_e = min(4, nl - 1)
        try:
            if nl <= 160:
                evals, evecs = np.linalg.eigh(L_sym.toarray())
                vecs = [d1_is * evecs[:, j] for j in range(1, k_e)]
            else:
                evals, evecs = eigsh(
                    L_sym, k=k_e, which="SM", v0=_deterministic_v0(nl), tol=1e-4, maxiter=400
                )
                ord_e = np.argsort(evals)
                vecs = [d1_is * evecs[:, ord_e[j]] for j in range(1, k_e)]
            tot_vol = float(d0.sum())
            for vec in vecs:
                if vec[int(np.argmax(np.abs(vec)))] < 0:
                    vec = -vec
                best_phi, best_m = 1e9, None
                for thr in list(np.quantile(vec, np.linspace(0.10, 0.90, 9))) + [0.0]:
                    m = vec <= thr
                    na = int(m.sum())
                    if min(na, nl - na) < 10:
                        continue
                    ia_l, ib_l = np.where(m)[0], np.where(~m)[0]
                    cut = float(W_lcc[ia_l][:, ib_l].sum())
                    va = float(d0[ia_l].sum())
                    phi = cut / max(min(va, tot_vol - va), 1e-12)
                    if phi < best_phi:
                        best_phi, best_m = phi, m
                if best_m is not None:
                    full_m = np.zeros(n, dtype=bool)
                    full_m[run_fiedler_idx[best_m]] = True
                    if _is_connected_bipartition(W1_leaf, full_m, lcc_min=lcc_min):
                        proposals.append(full_m)
        except Exception:
            pass

    # 2. Connected Marchenko-Pastur spiked-PC cuts
    if D >= 3 and n >= 40:
        Xc = X1_leaf.astype(np.float64) - X1_leaf.mean(axis=0, dtype=np.float64)
        cov = (Xc.T @ Xc) / n
        evals, evecs = np.linalg.eigh(cov)
        evals = evals[::-1]
        evecs = evecs[:, ::-1]
        sigma2_bulk = float(np.median(evals))
        if sigma2_bulk > 0.0:
            mp_edge = ((1.0 + math.sqrt(D / float(n))) ** 2) * sigma2_bulk
            n_spikes = min(4, int(np.sum(evals > mp_edge)))
            for j in range(n_spikes):
                vj = evecs[:, j]
                if vj[int(np.argmax(np.abs(vj)))] < 0:
                    vj = -vj
                proj = Xc @ vj
                c0, c1 = float(np.quantile(proj, 0.25)), float(np.quantile(proj, 0.75))
                for _ in range(6):
                    thr = 0.5 * (c0 + c1)
                    m = proj <= thr
                    if m.sum() == 0 or m.sum() == n:
                        break
                    c0 = float(proj[m].mean())
                    c1 = float(proj[~m].mean())
                m_fin = proj <= 0.5 * (c0 + c1)
                if _is_connected_bipartition(W1_leaf, m_fin, lcc_min=lcc_min):
                    proposals.append(m_fin)

    return proposals
