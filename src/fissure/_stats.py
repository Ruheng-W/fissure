"""Unified statistical valley inference and isometric central-tube Fiedler arc-length for FISSURE."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.stats import binom


def _deterministic_v0(n: int) -> np.ndarray:
    """Deterministic unit-norm starting vector for ARPACK eigsh (guarantees bit-identical runs)."""
    t = np.linspace(0.0, math.pi, n, dtype=np.float64)
    v0 = np.cos(t) + 0.37 * np.cos(2.0 * t)
    v0 -= v0.mean()
    nv = float(np.linalg.norm(v0))
    return v0 / nv if nv > 1e-12 else np.ones(n, dtype=np.float64) / math.sqrt(float(n))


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
        if vb < ma - 1e-12 or vb >= mb - 1e-12:
            continue
        kb = cnts_l[ib]
        for ic in range(ib + 1, nq):
            vc = vals[ic]
            if vc <= ma + 1e-12 or vc > mb + 1e-12:
                continue
            Lm = vc - vb
            if Lm <= 1e-12:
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
                if va > ma + 1e-12:
                    break
                La = vb - va
                if La <= 1e-12:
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
                if vd < mb - 1e-12:
                    continue
                Ld = vd - vc
                if Ld <= 1e-12:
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


def fit_s1_valley_triple(
    z1_a: np.ndarray, z1_b: np.ndarray
) -> Optional[Tuple[float, float, float, float]]:
    """Fit the single optimal 3-interval valley (a, b, c, d) strictly on S1."""
    ma = float(np.median(z1_a))
    mb = float(np.median(z1_b))
    if mb <= ma:
        return None
    z1 = np.sort(np.concatenate([z1_a, z1_b]))
    q_grid = np.array([0.001, 0.005, 0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98, 0.995, 0.999])
    vals = np.unique(
        np.concatenate([np.quantile(z1_a, q_grid), np.quantile(z1_b, q_grid), np.linspace(ma, mb, 19)])
    )
    if len(vals) < 4:
        return None
    cnts_l = np.searchsorted(z1, vals, side="left").astype(np.int64)
    cnts_r = np.searchsorted(z1, vals, side="right").astype(np.int64)
    ok, a, b, c, d = _select_s1_valley_triple_nb(vals, cnts_l, cnts_r, ma, mb)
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
        # Exact algebraic Woodbury dual: O(n^2 D + n^3) instead of O(D^3), bit-accurate to ~1e-13!
        G = Z @ Z.T  # (n, n)
        diag_c = np.mean(Z * Z, axis=0)
        sum_c_all2 = float(np.sum(G * G)) / float(n * n)
        sum_c_diag2 = float(np.sum(diag_c * diag_c))
        denom = max(sum_c_all2 - sum_c_diag2, 0.0)
        z_row_n2 = np.sum(Z * Z, axis=1)
        z_row_n4 = np.sum((Z * Z) ** 2, axis=1)
        # sum_{p!=q} mean_i(z_{ip}^2 z_{iq}^2) = mean_i((sum_p z_{ip}^2)^2 - sum_p z_{ip}^4)
        sum_z2z2_off = float(np.mean(z_row_n2 * z_row_n2 - z_row_n4))
        sum_v_off = (sum_z2z2_off - denom) / float(max(n - 1, 1))
        lam = 1.0 if denom <= 1e-15 else min(max(sum_v_off / denom, 0.0), 1.0)
        if lam >= 1.0 - 1e-15:
            w_std = diff_std
        elif lam <= 1e-12:
            # Degenerate zero-shrinkage guard
            C = (Z.T @ Z) / float(n)
            C_sh = (1.0 - lam) * C + lam * np.eye(D, dtype=np.float64)
            w_std = np.linalg.solve(C_sh, diff_std)
        else:
            alpha_w = (1.0 - lam) / (lam * float(n))
            M_dual = np.eye(n, dtype=np.float64) + alpha_w * G
            Zd = Z @ diff_std
            w_std = (diff_std - alpha_w * (Z.T @ np.linalg.solve(M_dual, Zd))) / lam
    else:
        C = (Z.T @ Z) / float(n)
        Z2 = Z * Z
        V_mat = ((Z2.T @ Z2) / float(n) - C * C) / float(max(n - 1, 1))
        np.fill_diagonal(V_mat, 0.0)
        C_off = C.copy()
        np.fill_diagonal(C_off, 0.0)
        denom = float(np.sum(C_off * C_off))
        lam = 1.0 if denom <= 1e-15 else min(max(float(np.sum(V_mat)) / denom, 0.0), 1.0)
        C_sh = (1.0 - lam) * C + lam * np.eye(D, dtype=np.float64)
        w_std = np.linalg.solve(C_sh, diff_std)

    w = w_std / sd
    nw = float(np.linalg.norm(w))
    if nw <= 0.0 or not math.isfinite(nw):
        return (diff / norm_d).astype(np.float64)
    return w / nw


def fiedler_central_tube_arclength(
    W1_sub: sp.csr_matrix,
    X1_sub: np.ndarray,
    na1: int,
    X2_sub: np.ndarray,
    w_axis: np.ndarray,
    q_tube: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact isometric quartile central-tube arc-length projection along the Coifman-Lafon
    Fiedler principal curve, evaluated identically across all connected pairs of any size.

    0. Disconnected pairs (zero cross-edges in W1_sub) return the linear Fisher projection directly.
    1. Solves the exact Fiedler vector phi_2 of symmetric normalized adjacency
       A_sym = D^{-1/2} W D^{-1/2} via dense eigh (n <= 140) or analytically deflated
       Lanczos eigsh (k=1, tol=1e-6, orthogonalized against u_1 = sqrt(deg)/||sqrt(deg)||),
       eliminating ARPACK misconvergence on near-degenerate weakly bridged clusters.
    2. Traces K <= 21 equal-count knots ordered by phi_2, removes degenerate coincident
       knots, and projects S1 and held-out S2 onto the unclamped Euclidean polyline gamma(s)
       (zero conformal stretching, zero endpoint clamping pile-up).
    3. Restricts the 1D density check to the S1-frozen central quartile tube
       r_perp(x) <= quantile(r_perp(S1), q_tube), eliminating 2D/3D sheet cross-sectional
       dumbbell artifacts while keeping true cluster cores intact.
    """
    m1, D = X1_sub.shape
    if W1_sub[:na1, na1:].nnz == 0:
        z1 = X1_sub.astype(np.float64) @ w_axis
        z2 = X2_sub.astype(np.float64) @ w_axis
        return z1[:na1], z1[na1:], z2

    nc, comp = connected_components(W1_sub, directed=False)
    if nc > 1:
        cnts = np.bincount(comp)
        lcc = np.where(comp == int(np.argmax(cnts)))[0]
        if len(lcc) < 8:
            z1 = X1_sub.astype(np.float64) @ w_axis
            z2 = X2_sub.astype(np.float64) @ w_axis
            return z1[:na1], z1[na1:], z2
        W_use = W1_sub[lcc][:, lcc].tocsr()
    else:
        lcc = np.arange(m1, dtype=np.int32)
        W_use = W1_sub

    n_lcc = len(lcc)
    deg = np.asarray(W_use.sum(axis=1)).ravel()
    d_is = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    A_sym = sp.diags(d_is) @ W_use @ sp.diags(d_is)
    A_sym = 0.5 * (A_sym + A_sym.T)

    if n_lcc <= 140:
        _, evecs = np.linalg.eigh(A_sym.toarray())
        phi_lcc = d_is * evecs[:, -2]
    else:
        # Exact analytical deflation of trivial eigenvector u1 = sqrt(deg)/||sqrt(deg)||
        u1 = np.sqrt(np.maximum(deg, 0.0))
        nu1 = float(np.linalg.norm(u1))
        if nu1 > 1e-15:
            u1 /= nu1

        def mv(v: np.ndarray) -> np.ndarray:
            v_orth = v - u1 * float(np.dot(u1, v))
            av = A_sym @ v_orth
            return av - u1 * float(np.dot(u1, av))

        op = LinearOperator((n_lcc, n_lcc), matvec=mv, dtype=np.float64)
        v0 = _deterministic_v0(n_lcc)
        v0 = v0 - u1 * float(np.dot(u1, v0))
        nv0 = float(np.linalg.norm(v0))
        if nv0 > 1e-12:
            v0 /= nv0
        _, evecs = eigsh(op, k=1, which="LA", v0=v0, tol=1e-6, maxiter=2000)
        phi_lcc = d_is * evecs[:, 0]

    if n_lcc == m1:
        phi = phi_lcc
    else:
        z_lin = X1_sub.astype(np.float64) @ w_axis
        if float(np.std(z_lin[lcc])) > 1e-12 and float(np.std(phi_lcc)) > 1e-12:
            if float(np.corrcoef(z_lin[lcc], phi_lcc)[0, 1]) < 0.0:
                phi_lcc = -phi_lcc
        phi = np.empty(m1, dtype=np.float64)
        phi[lcc] = phi_lcc
        p_med = float(np.median(phi_lcc))
        p_sd = max(float(np.std(phi_lcc)), 1e-12)
        z_med = float(np.median(z_lin[lcc]))
        z_sd = max(float(np.std(z_lin[lcc])), 1e-12)
        mask_out = np.ones(m1, dtype=bool)
        mask_out[lcc] = False
        phi[mask_out] = p_med + (z_lin[mask_out] - z_med) * (p_sd / z_sd)

    if float(np.median(phi[na1:])) < float(np.median(phi[:na1])):
        phi = -phi

    K = min(21, max(4, int(math.sqrt(max(m1, 16)) / 2.0)))
    K = min(K, max(3, m1 // 4))
    ord1 = np.argsort(phi, kind="mergesort")
    edges = np.linspace(0, m1, K + 1, dtype=np.int32)
    knots = np.empty((K, D), dtype=np.float64)
    for k in range(K):
        knots[k] = X1_sub[ord1[edges[k] : edges[k + 1]]].mean(axis=0, dtype=np.float64)

    seg_l = np.linalg.norm(knots[1:] - knots[:-1], axis=1)
    total_l = float(np.sum(seg_l))
    if total_l <= 1e-12:
        z1 = X1_sub.astype(np.float64) @ w_axis
        z2 = X2_sub.astype(np.float64) @ w_axis
        return z1[:na1], z1[na1:], z2

    keep_k = [0]
    min_seg = 1e-3 * total_l / float(K)
    for k in range(1, K):
        if float(np.linalg.norm(knots[k] - knots[keep_k[-1]])) > min_seg:
            keep_k.append(k)
    if len(keep_k) < 2:
        z1 = X1_sub.astype(np.float64) @ w_axis
        z2 = X2_sub.astype(np.float64) @ w_axis
        return z1[:na1], z1[na1:], z2

    knots = knots[keep_k]
    K_eff = len(knots)
    segs = knots[1:] - knots[:-1]
    seg_l = np.linalg.norm(segs, axis=1)
    seg_l2 = seg_l * seg_l
    s_knots = np.concatenate([[0.0], np.cumsum(seg_l)])

    def proj_poly(X_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X64 = X_in.astype(np.float64)
        n_in = len(X64)
        best_d2 = np.full(n_in, np.inf, dtype=np.float64)
        best_s = np.zeros(n_in, dtype=np.float64)
        for k in range(K_eff - 1):
            diff = X64 - knots[k][None, :]
            t_raw = (diff @ segs[k]) / seg_l2[k]
            if K_eff == 2:
                t = t_raw
            elif k == 0:
                t = np.minimum(t_raw, 1.0)
            elif k == K_eff - 2:
                t = np.maximum(t_raw, 0.0)
            else:
                t = np.clip(t_raw, 0.0, 1.0)
            res = diff - t[:, None] * segs[k][None, :]
            d2 = np.sum(res * res, axis=1)
            s_cand = s_knots[k] + t * seg_l[k]
            better = d2 < best_d2
            best_d2[better] = d2[better]
            best_s[better] = s_cand[better]
        return best_s, np.sqrt(np.maximum(best_d2, 0.0))

    s1, r1 = proj_poly(X1_sub)
    s2, r2 = proj_poly(X2_sub)
    r_thr = max(float(np.quantile(r1[:na1], q_tube)), float(np.quantile(r1[na1:], q_tube)))
    return s1[:na1][r1[:na1] <= r_thr], s1[na1:][r1[na1:] <= r_thr], s2[r2 <= r_thr]
