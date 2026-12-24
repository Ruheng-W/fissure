"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import LinAlgWarning as _LinAlgWarning, solve as _solve_spd
from scipy.special import expit, log_ndtr

from scipy.sparse.csgraph import connected_components
from ._propose import _groups, _multilevel, contract
from ._support import tiles


@dataclass
class _Moments:
    count: int
    mean: np.ndarray
    scatter: np.ndarray | None
    # A weighted contrast of these rows of the proposal table has exactly
    # the mean displacement of this block relative to another one.
    members: tuple = ()
    # Direct constructions with only second moments represent symmetric
    # residuals. Every observed block supplies its measured third moment.
    radial: np.ndarray | None = None
    # Low-rank factor Z (r x d, r < d) with S = Z.T @ Z so total scatter
    # storage across any partition stays strictly O(N * d), never O(k_0 * d^2).
    factor: np.ndarray | None = None

    def __post_init__(self):
        if self.radial is None:
            self.radial = np.zeros_like(self.mean)
        if self.factor is not None:
            self._trace = float(np.sum(self.factor * self.factor)) if len(self.factor) else 0.0
        else:
            self._trace = float(np.trace(self.scatter))

    def trace(self):
        return self._trace

    def to_dense(self):
        if self.factor is None:
            return self.scatter
        if len(self.factor):
            return self.factor.T @ self.factor
        d = self.mean.size
        return np.zeros((d, d), dtype=np.float64)

    def matvec(self, vector):
        if self.factor is None:
            return self.scatter @ vector
        if not len(self.factor):
            return np.zeros_like(vector)
        return self.factor.T @ (self.factor @ vector)

    def quad(self, vector):
        if self.factor is None:
            return float(vector @ (self.scatter @ vector))
        if not len(self.factor):
            return 0.0
        proj = self.factor @ vector
        return float(proj @ proj)

    def inner(self, other):
        if self.factor is None and other.factor is None:
            return float(np.sum(self.scatter * other.scatter))
        if self.factor is not None and other.factor is not None:
            if not len(self.factor) or not len(other.factor):
                return 0.0
            gram = self.factor @ other.factor.T
            return float(np.sum(gram * gram))
        fact, dense = (self.factor, other.scatter) if self.factor is not None else (other.factor, self.scatter)
        if not len(fact):
            return 0.0
        return float(np.sum((fact @ dense) * fact))

    def gram(self, axes):
        if self.factor is None:
            return axes @ self.scatter @ axes.T
        if not len(self.factor):
            return np.zeros((len(axes), len(axes)), dtype=np.float64)
        proj = axes @ self.factor.T
        return proj @ proj.T

    def _shift_radial(self, center):
        delta = self.mean - center
        offset = self._trace + self.count * (delta @ delta)
        return self.radial + 2.0 * self.matvec(delta) + offset * delta

    def join(self, other):
        n = self.count + other.count
        weight = other.count / n
        change = other.mean - self.mean
        mean = self.mean + weight * change
        radial = self._shift_radial(mean) + other._shift_radial(mean)
        d = self.mean.size
        if (
            self.factor is not None
            and other.factor is not None
            and len(self.factor) + len(other.factor) + 1 < d
        ):
            bridge = math.sqrt(self.count * weight) * change
            pieces = [p for p in (self.factor, other.factor) if len(p)]
            pieces.append(bridge[None, :])
            return _Moments(
                n,
                mean,
                None,
                self.members + other.members,
                radial,
                factor=np.vstack(pieces),
            )
        dense = self.scatter.copy() if self.factor is None else self.to_dense()
        if other.factor is None:
            dense += other.scatter
        elif len(other.factor):
            dense += other.factor.T @ other.factor
        dense += (self.count * weight) * np.outer(change, change)
        return _Moments(
            n,
            mean,
            dense,
            self.members + other.members,
            radial,
        )


def _block_scale_ridge(block, variance, other, delta):
    """Scale-standardized single-block ridge radial predictor returning (G, d_hat)."""
    if variance <= 0.0 or block.mean.size == 0:
        return 0.0, 0.0
    unit = math.sqrt(variance)
    if not math.isfinite(unit) or unit <= 0.0:
        return 0.0, 0.0
    inv = 1.0 / unit
    inv2 = inv * inv
    if not math.isfinite(inv2):
        return 0.0, 0.0
    d_n = delta * inv
    gradient = (block.radial / variance) * (inv / block.count)
    step = float(np.max(np.abs(gradient)))
    if not math.isfinite(step) or step <= 0.0:
        return 0.0, 0.0
    axis = gradient / step
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 0.0:
        return 0.0, 0.0
    axis /= norm
    error = d_n - float(axis @ d_n) * axis
    error -= float(axis @ error) * axis
    c_b = inv2 / block.count
    c_b2 = inv2 / (block.count * block.count)
    c_o2 = inv2 / (other.count * other.count)
    # Exact algebraic identity for unit axis: tr((I - aa^T) S (I - aa^T)) = tr(S) - a^T S a.
    transverse_trace = c_b * (block.trace() - block.quad(axis))
    risk = float(error @ error) * max(0.0, transverse_trace)
    uncertainty = c_b * (c_b2 * block.inner(block) + c_o2 * block.inner(other))
    axial = max(0.0, c_b * block.quad(d_n))
    total = axial + uncertainty + risk
    if not math.isfinite(total) or total <= 0.0:
        return 0.0, 0.0
    cross = float(gradient @ d_n)
    if not math.isfinite(cross):
        return 0.0, 0.0
    scale_t = math.sqrt(total)
    if not math.isfinite(scale_t) or scale_t <= 0.0:
        return 0.0, 0.0
    ratio = cross / scale_t
    g_val = ratio * ratio
    d_hat = (ratio / scale_t) * float(d_n @ d_n)
    if not math.isfinite(g_val) or not math.isfinite(d_hat):
        return 0.0, 0.0
    return g_val, d_hat


def _chord_overlap(left, right, delta):
    """Exact 1D Gaussian-split excess likelihood ratio exp(-2 * max(0, F_1D - 2/(pi - 2))) in [0, 1]."""
    if left.mean.size == 0:
        return 1.0
    step = float(np.max(np.abs(delta)))
    if not math.isfinite(step) or step <= 0.0:
        return 1.0
    scaled = delta / step
    s_norm = float(np.linalg.norm(scaled))
    if not math.isfinite(s_norm) or s_norm <= 0.0:
        return 1.0
    axis = scaled / s_norm
    s2_l = max(0.0, left.quad(axis) / left.count)
    s2_r = max(0.0, right.quad(axis) / right.count)
    total_n = left.count + right.count
    p_l = left.count / total_n
    p_r = right.count / total_n
    inv_step = 1.0 / step
    within = (p_l * s2_l + p_r * s2_r) * (inv_step * inv_step)
    between = p_l * p_r * (s_norm * s_norm)
    if not math.isfinite(within) or not math.isfinite(between) or between <= 0.0:
        return 1.0
    if within <= 0.0:
        return 0.0
    f_1d = between / within
    f_gauss = 2.0 / (math.pi - 2.0)
    if f_1d <= f_gauss:
        return 1.0
    return math.exp(-2.0 * (f_1d - f_gauss))

def _adjusted_scale_distance(left, right, av, bv, delta, rank):
    """Conjugate residualization & variance inflation weighted by 1D Gaussian-split excess likelihood ratio."""
    if not math.isfinite(av) or not math.isfinite(bv) or av <= 0.0 or bv <= 0.0 or left.mean.size == 0:
        return 0.0
    shape = _scale_distance(av, bv, left.count, right.count, rank)
    if not math.isfinite(shape) or shape <= 0.0:
        return 0.0
    log_gap = math.log(av / bv)
    if not math.isfinite(log_gap) or log_gap == 0.0:
        return shape
    overlap = _chord_overlap(left, right, delta)
    if overlap <= 0.0:
        return shape
    g_l, dh_l = _block_scale_ridge(left, av, right, delta)
    g_r, dh_r = _block_scale_ridge(right, bv, left, delta)
    f_l = min(1.0, dh_l / log_gap) if dh_l * log_gap > 0.0 else 0.0
    f_r = min(1.0, dh_r / log_gap) if dh_r * log_gap > 0.0 else 0.0
    c_m = 0.5 * rank * overlap
    s_l = c_m * g_l * f_l
    s_r = c_m * g_r * f_r
    prec = s_l + s_r
    if prec <= 0.0:
        return shape
    d_hat = (s_l * dh_l + s_r * dh_r) / (1.0 + prec)
    theta = log_gap if abs(d_hat) >= abs(log_gap) else d_hat
    half = 0.5 * theta
    res_shape = _scale_distance(av * math.exp(-half), bv * math.exp(half), left.count, right.count, rank)
    return min(shape, res_shape) / (1.0 + prec)


def _blocks(x, labels, owner):
    """Visit all observations of each block, in a bounded work buffer."""
    for slot in tiles(len(x), x.raw.shape[1]):
        groups = labels[owner[x.order[slot]]]
        rank = np.argsort(groups, kind="stable")
        y = groups[rank]
        values = x[slot.start + rank]
        starts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
        for a, b in zip(starts, starts[1:]):
            yield y[a], values[a:b]


def _log_odds(p):
    """Log odds of a probability, bounded one rounding unit away from certainty."""
    p = min(p, 1.0 - np.finfo(float).eps)
    return math.log(p) - math.log1p(-p) if p > 0.0 else -math.inf


def _haar_variance(scatter, df):
    """Variance of m times the normalized squared-radius concentration.

    Conditional on scatter, a centred Gaussian block has Haar-distributed
    row directions in the (m-1)-dimensional mean-zero subspace. Only the
    traceless part of its spectrum can fluctuate under these rotations.
    In dimensions one and two the fourth-power sum is constant.
    """
    if df <= 2:
        return 0.0
    square = scatter @ scatter
    t2 = np.sum(scatter * scatter)
    t3 = np.sum(square * scatter)
    t4 = np.sum(square * square)
    u = t2 - 1.0 / df
    v = t4 - 4.0 * t3 / df + 6.0 * t2 / df**2 - 3.0 / df**3
    numerator = (df**2 + 6 * df + 12) * u**2 + 2 * df * (df + 2) * v
    return 8.0 * (df - 2) * max(0.0, numerator) / ((df + 2)**2 * (df + 4) * (df + 6))


@njit(cache=True, nogil=True)
def _exchange(indptr, indices, weights, volume, scale, dimension):
    """Resolved change of scale between two endpoints of one contact.

    At stationarity the two ends sampled independently given a common
    middle vertex have the same joint law as a two-step walk. Compare
    assigning their scales in the observed vs. exchanged order. The squared
    Gaussian affinity of the two assignments is (4ab/(a+b)^2)^dimension.
    Use the orthogonal fraction of their squared relative displacement,
    (a-b)^2 / (a b). A constant scale field gives exactly zero.
    """
    shift = np.zeros(len(scale))
    for i, a in enumerate(scale):
        for slot in range(indptr[i], indptr[i + 1]):
            middle = indices[slot]
            endpoint = 0.0
            for t in range(indptr[middle], indptr[middle + 1]):
                j = indices[t]
                b = scale[j]
                distance = (a - b)**2 / (a * b)
                # 4ab/(a+b)^2 = 1 / (1 + distance / 4).
                resolved = -math.expm1(-dimension * math.log1p(0.25 * distance))
                endpoint += weights[t] * (resolved * distance)
            shift[i] += weights[slot] * (endpoint / volume[middle])
        shift[i] = math.log1p(shift[i] / volume[i])
    return shift


def _contrasts(counts, means):
    """Thin SVD on the constant-free row space of weighted centres.

    The intercept is orthogonal to every mean difference. Reflect it onto
    the first coordinate, omit that coordinate from the decomposition and
    undo the reflection. A null singular value for the intercept could
    otherwise dominate an almost noiseless contrast through roundoff.
    """
    root = np.sqrt(counts)
    normal = root.copy()
    normal[0] += np.linalg.norm(root)
    normal /= np.linalg.norm(normal)
    table = root[:, None] * means
    table -= np.outer(normal, 2.0 * (normal @ table))
    u, singular, axes = np.linalg.svd(table[1:], full_matrices=False)
    directions = np.vstack((np.zeros(len(singular)), u))
    directions -= np.outer(normal, 2.0 * (normal @ directions))
    return root, directions, singular**2 / (len(root) - 1), axes


def _scale_field(parts, prior):
    """One log variance at each original site of the quotient graph.

    Work in the same count-weighted basis as the centre contrasts. An
    additive constant (including choice of input units) projects out.
    """
    counts = np.array([part.count for part in parts])
    scales = np.array([part.trace() + prior for part in parts]) / counts
    field = np.log(scales)
    field -= np.average(field, weights=counts)
    return np.sqrt(counts) * field


def _scale_distance(av, bv, a, b, rank):
    """Gaussian affinity profiled over uncertainty in the two scales.

    For latent variances u,v, pay the negative log affinity plus each
    side's residual likelihood loss. Up to a common factor rank / 2,
    minimize log cosh(log(u/v) / 2) + a f(av/u) + b f(bv/v), where
    f(t) = t - 1 - log t. The objective is convex in log u, log v.
    Its derivatives require av/u = 1 + t/(2a), bv/v = 1 - t/(2b),
    t = (u-v)/(u+v). The root in (-1, 1) is the rationalized one.
    """
    # Normalize before forming the quadratic. The input unit cancels.
    total = av + bv
    x = av / total
    y = bv / total
    p = x / (2.0 * b)
    q = y / (2.0 * a)
    linear = 1.0 + p + q
    gap = (av - bv) / total
    t = 2.0 * gap / (linear + math.sqrt(linear**2 - 4.0 * (p - q) * gap))
    first, second = t / (2.0 * a), -t / (2.0 * b)
    la, lb = math.log1p(first), math.log1p(second)
    shift = (math.log(av) - math.log(bv)) - (la - lb)
    affinity = math.log1p(2.0 * math.sinh(0.25 * shift)**2)
    return 0.5 * rank * (affinity + a * (first - la) + b * (second - lb))


def _shape_moments(within, axes):
    """Angular covariance and the energy outside the centre subspace.

    The squared Frobenius norm of the orthogonal remainder is precisely
    the missing squared norm of the projection. Measure the remainder
    directly, even when the projection carries essentially all the energy.
    """
    d = len(within)
    tensor = within / within.trace()
    shape = axes @ tensor @ axes.T
    off = mass = 0.0
    if len(axes) < d:
        omitted = tensor - axes.T @ shape @ axes
        off = np.sum(omitted * omitted)
        mass = omitted.trace()
    tensor.flat[:: d + 1] -= 1.0 / d
    anisotropy = np.sum(tensor * tensor)
    return shape, off, anisotropy + mass / d


@dataclass
class _Background:
    variance: float
    rank: float
    spectrum: np.ndarray
    log_noise: float
    root_counts: np.ndarray
    directions: np.ndarray
    power: np.ndarray
    axes: np.ndarray
    scale_field: np.ndarray
    local_model: dict = None

    def _innovation(self, left, right, log_noise=None):
        """Measure the displacement unexplained by the other chart directions.

        If M contains sqrt(count) times each proposed centre and b is a unit
        contrast, M.T b is the displacement times sqrt(mass). Project b out
        of M *before* using the other displacements to estimate covariance.
        A one-rank inverse update evaluates this in the fixed basis of M.
        """
        a, b = left.count, right.count
        mass = a * b / (a + b)
        contrast = np.zeros_like(self.root_counts)
        contrast[list(left.members)] = math.sqrt(mass) / a
        contrast[list(right.members)] = -math.sqrt(mass) / b
        contrast *= self.root_counts
        projection = self.directions.T @ contrast
        # A complete contrast basis has no orthogonal complement. Do not
        # contaminate a vanishing denominator with a squared rounding error.
        unexplained = 0.0
        if len(projection) < len(contrast) - 1:
            remainder = contrast - self.directions @ projection
            unexplained = remainder @ remainder

        d = left.mean.size
        iso = 2.0 * self.variance / d
        if left.factor is None and right.factor is None:
            scatter = left.scatter + right.scatter
            scatter.flat[:: d + 1] += iso
            pair_scatter = scatter.copy()
            trace = scatter.trace()
            square = np.sum(scatter * scatter)
            # The orthogonal decomposition W = tr(W) I/d + W° gives the
            # fractions of squared scatter explained by radial and directional
            # variation. Charge only the latter to the other chart directions.
            scatter.flat[:: d + 1] -= trace / d
            directional = np.sum(scatter * scatter) / square
        else:
            pair_scatter = None
            tr0 = left.trace() + right.trace()
            trace = tr0 + 2.0 * self.variance
            s0_sq = left.inner(left) + right.inner(right) + 2.0 * left.inner(right)
            square = s0_sq + 2.0 * iso * tr0 + (iso * iso) * d
            # (S_0 + iso*I) - ((tr0 + d*iso)/d)*I = S_0 - (tr0/d)*I identically.
            directional = max(0.0, s0_sq - (tr0 * tr0) / d) / square
        variance = trace / ((a + b) * self.rank)
        spherical = trace**2 / (d * square)
        ratio = self.power / (variance + directional * self.power)
        loss = directional * ratio
        kept = variance / (variance + directional * self.power)
        weights = projection**2
        # The denominator is 1 - weights @ loss. Its positive expansion
        # remains accurate when a contrast almost spans its own direction.
        denominator = unexplained + weights @ kept
        energy = (len(contrast) - 1) * (weights @ ratio) / denominator
        increment = (weights @ (kept * loss)) / denominator
        # A = v (v I + residual scatter)^{-1}. Under the reference,
        # expected quadratic energy is tr(A). A fractional increase in
        # variance has Fisher information tr(A^2) / 2. Compute both after
        # the same rank-one downdate, including the unobserved directions.
        untouched = d - len(kept)
        dimension = untouched + kept.sum() + increment
        second = (weights @ (kept**2 * loss)) / denominator
        information = 0.5 * (untouched + kept @ kept + 2.0 * second + increment**2)
        # Score of the held-out displacement under the other motion modes.
        # A = v (vI + C)^-1. Choose isotropic Gaussian perturbations h in
        # feature space with E||A h||² equal to one stationary variance
        # per effective direction. The characteristic function of the
        # linear score perturbation gives exp(-Var/2) per crossing.
        displacement = self.axes @ (left.mean - right.mean)
        delivered = displacement * (kept / denominator)
        score2 = mass * (delivered @ delivered) / variance**2
        jitter = self.variance / (2.0 * information * self.rank)
        phase = jitter * score2

        # Let S be the fixed within-region covariance, normalized by trace.
        # For two standard normal vectors with cross-covariance H = I - A,
        # the lag-one covariance of their S energies is 2 tr(S H S H).
        # Compare to forgetting the orientation of the second observation
        # (a uniformly rotated S has expectation I/d). The variance of
        # either energy, before averaging, is 2/rank.
        #
        # Evaluate one MINUS the correlation. In the centre subspace
        # write L for the projection of S and D for that of A. Then
        # ||L||² - tr(L H L H) = 2 tr(D L²) - tr((D L)²), and similarly
        # tr(L) - tr(L H²) = 2 tr(D L) - tr(D² L). Both subtractions
        # retain at least half the first term because 0 <= D <= I.
        # Evaluate energy-memory persistence using the current merged pair's
        # own normalized scatter (rather than stale pre-merge proposal scatter).
        pair_rank = trace**2 / square
        if pair_scatter is not None:
            shape, off, radial_off = _shape_moments(pair_scatter, self.axes)
        elif left.factor is not None and right.factor is not None:
            # Exact low-rank _shape_moments without materializing a (d, d) matrix:
            # decompose Z = Z_par + Z_perp against self.axes so every remainder
            # contribution is a sum of non-negative terms (zero cancellation).
            axes = self.axes
            inv_tr = 1.0 / trace
            a_iso = iso * inv_tr
            shape = (left.gram(axes) + right.gram(axes)) * inv_tr
            shape.flat[:: len(axes) + 1] += a_iso
            anisotropy = directional * (square * inv_tr * inv_tr)
            off = rem_mass = 0.0
            if len(axes) < d:
                pieces = [p for p in (left.factor, right.factor) if len(p)]
                rem_d = d - len(axes)
                if pieces:
                    z_mat = np.vstack(pieces) * math.sqrt(inv_tr)
                    z_par_c = z_mat @ axes.T
                    z_perp = z_mat - z_par_c @ axes
                    g_perp = z_perp @ z_perp.T
                    tr_perp = float(np.trace(g_perp))
                    g_par = z_par_c @ z_par_c.T
                    off = (
                        float(np.sum(g_perp * g_perp))
                        + 2.0 * a_iso * tr_perp
                        + (a_iso * a_iso) * rem_d
                        + 2.0 * float(np.sum(g_perp * g_par))
                    )
                    rem_mass = tr_perp + a_iso * rem_d
                else:
                    off = (a_iso * a_iso) * rem_d
                    rem_mass = a_iso * rem_d
            radial_off = anisotropy + rem_mass / d
        else:
            pair_scatter = left.to_dense() + right.to_dense()
            pair_scatter.flat[:: d + 1] += iso
            shape, off, radial_off = _shape_moments(pair_scatter, self.axes)
        update = np.sqrt(kept * loss / denominator) * projection
        response = kept[:, None] * shape + np.outer(update, update @ shape)
        first = np.sum(response * shape)
        final = np.sum(response * response.T)
        full = pair_rank * (off + 2.0 * first - final)
        repeated = kept @ response.diagonal() + update @ (response @ update)
        radial = pair_rank * (radial_off + (2.0 * response.trace() - repeated) / d)

        def log_time(lost):
            # Markov projection onto energy: sum the two-sided correlation
            # of the scalar walk. A round trip traverses both crossings.
            tiny = np.finfo(float).tiny
            gap = max(-math.expm1(-phase) + math.exp(-phase) * lost, tiny)
            return math.log(max(2.0 - gap, tiny)) - math.log(gap)

        duration = log_time(full) - log_time(radial)
        # Information in the common scale, relative to a spherical cloud
        # of the same dimension, is proportional to participation rank.
        # Profile that scale over n residual units and one new contrast.
        # Variance can only increase under the alternative.
        excess = max(0.0, energy / dimension - 1.0)
        units = a + b + 1
        gain = units * math.log1p(excess / units) - math.log1p(excess)
        evidence = information * spherical * gain
        entropy = math.lgamma(a + b + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)
        # The contrast under study estimates a whole covariance change.
        # Its Wishart mean-square error, relative to the squared matrix
        # norm, is 1 + rank per independent residual. The other k-2
        # contrasts need only log-scale estimates, with error 2/rank.
        field = self.scale_field
        risk = 1.0 + self.rank + 2.0 * (len(contrast) - 2) / self.rank
        share = (contrast @ field)**2 / (field @ field + risk)
        # For a symmetric covariance perturbation H, the information
        # retained by A is tr(A H A H) / tr(H H). Averaging over an
        # orthonormal basis of symmetric matrices gives this fraction.
        visible = (dimension**2 + 2.0 * information) / (d * (d + 1))
        missing = 1.0 - share * visible
        ln = self.log_noise if log_noise is None else log_noise
        noise = ln + math.log(missing)
        cost = expit(-noise) * np.logaddexp(0.0, evidence - entropy) / mass
        return cost, missing, noise, duration

    def _local_context(self, left, right, has_external):
        """Return (local_origin, local_log_noise) weighted by 1 / (1 + eta) on Q_mod."""
        lm = self.local_model
        km = lm["km"]
        if km <= 1 or not has_external:
            p_loc = lm["pi"]
            hm = np.ones(km, dtype=np.float64)
        else:
            mod_of_cand = lm["mod_of_cand"]
            mab = sorted(
                {mod_of_cand[ci] for ci in left.members}
                | {mod_of_cand[ci] for ci in right.members}
            )
            eu = lm["eta_w"][:, mab].min(axis=1)
            hm = np.where(np.isfinite(eu), 1.0 / (1.0 + eu), 0.0)
            w_loc = hm * lm["vol"]
            w_sum = float(w_loc.sum())
            p_loc = w_loc / w_sum if w_sum > 0.0 else lm["pi"]
        mu0 = p_loc @ lm["means"]
        d = lm["d"]
        h0 = hm[lm["mod_of_cand"]]
        w_v0 = h0 * lm["vol0"]
        wv0_s = float(w_v0.sum())
        p_v0 = w_v0 / wv0_s if wv0_s > 0.0 else lm["pi0"]
        eff = max(0.0, float(p_v0 @ lm["diff0"]))
        err = math.sqrt(float((p_v0 * p_v0) @ lm["var0"]))
        rate = 1.0 + 0.5 * d * float(p_v0 @ lm["contr0"])
        if eff > 0.0 and err > 0.0:
            z_a = eff / err - rate * err
            lbf = (
                math.log(rate * err)
                + 0.5 * math.log(2.0 * math.pi)
                + log_ndtr(z_a)
                + 0.5 * z_a * z_a
            )
            eff *= float(expit(lbf))
        exc_v = rate * math.expm1(eff)
        exc = exc_v / (1.0 + exc_v)
        if exc <= 0.0:
            return mu0, -math.inf
        ret = lm["retained"]
        losses = np.log1p(exc * (1.0 - ret) / ret)
        infl = 0.5 * float(p_loc @ (lm["dim0"] * lm["contr"] * losses))
        if infl <= 0.0:
            return mu0, -math.inf
        g_loc = float(hm @ (lm["m_wit"] @ hm))
        info = np.finfo(float)
        energy = np.outer(p_loc, p_loc) * lm["gap2"]
        g_gab = 0.0
        for part, total in (
            (p_loc @ lm["returned"], p_loc @ lm["offset2"]),
            (np.sum(energy * lm["beyond"]), energy.sum()),
        ):
            share = min(max(float(part / total), info.tiny), 1.0 - info.eps) if total > 0.0 else 0.5
            g_gab += _log_odds(share)
        ln_loc = infl + math.log(-math.expm1(-infl)) - max(0.0, g_loc) - max(0.0, g_gab)
        return mu0, ln_loc

    def _overlap_terms(self, left, right, has_external=True):
        """Residual-independent terms of the shared-geometry log overlap."""
        mu0, log_noise = self._local_context(left, right, has_external)
        av = (left.trace() + self.variance) / left.count
        bv = (right.trace() + self.variance) / right.count
        spread = av + bv
        d_left = left.mean - mu0
        d_right = right.mean - mu0
        scale = float(d_left @ d_left + d_right @ d_right) / spread
        delta = left.mean - right.mean
        distance = 0.25 * self.rank * float(delta @ delta) / spread
        shape = _adjusted_scale_distance(left, right, av, bv, delta, self.rank)
        background = 0.25 * np.log1p(self.rank * scale * self.spectrum).sum()
        fraction = scale / (1.0 + scale)
        information = 0.5 * self.rank * fraction * fraction
        log_precision = math.log(information) - math.log1p(information) if information else -math.inf
        resolved = log_precision + background - distance - shape
        innovation, missing, noise, duration = self._innovation(left, right, log_noise=log_noise)
        resolved -= innovation
        return resolved, shape, innovation, missing, noise, duration

    @staticmethod
    def _eval_overlap(terms, residual, persist=1.0):
        # The odds of an unresolved scale on a chart are the energy
        # orthogonal to the observed step relative to the unit energy
        # along it: C*R - 1, conditioned on the 2-state walk persistence
        # rho_1 = 1 - W_ind(A,B) / mass (zero/negative on pure anti-communities).
        resolved, shape, innovation, missing, noise, duration = terms
        if persist <= 0.0:
            chart = 0.0
        else:
            odds = (residual / persist) * missing
            if not math.isfinite(odds):
                chart = 0.0
            else:
                log_odds = math.log(odds) if odds else -math.inf
                chart = np.logaddexp(log_odds, -shape) - math.log1p(odds)
        # An observed jump pays the full unexplained displacement. Along
        # a chart only the aligned rate is observable; averaging its
        # survival over unit exponential time gives 1 / (1 + rate).
        chart += duration - math.log1p(innovation / (1.0 + residual))
        return float(np.logaddexp(noise, max(resolved, chart)))


def _sum_scatter(parts, d):
    """Accumulate sum of block scatter matrices using O(d^2) scratch via chunked BLAS."""
    total = np.zeros((d, d), dtype=np.float64)
    buf = []
    rows = 0
    for part in parts:
        if part.factor is None:
            total += part.scatter
        elif len(part.factor):
            buf.append(part.factor)
            rows += len(part.factor)
            if rows >= d:
                mat = np.vstack(buf)
                total += mat.T @ mat
                buf.clear()
                rows = 0
    if buf:
        mat = np.vstack(buf)
        total += mat.T @ mat
    return total


def _whitened_concentration(parts, whitening, radii, fourth, need_var):
    """Compute per-block log radial excess (and optional Haar variance) without (k, d, d) storage."""
    k = len(parts)
    d = whitening.shape[0]
    log_ratio = np.zeros(k, dtype=np.float64)
    var = np.zeros(k, dtype=np.float64) if need_var else None

    # Batch factored blocks into <= d-row chunks for peak BLAS3 throughput and O(d^2) scratch.
    buf_idx = []
    buf_f = []
    buf_rows = 0

    def flush_batch():
        nonlocal buf_rows
        if not buf_idx:
            return
        mat = np.vstack(buf_f) @ whitening
        off = 0
        for idx_b, f_b in zip(buf_idx, buf_f):
            r_b = len(f_b)
            sub = mat[off : off + r_b]
            off += r_b
            tot_r = radii[idx_b]
            m_c = parts[idx_b].count
            # Spectral identity: tr((R^T R)^p) == tr((R R^T)^p) for all p >= 1.
            gram = (sub @ sub.T) / tot_r
            t2 = float(np.sum(gram * gram))
            expected = (1.0 + 2.0 * t2) * (m_c - 1) / (m_c + 1)
            observed = m_c * fourth[idx_b] / (tot_r * tot_r)
            log_ratio[idx_b] = math.log(observed / expected)
            if need_var:
                var[idx_b] = _haar_variance(gram, m_c - 1) / (expected * expected)
        buf_idx.clear()
        buf_f.clear()
        buf_rows = 0

    for i_b, part in enumerate(parts):
        tot_r = radii[i_b]
        if tot_r == 0.0:
            continue
        m_c = part.count
        if part.factor is not None:
            if len(part.factor):
                buf_idx.append(i_b)
                buf_f.append(part.factor)
                buf_rows += len(part.factor)
                if buf_rows >= d:
                    flush_batch()
            else:
                expected = (m_c - 1) / (m_c + 1)
                observed = m_c * fourth[i_b] / (tot_r * tot_r)
                log_ratio[i_b] = math.log(observed / expected)
        else:
            sh = (whitening.T @ part.scatter @ whitening) / tot_r
            expected = (1.0 + 2.0 * float(np.sum(sh * sh))) * (m_c - 1) / (m_c + 1)
            observed = m_c * fourth[i_b] / (tot_r * tot_r)
            log_ratio[i_b] = math.log(observed / expected)
            if need_var:
                var[i_b] = _haar_variance(sh, m_c - 1) / (expected * expected)
    flush_batch()
    return (log_ratio, var) if need_var else log_ratio


def _background(x, eigenvalues, labels, owner, quotient, volume, w, state=None):
    d = len(eigenvalues)
    parts = [None] * len(volume)
    for i, block in _blocks(x, labels, owner):
        mean = block.mean(axis=0)
        delta = block - mean
        radius2 = np.einsum("ij,ij->i", delta, delta)
        radial = delta.T @ (radius2 - radius2.mean())
        if len(block) < d:
            factor = delta if len(block) > 1 else np.empty((0, d), dtype=np.float64)
            part = _Moments(len(block), mean, None, radial=radial, factor=factor)
        else:
            part = _Moments(len(block), mean, delta.T @ delta, radial=radial)
        parts[i] = part if parts[i] is None else parts[i].join(part)
    # One prior observation from the stationary quotient. Conditional on an
    # edge, draw one observation at each endpoint. Half their expected
    # squared distance equals within-block variance plus between-block
    # displacement energy. A remote population cannot inflate a local
    # scale just by translating away from all its neighbours.
    means = np.stack([part.mean for part in parts])
    variance = np.asarray([part.trace() / part.count for part in parts])
    i, j, weight = _edges(quotient)
    delta = means[i] - means[j]
    between = weight @ np.einsum("ij,ij->i", delta, delta)
    radius2 = (volume @ variance + 0.5 * between) / volume.sum()
    within = _sum_scatter(parts, d)
    within.flat[:: d + 1] += radius2 / d
    rank = within.trace()**2 / np.sum(within * within)
    spectrum = eigenvalues + radius2 / d
    spectrum /= spectrum.sum()
    # Pairwise overlap uses local_model exclusively; global uncertainty is unused.
    uncertainty = -math.inf
    for i, part in enumerate(parts):
        part.members = (i,)
    factors = _contrasts([part.count for part in parts], means)
    field = _scale_field(parts, radius2)
    # Proposal-refinement-invariant modularity scale Q_mod = _multilevel(quotient).
    # When pilot states are present, build modularity modules within each
    # biconnected state so a 1-vertex bridge cannot mix origins across states.
    if state is not None and int(state.max()) > 0:
        cand_state = np.empty(len(volume), dtype=np.int64)
        for ci, rows_c in enumerate(_groups(labels)):
            vals_s, cnts_s = np.unique(state[rows_c], return_counts=True)
            cand_state[ci] = vals_s[int(np.argmax(cnts_s))]
        mod_of_cand = np.empty(len(volume), dtype=np.int32)
        mod_state_list = []
        moff = 0
        for s_val in np.unique(cand_state):
            c_idx = np.flatnonzero(cand_state == s_val)
            if len(c_idx) == 1:
                mod_of_cand[c_idx[0]] = moff
                mod_state_list.append(int(s_val))
                moff += 1
                continue
            sub_q = quotient[c_idx][:, c_idx].tocsr()
            tot_sq = float(sub_q.sum())
            if tot_sq <= 0.0:
                for ci in c_idx:
                    mod_of_cand[ci] = moff
                    mod_state_list.append(int(s_val))
                    moff += 1
                continue
            q_mesh = sub_q.copy()
            units = float(1 << np.finfo(np.float64).nmant)
            q_mesh.data = np.ceil(q_mesh.data * (units / tot_sq))
            loc_m = _multilevel(q_mesh, None)
            n_loc = int(loc_m.max()) + 1
            mod_of_cand[c_idx] = loc_m + moff
            mod_state_list.extend([int(s_val)] * n_loc)
            moff += n_loc
        mod_state = np.asarray(mod_state_list, dtype=np.int64)
    else:
        q_mesh = quotient.copy()
        tot_q = float(volume.sum())
        units = float(1 << np.finfo(np.float64).nmant)
        q_mesh.data = np.ceil(q_mesh.data * (units / tot_q))
        mod_of_cand = _multilevel(q_mesh, None)
        mod_state = None
    km = int(mod_of_cand.max()) + 1
    z_mod = mod_of_cand[labels]
    q_mod = contract(w, z_mod)
    vol_mod = np.asarray(q_mod.sum(axis=1)).ravel()

    mod_parts = [None] * km
    for ci, mi in enumerate(mod_of_cand):
        mod_parts[mi] = parts[ci] if mod_parts[mi] is None else mod_parts[mi].join(parts[ci])
    within_mod = _sum_scatter(mod_parts, d)
    within_mod.flat[:: d + 1] += radius2 / d

    means_m = np.stack([p.mean for p in mod_parts])
    counts_m = np.asarray([p.count for p in mod_parts], dtype=np.float64)
    factor_m = np.linalg.cholesky(within_mod)
    white_m = np.linalg.solve(factor_m, (np.sqrt(counts_m)[:, None] * means_m).T).T
    _, s_rad, vt_rad = np.linalg.svd(white_m, full_matrices=km < d)
    s_rad = np.pad(s_rad, (0, d - len(s_rad)))
    scales_rad = np.hypot(1.0 / math.sqrt(len(x)), s_rad / math.sqrt(max(1, km - 1)))
    whitening_m = np.linalg.solve(factor_m.T, vt_rad.T / scales_rad)

    radii_m = np.zeros(km)
    fourth_m = np.zeros(km)
    for mi, block in _blocks(x, z_mod, owner):
        residuals = (block - means_m[mi]) @ whitening_m
        r2 = np.einsum("ij,ij->i", residuals, residuals)
        radii_m[mi] += r2.sum()
        fourth_m[mi] += r2 @ r2
    log_ratio = _whitened_concentration(mod_parts, whitening_m, radii_m, fourth_m, False)
    pi_m = vol_mod / vol_mod.sum()
    centre = pi_m @ means_m
    offset = means_m - centre
    step = q_mod.multiply(1.0 / vol_mod[:, None]).tocsr()
    back = step @ (step @ means_m) - centre
    offset2 = np.einsum("ij,ij->i", offset, offset)
    returned = np.einsum("ij,ij->i", back, offset)
    # Cut one unimodal population at its mode (Khintchine): each side's mean lies
    # within sqrt(3) of its own standard deviation, so the two means sit at most
    # sqrt(3) * (s_a + s_b) apart. Only the excess across Gabriel neighbours needs
    # a second population. Computed via thin factors to stay strictly O(N * d).
    gap2 = np.zeros((km, km))
    width = np.zeros((km, km))
    for mi, part in enumerate(mod_parts):
        delta_m = means_m - part.mean
        gap2[mi] = np.einsum("ij,ij->i", delta_m, delta_m)
        denom_g = np.where(gap2[mi] > 0.0, gap2[mi], 1.0)
        if part.factor is not None:
            if len(part.factor):
                proj_m = delta_m @ part.factor.T
                along = np.einsum("ij,ij->i", proj_m, proj_m) / denom_g
            else:
                along = np.zeros(km, dtype=np.float64)
        else:
            along = np.einsum("ij,ij->i", delta_m @ part.scatter, delta_m) / denom_g
        width[mi] = np.sqrt((np.maximum(0.0, along) + radius2 / d) / part.count)
    near = gap2 > 0.0
    beyond = np.maximum(0.0, 1.0 - 3.0 * (width + width.T) ** 2 / np.where(near, gap2, 1.0))
    slack = 1.0 - math.sqrt(np.finfo(float).eps)
    for mi in range(km):
        filled = gap2[:, mi, None] + gap2[mi] < slack * gap2
        filled[mi] = filled[:, mi] = False
        near &= ~filled
    gap2 = np.where(near, gap2, 0.0)
    del mod_parts

    dof_m = np.maximum(0.0, counts_m - 1.0)
    contr = dof_m / (dof_m + d)
    inv_m = 1.0 / np.sqrt(vol_mod)
    walk_m = q_mod.multiply(inv_m[:, None]).multiply(inv_m).toarray()
    rt_m = np.sqrt(pi_m)
    qc_m = walk_m - np.outer(rt_m, rt_m)
    retained = np.clip(
        np.sum(qc_m * qc_m, axis=1) / np.maximum(1.0 - pi_m, np.finfo(float).eps),
        np.finfo(float).eps,
        1.0,
    )
    rel = np.exp(-log_ratio)
    m_wit = (rel[:, None] * (qc_m * qc_m)) * rel[None, :]

    q_arr = q_mod.toarray()
    ext_w = q_arr.sum(axis=1) - np.diag(q_arr)
    lap_w = np.diag(ext_w) - (q_arr - np.diag(np.diag(q_arr)))
    n_cc_m, cc_m = connected_components(q_mod, directed=False)
    evals_w, evecs_w = np.linalg.eigh(lap_w)
    inv_ev = np.zeros_like(evals_w)
    inv_ev[n_cc_m:] = np.where(evals_w[n_cc_m:] > 0.0, 1.0 / evals_w[n_cc_m:], 0.0)
    lw_pinv = (evecs_w * inv_ev) @ evecs_w.T
    dp_w = np.diag(lw_pinv)
    r_w = np.maximum(0.0, dp_w[:, None] + dp_w[None, :] - 2.0 * lw_pinv)
    if n_cc_m > 1:
        r_w = np.where(cc_m[:, None] == cc_m[None, :], r_w, np.inf)
    if mod_state is not None:
        r_w = np.where(mod_state[:, None] == mod_state[None, :], r_w, np.inf)
    m_hm = (vol_mod[:, None] * vol_mod[None, :]) / (vol_mod[:, None] + vol_mod[None, :])
    eta_w = np.where(
        np.isfinite(r_w),
        m_hm * r_w / (counts_m[:, None] + counts_m[None, :]),
        np.inf,
    )

    # Fine Q_0 per-block radial excess (eliminates Q_mod negative-excess zeroing
    # on pearson/thinning while keeping retention, witnesses, and eta on Q_mod).
    counts0 = np.asarray([part.count for part in parts], dtype=np.float64)
    factor0 = np.linalg.cholesky(within)
    white0 = np.linalg.solve(factor0, (np.sqrt(counts0)[:, None] * means).T).T
    _, s_rad0, vt_rad0 = np.linalg.svd(white0, full_matrices=len(parts) < d)
    s_rad0 = np.pad(s_rad0, (0, d - len(s_rad0)))
    dim0 = float(np.sum(1.0 / (1.0 + s_rad0**2)))
    scales_rad0 = np.hypot(1.0 / math.sqrt(len(x)), s_rad0 / math.sqrt(max(1, len(parts) - 1)))
    whitening0 = np.linalg.solve(factor0.T, vt_rad0.T / scales_rad0)
    k0 = len(parts)
    rad0 = np.zeros(k0)
    f40 = np.zeros(k0)
    for i_b, block in _blocks(x, labels, owner):
        res0 = (block - means[i_b]) @ whitening0
        r2_0 = np.einsum("ij,ij->i", res0, res0)
        rad0[i_b] += r2_0.sum()
        f40[i_b] += r2_0 @ r2_0
    lr0, var0 = _whitened_concentration(parts, whitening0, rad0, f40, True)
    pr0 = rad0.sum() / len(x)
    scl0 = (rad0 + pr0) / counts0 if pr0 else np.ones(k0)
    ex0 = _exchange(quotient.indptr, quotient.indices, quotient.data, volume, scl0, dim0)
    dof0 = np.maximum(0.0, counts0 - 1.0)
    contr0 = dof0 / (dof0 + d)
    vol0 = volume.copy()
    pi0 = vol0 / vol0.sum()

    local_model = {
        "vol0": vol0,
        "pi0": pi0,
        "diff0": lr0 - ex0,
        "var0": var0,
        "dim0": dim0,
        "contr0": contr0,
        "means": means_m,
        "vol": vol_mod,
        "pi": pi_m,
        "contr": contr,
        "d": d,
        "retained": retained,
        "m_wit": m_wit,
        "offset2": offset2,
        "returned": returned,
        "gap2": gap2,
        "beyond": beyond,
        "eta_w": eta_w,
        "mod_of_cand": mod_of_cand,
        "km": km,
    }
    return parts, _Background(radius2, rank, spectrum, uncertainty, *factors, field, local_model)


def _dot(x, y):
    return np.einsum("i,i->", x, y)


def _voltage(energy, injection, n):
    """Solve the pair's unit-current problem without subtracting near equals.

    If c is the indicator of the left block, a=Lc and C=c'Lc, eliminating
    the voltage jump along c gives the two-null-mode problem

        (L - aa'/C) z = g - a/C,     C R = 1 + C (g - a/C)' z.

    Thus even a cut C far below machine precision relative to vertex degree
    is represented explicitly. C is never added to, then subtracted from, a
    within-block sum. In scaled coordinates the remaining null directions
    are the two degree-weighted block constants.
    """
    crossing = energy[:n, n:]
    conductance = float(crossing.sum())
    left = np.asarray(crossing.sum(axis=1)).ravel() / conductance
    right = np.asarray(crossing.sum(axis=0)).ravel() / conductance
    boundary = np.concatenate((left, -right))
    degree = np.asarray(energy.sum(axis=1)).ravel()
    inv = 1.0 / np.sqrt(degree)
    column = (boundary * math.sqrt(conductance)) * inv
    first = np.sqrt(degree[:n] / degree[:n].sum())
    second = np.sqrt(degree[n:] / degree[n:].sum())

    def project(x):
        x[:n] -= first * _dot(first, x[:n])
        x[n:] -= second * _dot(second, x[n:])
        return x

    r = project(inv * (injection - boundary))
    direction = r.copy()
    solution = np.zeros_like(r)
    rr = _dot(r, r)
    tolerance = np.finfo(float).eps * rr
    value = 0.0
    while rr > tolerance:
        product = direction - inv * (energy @ (inv * direction))
        product -= column * _dot(column, direction)
        project(product)
        curvature = _dot(direction, product)
        if not curvature > 0.0:
            raise ArithmeticError("The connected diffusion operator lost positive curvature.")
        step = rr / curvature
        value += conductance * step * rr
        solution += step * direction
        r -= step * product
        project(r)
        update = _dot(r, r)
        direction *= update / rr
        direction += r
        rr = update
    # Voltage multiplied by C; subtracting a single global constant is free.
    voltage = solution * inv * conductance
    voltage[:n] += 1.0 - _dot(boundary, voltage)
    return voltage, value, conductance


@njit(cache=True, nogil=True)
def _contour_areas(ip, js, weights, order):
    """All prefix cut areas in voltage order, using only positive sums.

    An edge at ranks i < j contributes to the interval [i, j). Decompose
    each interval into disjoint nodes of a segment tree and propagate the
    weights to its leaves. No subtraction of two large sums can erase a
    weak link. Leaves 0..n-2 are the n-1 possible boundaries.
    """
    n = len(order)
    rank = np.empty(n, np.int64)
    for i, vertex in enumerate(order):
        rank[vertex] = i
    tree = np.zeros(2 * n)
    for i in range(n):
        v = order[i]
        for p in range(ip[v], ip[v + 1]):
            j = rank[js[p]]
            if j <= i:
                continue
            lo, hi = n + i, n + j
            while lo < hi:
                # Odd endpoints contribute a boundary node. Deposit zero
                # for aligned endpoints to avoid two branches per level.
                tree[lo] += (lo & 1) * weights[p]
                tree[hi - 1] += (hi & 1) * weights[p]
                lo = (lo + 1) >> 1
                hi >>= 1
    for i in range(1, n):
        tree[2 * i] += tree[i]
        tree[2 * i + 1] += tree[i]
    return tree[n:-1]


def _interface(variation, voltage, current, volumes, mass, resistance, cut):
    """Return the best aligned perimeter divided by mean transported charge.

    The unit injection gives the contrast F across each voltage level. Its
    correlation squared with the original indicator is F² mass / level_mass.
    The two-way alignment (F * correlation)² discounts a spurious small
    contour, with no lower bound on either population's size. Include the
    input boundary in the same minimization; there both factors are one.
    """
    order = np.argsort(voltage, kind="stable")
    width = np.diff(voltage[order])
    flow = -np.cumsum(current[order])[:-1]
    mean_flow = _dot(flow * flow, width) / resistance
    degree = volumes[order]
    prefix = np.cumsum(degree)[:-1]
    suffix = np.cumsum(degree[::-1])[-2::-1]
    level_mass = prefix * suffix / (prefix + suffix)
    alignment = flow**4 * mass / level_mass
    area = _contour_areas(variation.indptr, variation.indices, variation.data, order)
    # Only distinct voltage levels define an indicator. A level of zero
    # contrast has infinite cost, by continuity.
    use = (width > 0) & (alignment > 0)
    best = np.min(area[use] / alignment[use], initial=cut)
    return best / mean_flow


def _dc_bypass(links, i, j, ext_arr):
    """Exact DC Schur-complement parallel bypass factor kappa = C_DC(i, j) / Q_ij.

    Eliminating all other blocks C in the connected component of {i, j} from
    the quotient Laplacian L_Q gives the exact effective conductance
    C_DC(i, j) = Q_ij + Q_{i,C} L_{CC}^(-1) Q_{C,j}. Disconnected components
    never couple, and L_{CC} is strictly positive definite on the connected
    component of {i, j}.
    """
    c_dir = links[i].get(j, 0.0)
    if c_dir <= 0.0:
        return 1.0
    # Collect the connected component of {i, j} so disconnected regions stay isolated.
    seen = {i, j}
    stack = [i, j]
    while stack:
        u = stack.pop()
        for nb, val in links[u].items():
            if val > 0.0 and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    seen.discard(i)
    seen.discard(j)
    if not seen:
        return 1.0
    other = sorted(seen)
    m = len(other)
    pos = {u: idx for idx, u in enumerate(other)}
    l_cc = np.zeros((m, m), dtype=np.float64)
    q_ci = np.zeros(m, dtype=np.float64)
    q_cj = np.zeros(m, dtype=np.float64)
    for idx, u in enumerate(other):
        l_cc[idx, idx] = ext_arr[u]
        for nb, val in links[u].items():
            if val <= 0.0:
                continue
            if nb == i:
                q_ci[idx] = val
            elif nb == j:
                q_cj[idx] = val
            elif nb in pos:
                l_cc[idx, pos[nb]] = -val
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _LinAlgWarning)
            sol = _solve_spd(l_cc, q_cj, assume_a="pos", check_finite=False)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(l_cc, q_cj, rcond=None)[0]
    bypass = float(q_ci @ sol)
    return 1.0 + max(0.0, bypass) / c_dir


def _merge_base(w, energy, variation, left, right, background, a, b, log_clock, has_external):
    """Induced heat-content geometry and base support for one adjacent pair."""
    rows = np.concatenate((left, right))
    n = len(left)
    w_sub = w[rows][:, rows]
    volume = np.asarray(w_sub.sum(axis=1)).ravel()
    e_sub = energy[rows][:, rows]
    area = variation[rows][:, rows]
    cut = area[:n, n:].sum()
    va, vb = volume[:n].sum(), volume[n:].sum()
    mass = va * vb / (va + vb)
    persist = 1.0 - float(w_sub[:n, n:].sum()) / mass
    current = volume.copy()
    current[:n] /= va
    current[n:] /= -vb
    voltage, residual, scale = _voltage(e_sub, current, n)
    ov_terms = background._overlap_terms(a, b, has_external)
    log_support = background._eval_overlap(ov_terms, residual, persist)
    perimeter = _interface(area, voltage, current, volume, mass, 1.0 + residual, cut)
    # R = (1 + residual) / scale. Work in log units, even when the
    # reciprocal of the boundary's conductance would be enormous.
    log_time = math.log1p(residual) - math.log(scale) + log_clock
    base = log_time + 2.0 * math.log(perimeter) - math.log(mass / 3.0)
    return base, residual, ov_terms, log_support, persist


def _frontier(links, volume):
    """Yield the maximum-contact spanning forest in decreasing score order.

    Ranking by cut² / (V_i + V_j) gives the squared contact current per
    incident volume. Keep direct contacts unless a path of stronger ones
    already joins their endpoints (Kruskal's algorithm).
    """
    parent = list(range(len(links)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for i, row in enumerate(links):
        for j, cut in row.items():
            if i < j:
                weight = cut / math.sqrt(volume[i] + volume[j])
                edges.append((-weight, i, j))
    for _, i, j in sorted(edges):
        a, b = root(i), root(j)
        if a != b:
            parent[a] = b
            yield i, j


def coarsen(x, eigenvalues, owner, z, w, energy, variation, clock, state=None):
    """Merge the strongest unsupported contact, then update the quotient graph."""
    group = _groups(z)
    k = len(group)
    quotient = contract(w, z)
    volume = np.asarray(quotient.sum(axis=1)).ravel()
    links = [dict() for _ in group]
    for i, j, value in zip(*_edges(quotient)):
        if i != j:
            links[i][j] = value
    if not any(links):
        return z, 0, []  # no adjacent pair anywhere in the graph
    parts, background = _background(x, eigenvalues, z, owner, quotient, volume, w, state=state)
    log_clock = math.log(clock)
    ext_arr = np.array([sum(row.values()) for row in links], dtype=np.float64)
    generation = list(range(k))
    node = list(range(k))
    merges = []
    base_cache = {}
    comparisons = 0
    while True:
        for i, j in _frontier(links, volume):
            c_dir = links[i].get(j, 0.0)
            ai = sum(val for t, val in links[i].items() if t != j)
            aj = sum(val for t, val in links[j].items() if t != i)
            has_ext = (ai > 0.0) or (aj > 0.0)
            identity = (generation[i], generation[j], has_ext)
            if identity not in base_cache:
                comparisons += 1
                base_cache[identity] = _merge_base(
                    w, energy, variation, group[i], group[j], background, parts[i], parts[j], log_clock, has_ext
                )
            base, residual, ov_terms, log_support, persist = base_cache[identity]
            if ai <= 0.0 or aj <= 0.0:
                margin = base + log_support
                if margin >= 0.0:
                    break
                continue
            # Exact Rayleigh upper bound: short-circuiting all intermediate
            # nodes with zero capacitance bounds kappa <= 1 + a_i*a_j/((a_i+a_j)*c_dir).
            # Since _eval_overlap is monotone non-decreasing in residual, pairs
            # below zero at kappa_max cannot merge and skip the Schur solve.
            k_max = 1.0 + (ai * aj) / ((ai + aj) * c_dir)
            if base + background._eval_overlap(ov_terms, k_max * residual, persist) + math.log(k_max) < 0.0:
                continue
            kappa = _dc_bypass(links, i, j, ext_arr)
            if kappa > 1.0:
                log_support = background._eval_overlap(ov_terms, kappa * residual, persist)
            margin = base + log_support + math.log(kappa)
            if margin >= 0.0:
                break
        else:
            break

        # Induced pair geometry depends only on the two blocks and frozen
        # moments; only the quotient bypass factor kappa updates on merge.
        merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
        node[i] = k + len(merges) - 1
        generation[i] = k + len(merges)
        group[i] = np.concatenate((group[i], group[j]))
        group[j] = None
        parts[i] = parts[i].join(parts[j])
        parts[j] = None
        volume[i] += volume[j]
        links[i].pop(j)
        del links[j][i]
        for t, weight in links[j].items():
            del links[t][j]
            links[i][t] = links[t][i] = links[i].get(t, 0.0) + weight
        links[j].clear()
        ext_arr[i] = sum(links[i].values())
        ext_arr[j] = 0.0

    result = np.empty_like(z)
    for label, rows in enumerate(r for r in group if r is not None):
        result[rows] = label
    return result, comparisons, merges


def _edges(quotient):
    terms = quotient.tocoo()
    return terms.row, terms.col, terms.data
