"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
from ctypes import byref
from dataclasses import dataclass

import numpy as np

from . import _native
from ._native import matmul
from ._support import Block


def _direction(vector):
    """Length and unit direction of a vector; a zero or unrepresentable one has none."""
    step = float(np.max(np.abs(vector), initial=0.0))
    if not 0.0 < step < math.inf:
        return 0.0, np.zeros_like(vector)
    scaled = vector / step
    norm = float(np.linalg.norm(scaled))
    return step * norm, scaled / norm


def _measure(block):
    """Squared norm of the scatter matrix of a block and its form along the radial moment."""
    if block.axial is None:
        square, form = np.empty(1), np.empty(1)
        block.source._call("fissure_own", block.source.ready(block), _direction(block.radial)[1],
                           square if block.square is None else None, form)
        if block.square is None:
            block.square = float(square[0])
        block.axial = float(form[0])


class _Meeting:
    """Two blocks with scatter matrices A and B whose means are ``length * axis`` apart."""

    def __init__(self, left, right, axes, upright):
        source, r = left.source, len(axes)
        self.length, self.axis = _direction(left.mean - right.mean)
        self.toward = np.empty((2, left.mean.size))  # A and B times the axis
        self.chart = np.empty((r, r))  # A + B on the axes of the centres
        shared, deviation = np.empty(1), np.empty(1)
        pair = source.ready(left, right)
        source._call("fissure_meet", byref(pair[0]), byref(pair[1]), axes, upright.handle, r, self.axis,
                     left.trace + right.trace, self.chart, self.toward, shared, deviation)
        _measure(left)
        _measure(right)
        self.shared = float(shared[0])
        self.along = (self.toward @ self.axis).tolist()
        # |A + B|^2, and the same less the mean diagonal of A + B. Measured
        # entry by entry when both matrices are at hand.
        self.square = left.square + right.square + 2.0 * self.shared
        self.deviation = float(deviation[0])
        if self.deviation < 0.0:
            self.deviation = max(0.0, self.square - (left.trace + right.trace) ** 2 / left.mean.size)

    def join(self, left, right):
        """The union of the two blocks. Its moments follow from those of the pair."""
        n = left.count + right.count
        share = right.count / n
        mean = left.mean + share * (right.mean - left.mean)
        weight = left.count * share
        between = weight * self.length**2
        trace = left.trace + right.trace + between
        radial = np.zeros_like(mean)
        for block, step, toward in ((left, share, self.toward[0]), (right, share - 1.0, self.toward[1])):
            # About the new mean, a distance step * length along the axis away.
            step *= self.length
            radial += block.radial + 2.0 * step * toward + (block.trace + block.count * step**2) * step * self.axis
        out = Block(left.source, np.concatenate((left.rows, right.rows)), mean, trace, radial, left.members + right.members)
        out.square = self.square + 2.0 * between * sum(self.along) + between**2
        left.source.unite(left, right, out, weight, self.length * self.axis)
        return out


def _block_scale_ridge(block, variance, other, delta, shared, along):
    """Scale-standardized single-block ridge radial predictor returning (G, d_hat).

    ``shared`` is the inner product of the two scatter matrices, ``along`` the
    form of this block's along ``delta``.
    """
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
    step, axis = _direction(gradient)
    if step <= 0.0:
        return 0.0, 0.0
    error = d_n - float(axis @ d_n) * axis
    error -= float(axis @ error) * axis
    c_b = inv2 / block.count
    c_b2 = inv2 / (block.count * block.count)
    c_o2 = inv2 / (other.count * other.count)
    # Exact algebraic identity for unit axis: tr((I - aa^T) S (I - aa^T)) = tr(S) - a^T S a.
    transverse_trace = c_b * (block.trace - block.axial)
    risk = float(error @ error) * max(0.0, transverse_trace)
    uncertainty = c_b * (c_b2 * block.square + c_o2 * shared)
    axial = max(0.0, c_b * inv2 * along)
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


def _chord_overlap(left, right, meeting):
    """Exact 1D Gaussian-split excess likelihood ratio exp(-2 * max(0, F_1D - 2/(pi - 2))) in [0, 1]."""
    if meeting.length <= 0.0:
        return 1.0
    total_n = left.count + right.count
    p_l = left.count / total_n
    p_r = right.count / total_n
    s2_l = max(0.0, meeting.along[0] / left.count)
    s2_r = max(0.0, meeting.along[1] / right.count)
    # Both in units of the squared distance.
    within = (p_l * s2_l + p_r * s2_r) / meeting.length / meeting.length
    between = p_l * p_r
    if not math.isfinite(within):
        return 1.0
    if within <= 0.0:
        return 0.0
    f_1d = between / within
    f_gauss = 2.0 / (math.pi - 2.0)
    if f_1d <= f_gauss:
        return 1.0
    return math.exp(-2.0 * (f_1d - f_gauss))


def _adjusted_scale_distance(left, right, av, bv, meeting, rank):
    """Conjugate residualization & variance inflation weighted by 1D Gaussian-split excess likelihood ratio."""
    if not math.isfinite(av) or not math.isfinite(bv) or av <= 0.0 or bv <= 0.0 or left.mean.size == 0:
        return 0.0
    shape = _scale_distance(av, bv, left.count, right.count, rank)
    if not math.isfinite(shape) or shape <= 0.0:
        return 0.0
    log_gap = math.log(av / bv)
    if not math.isfinite(log_gap) or log_gap == 0.0:
        return shape
    overlap = _chord_overlap(left, right, meeting)
    if overlap <= 0.0:
        return shape
    delta = left.mean - right.mean
    along = [form * meeting.length**2 for form in meeting.along]
    g_l, dh_l = _block_scale_ridge(left, av, right, delta, meeting.shared, along[0])
    g_r, dh_r = _block_scale_ridge(right, bv, left, delta, meeting.shared, along[1])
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


def _expit(x):
    """1 / (1 + exp(-x)) without overflow."""
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def _log_mills(z):
    """log of the normal distribution over its density at z.

    Far in the lower tail use Laplace's continued fraction for the ratio
    itself; neither factor is then ever formed.
    """
    if z > -20.0:
        return math.log(0.5 * math.erfc(-z / math.sqrt(2.0))) + 0.5 * z * z + 0.5 * math.log(2.0 * math.pi)
    tail = -z
    for i in range(16, 0, -1):
        tail = -z + i / tail
    return -math.log(tail)


def _log_odds(p):
    """Log odds of a probability, bounded one rounding unit away from certainty."""
    p = min(p, 1.0 - np.finfo(float).eps)
    return math.log(p) - math.log1p(-p) if p > 0.0 else -math.inf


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
    table -= np.outer(normal, 2.0 * matmul(normal, table))
    u, singular, axes = _native.svd(table[1:])
    directions = np.vstack((np.zeros(len(singular)), u))
    directions -= np.outer(normal, 2.0 * matmul(normal, directions))
    return root, directions, singular**2 / (len(root) - 1), axes


def _scale_field(parts, prior):
    """One log variance at each original site of the quotient graph.

    Work in the same count-weighted basis as the centre contrasts. An
    additive constant (including choice of input units) projects out.
    """
    counts = np.array([part.count for part in parts])
    scales = np.array([part.trace + prior for part in parts]) / counts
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


@dataclass
class _Pair:
    """What a merge test knows of two blocks whatever surrounds them."""

    meeting: _Meeting
    distance: float
    shape: float
    evidence: float  # log evidence for a displacement beyond the other motions, less the entropy of the split
    mass: float
    missing: float
    duration: float


@dataclass
class _Background:
    variance: float
    rank: float
    spectrum: np.ndarray
    root_counts: np.ndarray
    directions: np.ndarray
    power: np.ndarray
    axes: np.ndarray
    scale_field: np.ndarray
    local_model: dict = None

    def __post_init__(self):
        self.upright = _native.Upright(self.axes.T)

    def _innovation(self, left, right, meeting):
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
        projection = matmul(contrast, self.directions)
        # A complete contrast basis has no orthogonal complement. Do not
        # contaminate a vanishing denominator with a squared rounding error.
        unexplained = 0.0
        if len(projection) < len(contrast) - 1:
            remainder = contrast - matmul(self.directions, projection)
            unexplained = remainder @ remainder

        d = left.mean.size
        iso = 2.0 * self.variance / d
        # W = A + B + iso I, for the scatter matrices A and B of the blocks.
        inner = left.trace + right.trace
        trace = inner + 2.0 * self.variance
        square = meeting.square + 2.0 * iso * inner + (iso * iso) * d
        # The orthogonal decomposition W = tr(W) I/d + W° gives the
        # fractions of squared scatter explained by radial and directional
        # variation. Charge only the latter to the other chart directions.
        directional = meeting.deviation / square
        shape = meeting.chart / trace
        shape.flat[:: len(shape) + 1] += iso / trace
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
        displacement = matmul(self.axes, left.mean - right.mean)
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
        update = np.sqrt(kept * loss / denominator) * projection
        response = kept[:, None] * shape + np.outer(update, matmul(update, shape))
        first = np.sum(response * shape)
        final = np.sum(response * response.T)
        # Squared norm and trace of W / tr(W) outside the centre subspace, by
        # difference; directly where that would cost more than half the digits.
        off = missed = 0.0
        rest = d - len(shape)
        if rest:
            seen = float(np.trace(meeting.chart))
            off = max(0.0, meeting.square - float(np.sum(meeting.chart**2))) + 2.0 * iso * max(0.0, inner - seen)
            off = (off + iso * iso * rest) / trace**2
            missed = (max(0.0, inner - seen) + iso * rest) / trace
            if np.finfo(float).eps * square / trace**2 > 2.0**-33 * (off + 2.0 * first - final):
                off, missed = self._remainder(left, right, iso, trace)
        full = pair_rank * (off + 2.0 * first - final)
        repeated = kept @ response.diagonal() + update @ matmul(response, update)
        radial_off = directional / pair_rank + missed / d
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
        return evidence - entropy, mass, missing, duration

    def _remainder(self, left, right, iso, trace):
        """Squared norm and trace of the normalized scatter outside the centre subspace."""
        r, d = self.axes.shape
        shape, found = np.empty((r, r)), np.empty(4)
        matrices = [left.source.matrix(block, (left, right)) for block in (left, right)]
        _native.call("fissure_shape", *matrices, iso, trace, self.axes, r, d, shape, found)
        return float(found[2]), float(found[3])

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
        mu0 = matmul(p_loc, lm["means"])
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
            eff *= _expit(math.log(rate * err) + _log_mills(z_a))
        exc_v = rate * math.expm1(eff)
        exc = exc_v / (1.0 + exc_v)
        if exc <= 0.0:
            return mu0, -math.inf
        ret = lm["retained"]
        losses = np.log1p(exc * (1.0 - ret) / ret)
        infl = 0.5 * float(p_loc @ (lm["dim0"] * lm["contr"] * losses))
        if infl <= 0.0:
            return mu0, -math.inf
        g_loc = float(hm @ matmul(lm["m_wit"], hm))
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

    def _pair(self, left, right):
        """Terms of the merge test that depend on the two blocks alone."""
        meeting = _Meeting(left, right, self.axes, self.upright)
        av = (left.trace + self.variance) / left.count
        bv = (right.trace + self.variance) / right.count
        delta = left.mean - right.mean
        distance = 0.25 * self.rank * float(delta @ delta) / (av + bv)
        shape = _adjusted_scale_distance(left, right, av, bv, meeting, self.rank)
        pair = _Pair(meeting, distance, shape, *self._innovation(left, right, meeting))
        meeting.chart = None
        return pair

    def _overlap_terms(self, left, right, pair, has_external=True):
        """Residual-independent terms of the shared-geometry log overlap."""
        mu0, log_noise = self._local_context(left, right, has_external)
        spread = (left.trace + self.variance) / left.count + (right.trace + self.variance) / right.count
        d_left = left.mean - mu0
        d_right = right.mean - mu0
        scale = float(d_left @ d_left + d_right @ d_right) / spread
        background = 0.25 * np.log1p(self.rank * scale * self.spectrum).sum()
        fraction = scale / (1.0 + scale)
        information = 0.5 * self.rank * fraction * fraction
        log_precision = math.log(information) - math.log1p(information) if information else -math.inf
        noise = log_noise + math.log(pair.missing)
        innovation = _expit(-noise) * np.logaddexp(0.0, pair.evidence) / pair.mass
        resolved = log_precision + background - pair.distance - pair.shape - innovation
        return resolved, pair.shape, innovation, pair.missing, noise, pair.duration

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


def _groups(labels):
    """Members of every label, in ascending order."""
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def _modules(quotient, labels, state):
    """Modularity modules of the blocks, separately inside every pilot state.

    A bridge of one vertex cannot then mix the origins of two states.
    """
    ptr, col, weight = quotient
    k = len(ptr) - 1
    home = np.empty(k, np.int64)
    for block, rows in enumerate(_groups(labels)):
        values, counts = np.unique(state[rows], return_counts=True)
        home[block] = values[np.argmax(counts)]
    module = np.empty(k, np.int32)
    states = []
    for value in np.unique(home):
        members = np.flatnonzero(home == value)
        place = np.full(k, -1)
        place[members] = np.arange(len(members))
        row = np.repeat(np.arange(k), np.diff(ptr))
        inside = (place[row] >= 0) & (place[col] >= 0)
        sums = np.bincount(place[row[inside]], weights=weight[inside], minlength=len(members))
        sub = np.r_[0, np.cumsum(np.bincount(place[row[inside]], minlength=len(members)))]
        total = sums.sum()
        found = np.arange(len(members))
        if total > 0.0:
            units = np.ceil(weight[inside] * (float(1 << np.finfo(np.float64).nmant) / total))
            found = _native.multilevel(sub, place[col[inside]], units)
        found = found + len(states)
        module[members] = found
        states += [value] * (int(found.max()) + 1 - len(states))
    return module, np.array(states)


def _background(x, eigenvalues, labels, owner, count, quotient, volume, state):
    d = len(eigenvalues)
    ptr, col, weight = quotient
    k = len(volume)
    parts = x.moments(owner, labels, np.bincount(labels, weights=count).astype(np.int64))
    # One prior observation from the stationary quotient. Conditional on an
    # edge, draw one observation at each endpoint. Half their expected
    # squared distance equals within-block variance plus between-block
    # displacement energy. A remote population cannot inflate a local
    # scale just by translating away from all its neighbours.
    means = np.stack([part.mean for part in parts])
    counts = np.array([part.count for part in parts], dtype=np.float64)
    variance = np.array([part.trace / part.count for part in parts])
    between = 0.0
    for i in range(k):
        delta = means[col[ptr[i]:ptr[i + 1]]] - means[i]
        between += float(weight[ptr[i]:ptr[i + 1]] @ np.einsum("ij,ij->i", delta, delta))
    radius2 = (volume @ variance + 0.5 * between) / volume.sum()
    within = x.pooled(parts)
    within.flat[:: d + 1] += radius2 / d
    rank = within.trace()**2 / np.einsum("ij,ij->", within, within)
    spectrum = eigenvalues + radius2 / d
    spectrum /= spectrum.sum()
    factors = _contrasts(counts, means)
    field = _scale_field(parts, radius2)

    # Log radial excess of every block, less the change of scale resolved by
    # one contact, both on the axes common to all blocks.
    metric = _native.Metric(within, np.sqrt(counts)[:, None] * means, len(x))
    dimension = metric.dimension
    second, fourth = x.whitened(owner, labels, means, metric)
    excess, noise = x.concentration(parts, metric, second, fourth, True)
    del metric
    pooled = second.sum() / len(x)
    scale = (second + pooled) / counts if pooled else np.ones(k)
    shift = np.empty(k)
    _native.call("fissure_exchange", k, ptr, col, weight, volume, scale, dimension, shift)
    freedom = np.maximum(0.0, counts - 1.0)

    # The same excess, the geometry of the centres and the memory of the walk
    # at the scale of the modularity modules, which do not depend on how
    # finely the proposals cut them.
    module, state = _modules(quotient, labels, state)
    km = len(state)
    z_mod = module[labels]
    q_mod = np.zeros((km, km))
    np.add.at(q_mod, (module[np.repeat(np.arange(k), np.diff(ptr))], module[col]), weight)
    vol_mod = q_mod.sum(axis=1)
    counts_m = np.bincount(module, weights=counts, minlength=km)
    means_m = np.zeros((km, d))
    np.add.at(means_m, module, counts[:, None] * means)
    means_m /= counts_m[:, None]
    unions = [
        Block(x, np.concatenate([parts[i].rows for i in members]), means_m[m], None, None, ())
        for m, members in enumerate(_groups(module))
    ]
    # The spread within a module adds that of its blocks' centres.
    centres = np.sqrt(counts)[:, None] * (means - means_m[module])
    within += matmul(centres.T, centres)
    metric = _native.Metric(within, np.sqrt(counts_m)[:, None] * means_m, len(x))
    del within
    second, fourth = x.whitened(owner, z_mod, means_m, metric)
    log_ratio = x.concentration(unions, metric, second, fourth, False)
    del metric
    pi_m = vol_mod / vol_mod.sum()
    centre = matmul(pi_m, means_m)
    offset = means_m - centre
    step = q_mod / vol_mod[:, None]
    back = matmul(step, matmul(step, means_m)) - centre
    offset2 = np.einsum("ij,ij->i", offset, offset)
    returned = np.einsum("ij,ij->i", back, offset)
    # Cut one unimodal population at its mode (Khintchine): each side's mean lies
    # within sqrt(3) of its own standard deviation, so the two means sit at most
    # sqrt(3) * (s_a + s_b) apart. Only the excess across Gabriel neighbours needs
    # a second population.
    gap2, width = np.empty((km, km)), np.empty((km, km))
    for m, part in enumerate(unions):
        delta = means_m - part.mean
        gap2[m] = np.einsum("ij,ij->i", delta, delta)
        along = part.forms(delta) / np.where(gap2[m] > 0.0, gap2[m], 1.0)
        width[m] = np.sqrt((along + radius2 / d) / part.count)
    del unions
    near = gap2 > 0.0
    beyond = np.maximum(0.0, 1.0 - 3.0 * (width + width.T) ** 2 / np.where(near, gap2, 1.0))
    slack = 1.0 - math.sqrt(np.finfo(float).eps)
    for m in range(km):
        filled = gap2[:, m, None] + gap2[m] < slack * gap2
        filled[m] = filled[:, m] = False
        near &= ~filled
    gap2 = np.where(near, gap2, 0.0)

    freedom_m = np.maximum(0.0, counts_m - 1.0)
    root = 1.0 / np.sqrt(vol_mod)
    walk = (q_mod * root[:, None]) * root - np.outer(np.sqrt(pi_m), np.sqrt(pi_m))
    walk *= walk
    eps = np.finfo(float).eps
    retained = np.clip(np.sum(walk, axis=1) / np.maximum(1.0 - pi_m, eps), eps, 1.0)
    reliable = np.exp(-log_ratio)
    witness = (reliable[:, None] * walk) * reliable[None, :]

    # Resistance between modules, relative to the harmonic mass of the pair.
    off = q_mod - np.diag(np.diag(q_mod))
    values, vectors = _native.eigh(np.diag(off.sum(axis=1)) - off)
    inverse = np.zeros(km)
    inverse[1:] = np.where(values[1:] > 0.0, 1.0 / np.where(values[1:] > 0.0, values[1:], 1.0), 0.0)
    pinv = matmul(vectors * inverse, vectors.T)
    diagonal = np.diag(pinv)
    resistance = np.maximum(0.0, diagonal[:, None] + diagonal[None, :] - 2.0 * pinv)
    harmonic = np.outer(vol_mod, vol_mod) / (vol_mod[:, None] + vol_mod[None, :])
    eta = harmonic * resistance / (counts_m[:, None] + counts_m[None, :])
    eta = np.where(state[:, None] == state[None, :], eta, np.inf)

    local_model = {
        "vol0": volume.copy(),
        "pi0": volume / volume.sum(),
        "diff0": excess - shift,
        "var0": noise,
        "dim0": dimension,
        "contr0": freedom / (freedom + d),
        "means": means_m,
        "vol": vol_mod,
        "pi": pi_m,
        "contr": freedom_m / (freedom_m + d),
        "d": d,
        "retained": retained,
        "m_wit": witness,
        "offset2": offset2,
        "returned": returned,
        "gap2": gap2,
        "beyond": beyond,
        "eta_w": eta,
        "mod_of_cand": module,
        "km": km,
    }
    return parts, _Background(radius2, rank, spectrum, *factors, field, local_model)


def _forest(links, volume):
    """The maximum-contact spanning forest in decreasing score order.

    Ranking by cut / sqrt(V_i + V_j) gives the contact current per incident
    volume. Keep direct contacts unless a path of stronger ones already
    joins their endpoints (Kruskal's algorithm).
    """
    i, j = np.nonzero(np.triu(links, 1))
    score = links[i, j] / np.sqrt(volume[i] + volume[j])
    parent = list(range(len(links)))

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = []
    for t in np.lexsort((j, i, -score)):
        a, b = root(int(i[t])), root(int(j[t]))
        if a != b:
            parent[a] = b
            pairs.append((int(i[t]), int(j[t])))
    return pairs


def coarsen(x, eigenvalues, owner, count, z, contacts):
    """Merge the strongest unsupported contact, then update the quotient graph.

    Returns the labels, the number of pairs tested, the merges in order, and
    the contacts and volumes of the remaining blocks. Consumes ``contacts``.
    """
    ptr, col, weight = quotient = contacts.quotient(z)
    k = len(ptr) - 1
    row = np.repeat(np.arange(k), np.diff(ptr))
    volume = np.bincount(row, weights=weight, minlength=k)
    links = np.zeros((k, k))
    links[row, col] = weight
    np.fill_diagonal(links, 0.0)
    if k == 1:
        return z, 0, [], links, volume
    parts, background = _background(x, eigenvalues, z, owner, count, quotient, volume, contacts.state)
    log_clock = math.log(contacts.clock)
    size = np.bincount(z, weights=np.diff(contacts.ptr))
    layout = contacts.arrange(z)
    grain = _native.call_int("fissure_pair_grain")
    generation = list(range(k))
    node = list(range(k))
    members = [[b] for b in range(k)]
    merges = []
    geometry, pairs, tested = {}, {}, {}

    def measure(forest):
        # The geometry of a pair depends on its own two blocks alone. A merge
        # makes the results of later pairs obsolete, so look ahead only while
        # the pairs in hand leave processors idle.
        fresh, load = {}, 0.0
        for i, j in forest:
            key = generation[i], generation[j]
            if key in geometry:
                continue
            fresh[key] = members[i], members[j]
            load += max(size[i] + size[j], grain)
            if load >= grain * _native.threads():
                break
        geometry.update(zip(fresh, layout.pairs(list(fresh.values())).tolist()))

    while True:
        forest = _forest(links, volume)
        for t, (i, j) in enumerate(forest):
            direct = links[i, j]
            around = links[[i, j]]
            around[[0, 1], [j, i]] = 0.0
            ai, aj = around.sum(axis=1).tolist()
            external = ai > 0.0 or aj > 0.0
            pair = generation[i], generation[j]
            if pair not in geometry:
                measure(forest[t:])
            residual, conductance, perimeter, mass, persist = geometry[pair]
            if (*pair, external) not in tested:
                if pair not in pairs:
                    pairs[pair] = background._pair(parts[i], parts[j])
                terms = background._overlap_terms(parts[i], parts[j], pairs[pair], external)
                # R = (1 + residual) / conductance. Work in log units, even when
                # the reciprocal of the conductance would be enormous.
                log_time = math.log1p(residual) - math.log(conductance) + log_clock
                base = log_time + 2.0 * math.log(perimeter) - math.log(mass / 3.0)
                tested[(*pair, external)] = base, terms
            base, terms = tested[(*pair, external)]
            bypass = 1.0
            if ai > 0.0 and aj > 0.0:
                # Other blocks conduct in parallel with the direct contact.
                # Shorting them all together bounds their conductance, and the
                # overlap never decreases with the residual: a pair below zero
                # at the bound cannot merge.
                most = 1.0 + (ai * aj) / ((ai + aj) * direct)
                if base + background._eval_overlap(terms, most * residual, persist) + math.log(most) < 0.0:
                    continue
                total = np.empty(1)
                _native.serial("fissure_bypass", k, links.copy(), i, j, total)
                bypass = max(1.0, float(total[0]) / direct)
            margin = base + background._eval_overlap(terms, bypass * residual, persist) + math.log(bypass)
            if margin >= 0.0:
                break
        else:
            break

        # Induced geometry depends only on the two blocks and the frozen
        # moments; a merge changes the parallel routes alone.
        merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
        node[i] = k + len(merges) - 1
        generation[i] = k + len(merges)
        members[i] = members[i] + members[j]
        members[j] = None
        parts[i] = pairs[pair].meeting.join(parts[i], parts[j])
        parts[j] = None
        volume[i] += volume[j]
        size[i] += size[j]
        links[i] += links[j]
        links[i, i] = 0.0
        links[:, i] = links[i]
        links[j] = links[:, j] = 0.0

    live = [i for i in range(k) if members[i] is not None]
    final = np.empty(k, np.int32)
    for label, i in enumerate(live):
        final[members[i]] = label
    return final[z], len(tested), merges, links[np.ix_(live, live)], volume[live]
