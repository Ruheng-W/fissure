"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import LinAlgWarning as _LinAlgWarning, solve as _solve_spd
from scipy.special import expit, log_ndtr

from ._propose import _groups, contract
from ._support import tiles


@dataclass
class _Moments:
    count: int
    mean: np.ndarray
    scatter: np.ndarray
    # A weighted contrast of these rows of the proposal table has exactly
    # the mean displacement of this block relative to another one.
    members: tuple = ()

    def join(self, other):
        n = self.count + other.count
        weight = other.count / n
        change = other.mean - self.mean
        return _Moments(
            n,
            self.mean + weight * change,
            self.scatter + other.scatter + self.count * weight * np.outer(change, change),
            self.members + other.members,
        )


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


def _radial_noise(x, labels, owner, parts, within, quotient, volume):
    """Estimate excess radial scatter, conditioning out centre contrasts.

    Whiten by within/n + between/(k-1). Form the between scatter *after*
    standardizing on the residual: otherwise an arbitrarily distant group
    can erase the residual directions by cancellation in a Gram matrix.
    """
    n, d = x.shape
    k = len(parts)
    means = np.stack([part.mean for part in parts])
    counts = np.asarray([part.count for part in parts])
    factor = np.linalg.cholesky(within)
    contrasts = np.sqrt(counts)[:, None] * means
    white = np.linalg.solve(factor, contrasts.T).T
    # Complete the right basis, but never form a k-by-k matrix when k > d.
    _, singular, vt = np.linalg.svd(white, full_matrices=k < d)
    singular = np.pad(singular, (0, d - len(singular)))
    dimension = np.sum(1.0 / (1.0 + singular**2))
    scales = np.hypot(1.0 / math.sqrt(n), singular / math.sqrt(k - 1))
    whitening = np.linalg.solve(factor.T, vt.T / scales)
    log_ratio = np.zeros(k)
    variance = np.zeros(k)
    radii = np.zeros(k)
    fourth = np.zeros(k)
    scatter = np.zeros((k, d, d))
    for i, block in _blocks(x, labels, owner):
        residuals = (block - means[i]) @ whitening
        radius2 = np.einsum("ij,ij->i", residuals, residuals)
        radii[i] += radius2.sum()
        fourth[i] += radius2 @ radius2
        scatter[i] += residuals.T @ residuals
    for i, part in enumerate(parts):
        total = radii[i]
        if total == 0.0:
            continue
        m = part.count
        shape = scatter[i] / total
        expected = (1.0 + 2.0 * np.sum(shape * shape)) * (m - 1) / (m + 1)
        observed = m * fourth[i] / (total * total)
        log_ratio[i] = math.log(observed / expected)
        variance[i] = _haar_variance(shape, m - 1) / expected**2
    # Common log excess constrained to be nonnegative. The null and an
    # exponential scale alternative have equal prior odds. Marginalize the
    # latter against the normal approximation to the measured log moment;
    # weight the unpenalized effect estimate by its posterior support.
    # A change in the local scale of neighboring populations also
    # broadens radii. Subtract its observable log moment *before* fitting
    # the common excess. Both expectations refer to the stationary walk.
    # One prior residual per fitted centre accounts for the lost degree
    # of freedom; all observations contribute to the common unit.
    shares = volume / volume.sum()
    prior = radii.sum() / n
    scale = (radii + prior) / counts if prior else np.ones(k)
    explained = _exchange(
        quotient.indptr, quotient.indices, quotient.data, volume, scale, dimension
    )
    effect = max(0.0, shares @ (log_ratio - explained))
    error = math.sqrt((shares * shares) @ variance)
    # Finite-sample Wishart effective-rank contraction for each m-row block
    # (df = m_i - 1) in d dimensions: E[tr(T^2)] ~ 1/d + 1/h -> h / (h + d).
    dof = np.maximum(0.0, counts - 1.0)
    contraction = dof / (dof + d)
    rate = 1.0 + 0.5 * d * float(shares @ contraction)
    if effect and error:
        a = effect / error - rate * error
        log_bf = math.log(rate * error) + 0.5 * math.log(2 * math.pi) + log_ndtr(a) + 0.5 * a * a
        effect *= expit(log_bf)
    excess = rate * math.expm1(effect)
    return dimension * contraction, excess / (1.0 + excess), np.exp(-log_ratio)


def _uncertainty(quotient, volume, dimension, excess, reliability):
    """Log volume of scale uncertainty after observing a quotient step.

    For each centred block indicator, r is the fraction of its squared
    norm retained by one step, i.e. its conditional chi-square contraction.
    Average log volumes under the same walk, not uniformly over blocks.
    """
    pi = volume / volume.sum()
    inv = 1.0 / np.sqrt(volume)
    walk = quotient.multiply(inv[:, None]).multiply(inv).tocsr()
    # Q = walk - sqrt(pi) sqrt(pi)'. Its squared row norms are the row
    # norms of walk squared minus pi. Only round-off can put r outside
    # [0, 1]; below machine resolution the contraction is unresolvable.
    norm2 = np.asarray(walk.multiply(walk).sum(axis=1)).ravel() - pi
    retained = np.clip(norm2 / (1.0 - pi), np.finfo(float).eps, 1.0)
    losses = np.log1p(excess * (1.0 - retained) / retained)
    inflation = 0.5 * float(pi @ (dimension * losses))
    # Effective contrast count sum_ij rel[i] Q[i,j]^2 rel[j], weighting each
    # block's radial reliability by its own 1-step variance retention R_i so
    # weakly retained heavy-tail cones cannot accumulate O(K) phantom witnesses.
    rel = reliability * retained
    a = rel * np.sqrt(pi)
    witnesses = rel @ (walk.multiply(walk) @ rel)
    witnesses += (pi @ rel) ** 2 - 2.0 * (a @ (walk @ a))
    # The Poisson zero-witness probability discounts only *excess* volume;
    # the reference likelihood itself is evaluated for each candidate pair.
    if inflation == 0.0:
        return -math.inf
    log_excess = inflation + math.log(-math.expm1(-inflation))
    return log_excess - max(0.0, witnesses)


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
    scales = np.array([part.scatter.trace() + prior for part in parts]) / counts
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

    def _innovation(self, left, right):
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

        scatter = left.scatter + right.scatter
        d = len(scatter)
        scatter.flat[:: d + 1] += 2.0 * self.variance / d
        pair_scatter = scatter.copy()
        trace = scatter.trace()
        variance = trace / ((a + b) * self.rank)
        square = np.sum(scatter * scatter)
        spherical = trace**2 / (d * square)
        # The orthogonal decomposition W = tr(W) I/d + W° gives the
        # fractions of squared scatter explained by radial and directional
        # variation. Charge only the latter to the other chart directions.
        scatter.flat[:: d + 1] -= trace / d
        directional = np.sum(scatter * scatter) / square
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
        noise = self.log_noise + math.log(missing)
        cost = expit(-noise) * np.logaddexp(0.0, evidence - entropy) / mass
        return cost, missing, noise, duration

    def _overlap_terms(self, left, right):
        """Residual-independent terms of the shared-geometry log overlap."""
        # Fitting the centre spends one degree of freedom. Add one prior
        # observation at the mean squared radius, for m-1+1 = m in total.
        av = (left.scatter.trace() + self.variance) / left.count
        bv = (right.scatter.trace() + self.variance) / right.count
        spread = av + bv
        scale = (left.mean @ left.mean + right.mean @ right.mean) / spread
        delta = left.mean - right.mean
        distance = 0.25 * self.rank * (delta @ delta) / spread
        shape = _scale_distance(av, bv, left.count, right.count, self.rank)
        # Reciprocal RMS affinity of independent centres with this spectrum.
        background = 0.25 * np.log1p(self.rank * scale * self.spectrum).sum()
        fraction = scale / (1.0 + scale)
        information = 0.5 * self.rank * fraction * fraction
        log_precision = math.log(information) - math.log1p(information) if information else -math.inf
        resolved = log_precision + background - distance - shape
        innovation, missing, noise, duration = self._innovation(left, right)
        resolved -= innovation
        return resolved, shape, innovation, missing, noise, duration

    @staticmethod
    def _eval_overlap(terms, residual):
        # The odds of an unresolved scale on a chart are the energy
        # orthogonal to the observed step relative to the unit energy
        # along it: C*R - 1. Condition these odds and the uncertainty
        # volume on exactly the same missing fraction. Only the
        # unresolved part is neutral to a change of scale.
        resolved, shape, innovation, missing, noise, duration = terms
        odds = residual * missing
        log_odds = math.log(odds) if odds else -math.inf
        chart = np.logaddexp(log_odds, -shape) - math.log1p(odds)
        # An observed jump pays the full unexplained displacement. Along
        # a chart only the aligned rate is observable; averaging its
        # survival over unit exponential time gives 1 / (1 + rate).
        chart += duration - math.log1p(innovation / (1.0 + residual))
        return float(np.logaddexp(noise, max(resolved, chart)))


def _background(x, eigenvalues, labels, owner, quotient, volume):
    parts = [None] * len(volume)
    for i, block in _blocks(x, labels, owner):
        mean = block.mean(axis=0)
        delta = block - mean
        part = _Moments(len(block), mean, delta.T @ delta)
        parts[i] = part if parts[i] is None else parts[i].join(part)
    # One prior observation from the stationary quotient. Conditional on an
    # edge, draw one observation at each endpoint. Half their expected
    # squared distance equals within-block variance plus between-block
    # displacement energy. A remote population cannot inflate a local
    # scale just by translating away from all its neighbours.
    means = np.stack([part.mean for part in parts])
    variance = np.asarray([part.scatter.trace() / part.count for part in parts])
    i, j, weight = _edges(quotient)
    delta = means[i] - means[j]
    between = weight @ np.einsum("ij,ij->i", delta, delta)
    radius2 = (volume @ variance + 0.5 * between) / volume.sum()
    d = len(eigenvalues)
    within = sum(part.scatter for part in parts)
    within.flat[:: d + 1] += radius2 / d
    rank = within.trace()**2 / np.sum(within * within)
    spectrum = eigenvalues + radius2 / d
    spectrum /= spectrum.sum()
    radial = _radial_noise(x, labels, owner, parts, within, quotient, volume)
    uncertainty = _uncertainty(quotient, volume, *radial)
    for i, part in enumerate(parts):
        part.members = (i,)
    factors = _contrasts([part.count for part in parts], means)
    field = _scale_field(parts, radius2)
    return parts, _Background(radius2, rank, spectrum, uncertainty, *factors, field)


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


def _merge_base(w, energy, variation, left, right, background, a, b, log_clock):
    """Induced heat-content geometry and base support for one adjacent pair."""
    rows = np.concatenate((left, right))
    n = len(left)
    volume = np.asarray(w[rows][:, rows].sum(axis=1)).ravel()
    e_sub = energy[rows][:, rows]
    area = variation[rows][:, rows]
    cut = area[:n, n:].sum()
    va, vb = volume[:n].sum(), volume[n:].sum()
    mass = va * vb / (va + vb)
    current = volume.copy()
    current[:n] /= va
    current[n:] /= -vb
    voltage, residual, scale = _voltage(e_sub, current, n)
    ov_terms = background._overlap_terms(a, b)
    log_support = background._eval_overlap(ov_terms, residual)
    perimeter = _interface(area, voltage, current, volume, mass, 1.0 + residual, cut)
    # R = (1 + residual) / scale. Work in log units, even when the
    # reciprocal of the boundary's conductance would be enormous.
    log_time = math.log1p(residual) - math.log(scale) + log_clock
    base = log_time + 2.0 * math.log(perimeter) - math.log(mass / 3.0)
    return base, residual, ov_terms, log_support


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


def coarsen(x, eigenvalues, owner, z, w, energy, variation, clock):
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
    parts, background = _background(x, eigenvalues, z, owner, quotient, volume)
    log_clock = math.log(clock)
    ext_arr = np.array([sum(row.values()) for row in links], dtype=np.float64)
    generation = list(range(k))
    node = list(range(k))
    merges = []
    base_cache = {}
    comparisons = 0
    while True:
        for i, j in _frontier(links, volume):
            identity = (generation[i], generation[j])
            if identity not in base_cache:
                comparisons += 1
                base_cache[identity] = _merge_base(
                    w, energy, variation, group[i], group[j], background, parts[i], parts[j], log_clock
                )
            base, residual, ov_terms, log_support = base_cache[identity]
            c_dir = links[i].get(j, 0.0)
            ai = ext_arr[i] - c_dir
            aj = ext_arr[j] - c_dir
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
            if base + background._eval_overlap(ov_terms, k_max * residual) + math.log(k_max) < 0.0:
                continue
            kappa = _dc_bypass(links, i, j, ext_arr)
            if kappa > 1.0:
                log_support = background._eval_overlap(ov_terms, kappa * residual)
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
        c_ij = links[i].pop(j)
        del links[j][i]
        ext_arr[i] += ext_arr[j] - 2.0 * c_ij
        ext_arr[j] = 0.0
        for t, weight in links[j].items():
            del links[t][j]
            links[i][t] = links[t][i] = links[i].get(t, 0.0) + weight
        links[j].clear()

    result = np.empty_like(z)
    for label, rows in enumerate(r for r in group if r is not None):
        result[rows] = label
    return result, comparisons, merges


def _edges(quotient):
    terms = quotient.tocoo()
    return terms.row, terms.col, terms.data
