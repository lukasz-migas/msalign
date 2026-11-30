"""Numba kernels for interpolation and the alignment grid search.

Every supported interpolation method is expressed as a piecewise polynomial (`breaks`, `coeffs`) where
`coeffs[i]` holds the polynomial coefficients (highest power first) on the interval `[breaks[i], breaks[i + 1]]`.
The coefficients are computed with the same floating point operations as the scipy interpolators they replace, so
results agree with scipy to within rounding error. Evaluation outside of `[breaks[0], breaks[-1]]` returns 0, which
matches `interp1d(..., bounds_error=False, fill_value=0)` and
`np.nan_to_num(PchipInterpolator(..., extrapolate=False))`.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

# method codes understood by `_build_coeffs`
PCHIP, LINEAR, ZERO, CUBIC = 0, 1, 2, 3
NATIVE_METHODS = {"pchip": PCHIP, "linear": LINEAR, "slinear": LINEAR, "zero": ZERO, "cubic": CUBIC}
# minimum number of points required by the native implementation (scipy is used below that)
MIN_POINTS = 4


@njit(cache=True, nogil=True)
def _sign(value: float) -> float:
    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


@njit(cache=True, nogil=True)
def _pchip_edge(h0: float, h1: float, m0: float, m1: float) -> float:
    """One-sided three-point derivative estimate - same as `PchipInterpolator._edge_case`."""
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if _sign(d) != _sign(m0):
        return 0.0
    if _sign(m0) != _sign(m1) and abs(d) > 3.0 * abs(m0):
        return 3.0 * m0
    return d


@njit(cache=True, nogil=True)
def _pchip_derivatives(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """PCHIP derivatives - same as `PchipInterpolator._find_derivatives`."""
    n = x.shape[0]
    hk = x[1:] - x[:-1]
    mk = (y[1:] - y[:-1]) / hk
    dk = np.zeros(n)
    if n == 2:
        dk[0] = mk[0]
        dk[1] = mk[0]
        return dk
    for i in range(1, n - 1):
        m0, m1 = mk[i - 1], mk[i]
        if _sign(m1) != _sign(m0) or m1 == 0 or m0 == 0:
            dk[i] = 0.0
        else:
            w1 = 2 * hk[i] + hk[i - 1]
            w2 = hk[i] + 2 * hk[i - 1]
            dk[i] = 1.0 / ((w1 / m0 + w2 / m1) / (w1 + w2))
    dk[0] = _pchip_edge(hk[0], hk[1], mk[0], mk[1])
    dk[n - 1] = _pchip_edge(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3])
    return dk


@njit(cache=True, nogil=True)
def _not_a_knot_derivatives(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Derivatives of the not-a-knot cubic spline - same system as `CubicSpline(bc_type="not-a-knot")`.

    The tridiagonal system is solved with the Thomas algorithm. Requires at least 4 points.
    """
    n = x.shape[0]
    dx = x[1:] - x[:-1]
    slope = (y[1:] - y[:-1]) / dx
    sub = np.zeros(n)  # coefficient of s[i - 1]
    diag = np.zeros(n)
    sup = np.zeros(n)  # coefficient of s[i + 1]
    b = np.zeros(n)
    for i in range(1, n - 1):
        sub[i] = dx[i]
        diag[i] = 2 * (dx[i - 1] + dx[i])
        sup[i] = dx[i - 1]
        b[i] = 3 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i])
    d = x[2] - x[0]
    diag[0] = dx[1]
    sup[0] = d
    b[0] = ((dx[0] + 2 * d) * dx[1] * slope[0] + dx[0] ** 2 * slope[1]) / d
    d = x[n - 1] - x[n - 3]
    diag[n - 1] = dx[n - 3]
    sub[n - 1] = d
    b[n - 1] = (dx[n - 2] ** 2 * slope[n - 3] + (2 * d + dx[n - 2]) * dx[n - 3] * slope[n - 2]) / d

    # forward sweep
    for i in range(1, n):
        w = sub[i] / diag[i - 1]
        diag[i] -= w * sup[i - 1]
        b[i] -= w * b[i - 1]
    # back substitution
    s = np.zeros(n)
    s[n - 1] = b[n - 1] / diag[n - 1]
    for i in range(n - 2, -1, -1):
        s[i] = (b[i] - sup[i] * s[i + 1]) / diag[i]
    return s


@njit(cache=True, nogil=True)
def _hermite_coeffs(x: np.ndarray, y: np.ndarray, dydx: np.ndarray) -> np.ndarray:
    """Piecewise polynomial coefficients of a cubic Hermite spline - same as `CubicHermiteSpline`."""
    m = x.shape[0] - 1
    c = np.empty((m, 4))
    for i in range(m):
        dx = x[i + 1] - x[i]
        slope = (y[i + 1] - y[i]) / dx
        t = (dydx[i] + dydx[i + 1] - 2 * slope) / dx
        c[i, 0] = t / dx
        c[i, 1] = (slope - dydx[i]) / dx - t
        c[i, 2] = dydx[i]
        c[i, 3] = y[i]
    return c


@njit(cache=True, nogil=True)
def _build_coeffs(method: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Build piecewise polynomial coefficients for given method. Breakpoints are `x`."""
    m = x.shape[0] - 1
    if method == PCHIP:
        return _hermite_coeffs(x, y, _pchip_derivatives(x, y))
    if method == CUBIC:
        return _hermite_coeffs(x, y, _not_a_knot_derivatives(x, y))
    if method == LINEAR:
        c = np.empty((m, 2))
        for i in range(m):
            c[i, 0] = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
            c[i, 1] = y[i]
        return c
    # ZERO - an extra trailing row holds `y[-1]` which scipy returns at exactly `x[-1]`
    c = np.empty((m + 1, 1))
    for i in range(m + 1):
        c[i, 0] = y[i]
    return c


@njit(cache=True, nogil=True)
def make_lookup(breaks: np.ndarray, max_factor: int = 4) -> tuple[np.ndarray, float]:
    """Make a bucket lookup table for fast interval search in `breaks`.

    The range of `breaks` is split into uniform buckets whose width is close to the smallest interval (capped at
    `max_factor` buckets per interval) and every bucket stores the interval that contains its left edge. A query then
    only needs one multiplication and, typically, a single comparison to find its interval.

    Returns
    -------
    table : np.ndarray
        interval index for each bucket
    inv_width : float
        inverse of the bucket width
    """
    m = breaks.shape[0] - 1
    span = breaks[m] - breaks[0]
    min_dx = span
    for i in range(m):
        min_dx = min(min_dx, breaks[i + 1] - breaks[i])
    n_buckets = max(m, min(int(span / min_dx) + 1, max_factor * m))
    inv_width = n_buckets / span
    table = np.empty(n_buckets + 1, dtype=np.int64)
    i = 0
    for b in range(n_buckets + 1):
        edge = breaks[0] + b / inv_width
        while i < m - 1 and breaks[i + 1] <= edge:
            i += 1
        table[b] = i
    return table, inv_width


@njit(cache=True, nogil=True, inline="always")
def _lookup_interval(breaks: np.ndarray, table: np.ndarray, inv_width: float, xq: float) -> int:
    """Find `i` such that `breaks[i] <= xq < breaks[i + 1]` (last interval is closed) using the lookup table.

    Assumes `breaks[0] <= xq <= breaks[-1]`.
    """
    m = breaks.shape[0] - 1
    i = table[min(int((xq - breaks[0]) * inv_width), table.shape[0] - 1)]
    # rounding of the bucket edge can place us one interval too far
    while i > 0 and breaks[i] > xq:
        i -= 1
    while i < m - 1 and breaks[i + 1] <= xq:
        i += 1
    return i


@njit(cache=True, nogil=True, inline="always")
def _horner(coeffs: np.ndarray, i: int, s: float) -> float:
    """Evaluate polynomial `i` at local coordinate `s`, mapping NaN to 0."""
    value = coeffs[i, 0]
    for k in range(1, coeffs.shape[1]):
        value = value * s + coeffs[i, k]
    if np.isnan(value):
        return 0.0
    return value


@njit(cache=True, nogil=True)
def evaluate(breaks: np.ndarray, coeffs: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Evaluate piecewise polynomial at points `xq`, returning 0 outside of the breakpoints.

    Uses a linear walk, so it is fastest when `xq` is sorted (but correct for any order).
    """
    m = breaks.shape[0] - 1
    lo, hi = breaks[0], breaks[m]
    zero_order_end = coeffs.shape[0] == breaks.shape[0]
    out = np.zeros(xq.shape[0])
    i = 0
    for j in range(xq.shape[0]):
        x = xq[j]
        if not (lo <= x <= hi):
            continue
        if zero_order_end and x == hi:
            out[j] = coeffs[m, 0]
            continue
        if breaks[i] > x:
            i = 0
        while i < m - 1 and breaks[i + 1] <= x:
            i += 1
        out[j] = _horner(coeffs, i, x - breaks[i])
    return out


@njit(cache=True, nogil=True)
def score_grid(
    breaks: np.ndarray,
    coeffs: np.ndarray,
    table: np.ndarray,
    inv_width: float,
    corr_x: np.ndarray,
    corr_y: np.ndarray,
    scale_grid: np.ndarray,
    shift_grid: np.ndarray,
) -> np.ndarray:
    """Correlation between the signal and the synthetic target for every (scale, shift) pair on the grid.

    This fuses `interpolate(scale * corr_x + shift) @ corr_y` without materialising the large intermediate matrix.
    """
    m = breaks.shape[0] - 1
    lo, hi = breaks[0], breaks[m]
    zero_order_end = coeffs.shape[0] == breaks.shape[0]
    n_grid = scale_grid.shape[0]
    scores = np.empty(n_grid)
    for g in range(n_grid):
        scale, shift = scale_grid[g], shift_grid[g]
        total = 0.0
        for j in range(corr_x.shape[0]):
            xq = scale * corr_x[j] + shift
            if not (lo <= xq <= hi):
                continue
            if zero_order_end and xq == hi:
                total += coeffs[m, 0] * corr_y[j]
                continue
            i = _lookup_interval(breaks, table, inv_width, xq)
            total += _horner(coeffs, i, xq - breaks[i]) * corr_y[j]
        scores[g] = total
    return scores


@njit(cache=True, nogil=True)
def search(
    breaks: np.ndarray,
    coeffs: np.ndarray,
    table: np.ndarray,
    inv_width: float,
    corr_x: np.ndarray,
    corr_y: np.ndarray,
    search_space: np.ndarray,
    shift_range: np.ndarray,
    scale_range: np.ndarray,
    reduce_range_factor: float,
) -> tuple[float, float]:
    """Multi-resolution grid search for the optimal shift and scale of one signal.

    `search_space` has shape `(n_iterations, n_grid, 2)` with values in [0, 1] where the last axis is (scale, shift).
    """
    scale_lo, scale_hi = scale_range[0], scale_range[1]
    shift_lo, shift_hi = shift_range[0], shift_range[1]
    scale_opt, shift_opt = 1.0, 0.0
    for n_iter in range(search_space.shape[0]):
        scale_span = scale_hi - scale_lo
        shift_span = shift_hi - shift_lo
        scale_grid = scale_lo + search_space[n_iter, :, 0] * scale_span
        shift_grid = shift_lo + search_space[n_iter, :, 1] * shift_span
        scores = score_grid(breaks, coeffs, table, inv_width, corr_x, corr_y, scale_grid, shift_grid)
        i_max = np.argmax(scores)
        scale_opt = scale_grid[i_max]
        shift_opt = shift_grid[i_max]
        # readjust grid for next iteration
        scale_lo = scale_opt + -0.5 * scale_span * reduce_range_factor
        scale_hi = scale_opt + 0.5 * scale_span * reduce_range_factor
        shift_lo = shift_opt + -0.5 * shift_span * reduce_range_factor
        shift_hi = shift_opt + 0.5 * shift_span * reduce_range_factor
    return shift_opt, scale_opt


@njit(cache=True, nogil=True)
def compute_one(
    method: int,
    x: np.ndarray,
    table: np.ndarray,
    inv_width: float,
    y: np.ndarray,
    corr_x: np.ndarray,
    corr_y: np.ndarray,
    search_space: np.ndarray,
    shift_range: np.ndarray,
    scale_range: np.ndarray,
    reduce_range_factor: float,
) -> tuple[float, float]:
    """Compute optimal shift and scale for a single signal. `table` and `inv_width` come from `make_lookup(x)`."""
    coeffs = _build_coeffs(method, x, y)
    return search(
        x, coeffs, table, inv_width, corr_x, corr_y, search_space, shift_range, scale_range, reduce_range_factor
    )


@njit(cache=True, parallel=True)
def compute_many(
    method: int,
    x: np.ndarray,
    table: np.ndarray,
    inv_width: float,
    array: np.ndarray,
    corr_x: np.ndarray,
    corr_y: np.ndarray,
    search_space: np.ndarray,
    shift_range: np.ndarray,
    scale_range: np.ndarray,
    reduce_range_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal shift and scale for every signal (row) of `array` in parallel."""
    n_signals = array.shape[0]
    shifts = np.empty(n_signals)
    scales = np.empty(n_signals)
    for i in prange(n_signals):
        y = np.ascontiguousarray(array[i]).astype(np.float64)
        shifts[i], scales[i] = compute_one(
            method, x, table, inv_width, y, corr_x, corr_y, search_space, shift_range, scale_range, reduce_range_factor
        )
    return shifts, scales


@njit(cache=True, nogil=True)
def realign_one(method: int, x: np.ndarray, y: np.ndarray, shift: float, scale: float) -> np.ndarray:
    """Interpolate `y` sampled at `(x - shift) / scale` back onto `x`."""
    x_new = (x - shift) / scale
    coeffs = _build_coeffs(method, x_new, y)
    return evaluate(x_new, coeffs, x)


@njit(cache=True, parallel=True)
def realign_many(method: int, x: np.ndarray, array: np.ndarray, shifts: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Realign every signal (row) of `array` in parallel."""
    out = np.empty((array.shape[0], array.shape[1]))
    for i in prange(array.shape[0]):
        y = np.ascontiguousarray(array[i]).astype(np.float64)
        out[i] = realign_one(method, x, y, shifts[i], scales[i])
    return out
