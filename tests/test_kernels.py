"""Test numba kernels against scipy."""

import numpy as np
import pytest
import scipy.interpolate as si

from msalign import _kernels


def _scipy_reference(method: str, x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    if method == "pchip":
        return np.nan_to_num(si.PchipInterpolator(x, y, extrapolate=False)(xq))
    return si.interp1d(x, y, method, bounds_error=False, fill_value=0)(xq)


@pytest.mark.parametrize("n_points", [4, 5, 50, 2000])
@pytest.mark.parametrize("method", list(_kernels.NATIVE_METHODS))
def test_interpolation_matches_scipy(method, n_points):
    rng = np.random.default_rng(n_points)
    x = np.cumsum(rng.uniform(0.1, 2, n_points))
    y = rng.normal(size=n_points)
    y[n_points // 3 : n_points // 3 + 2] = 0  # flat region exercises PCHIP special cases
    # include points outside of the range and exactly on the knots
    xq = np.sort(np.concatenate([rng.uniform(x[0] - 5, x[-1] + 5, 5000), x]))

    expected = _scipy_reference(method, x, y, xq)
    coeffs = _kernels._build_coeffs(_kernels.NATIVE_METHODS[method], x, y)
    result = _kernels.evaluate(x, coeffs, xq)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", list(_kernels.NATIVE_METHODS))
def test_score_grid_matches_evaluate(method):
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.uniform(0.01, 1, 500)) + 100
    y = rng.normal(size=500)
    coeffs = _kernels._build_coeffs(_kernels.NATIVE_METHODS[method], x, y)
    table, inv_width = _kernels.make_lookup(x)
    corr_x = np.concatenate([np.linspace(120, 130, 21), np.linspace(200, 210, 21)])
    corr_y = rng.uniform(size=corr_x.size)
    scale_grid = np.repeat(np.linspace(0.9, 1.1, 5), 5)
    shift_grid = np.tile(np.linspace(-20, 20, 5), 5)

    scores = _kernels.score_grid(x, coeffs, table, inv_width, corr_x, corr_y, scale_grid, shift_grid)
    for i, (scale, shift) in enumerate(zip(scale_grid, shift_grid, strict=False)):
        expected = _kernels.evaluate(x, coeffs, scale * corr_x + shift) @ corr_y
        np.testing.assert_allclose(scores[i], expected, rtol=1e-12)


def test_lookup_non_uniform():
    # strongly non-uniform spacing requires walking beyond the first bucket guess
    x = np.concatenate([np.linspace(0, 1, 1000), np.linspace(1.5, 1000, 50)])
    table, inv_width = _kernels.make_lookup(x)
    rng = np.random.default_rng(1)
    for xq in np.concatenate([rng.uniform(0, 1000, 2000), x]):
        i = _kernels._lookup_interval(x, table, inv_width, xq)
        assert x[i] <= xq
        assert xq < x[i + 1] or i == len(x) - 2
