"""Tests for the numba code paths, MATLAB features and bug fixes."""

import warnings

import numpy as np
import pytest
from golden_cases import SYNTHETIC_PEAKS, make_synthetic

from msalign import Aligner, msalign

NATIVE = ["pchip", "cubic", "linear", "slinear", "zero"]


def _gaussians(x: np.ndarray, peaks: list, shift: float = 0.0, scale: float = 1.0, width: float = 3.0) -> np.ndarray:
    x_distorted = x * scale + shift
    return sum(np.exp(-(((x_distorted - peak) / width) ** 2)) for peak in peaks)


@pytest.fixture(scope="module")
def synthetic():
    return make_synthetic(n_signals=6)


@pytest.mark.parametrize("method", NATIVE)
def test_native_matches_scipy(synthetic, method):
    x, array = synthetic
    aligner = Aligner(x, array, SYNTHETIC_PEAKS, method=method, width=3)
    assert aligner._native
    for y in array:
        np.testing.assert_allclose(aligner.compute(y), aligner._compute_scipy(y), rtol=1e-12)


@pytest.mark.parametrize("method", NATIVE)
def test_compute_many_matches_compute(synthetic, method):
    x, array = synthetic
    aligner = Aligner(x, None, SYNTHETIC_PEAKS, method=method, width=3)
    shifts, scales = aligner.compute_many(array)
    expected = np.asarray([aligner.compute(y) for y in array])
    np.testing.assert_array_equal(shifts, expected[:, 0])
    np.testing.assert_array_equal(scales, expected[:, 1])


def test_compute_many_float32(synthetic):
    x, array = synthetic
    aligner = Aligner(x, None, SYNTHETIC_PEAKS, method="pchip", width=3)
    shifts, _scales = aligner.compute_many(array.astype(np.float32))
    expected, _ = aligner.compute_many(array.astype(np.float32).astype(np.float64))
    np.testing.assert_array_equal(shifts, expected)


def test_compute_many_empty():
    aligner = Aligner(np.arange(100.0), None, [20, 60])
    shifts, scales = aligner.compute_many(np.zeros((0, 100)))
    assert shifts.shape == (0,)
    assert scales.shape == (0,)


def test_unsorted_x_falls_back_to_scipy(synthetic):
    x, array = synthetic
    order = np.arange(len(x))[::-1]
    aligner = Aligner(x[order], array[:, order], SYNTHETIC_PEAKS, method="cubic", width=3)
    assert not aligner._native
    reference = Aligner(x, array, SYNTHETIC_PEAKS, method="cubic", width=3)
    np.testing.assert_allclose(aligner.compute(array[0][order]), reference.compute(array[0]), rtol=1e-6)


def test_quadratic_uses_scipy(synthetic):
    x, array = synthetic
    aligner = Aligner(x, array, SYNTHETIC_PEAKS, method="quadratic", width=3)
    assert not aligner._native
    aligner.run()
    assert aligner.apply().shape == array.shape


def test_native_realign_matches_scipy(synthetic):
    x, array = synthetic
    aligner = Aligner(x, array, SYNTHETIC_PEAKS, method="pchip", width=3)
    aligner.run()
    aligned = aligner.apply().copy()
    aligner._native = False
    np.testing.assert_allclose(aligner.apply(), aligned, rtol=1e-10, atol=1e-12)


def test_recovers_known_distortion():
    x = np.linspace(500, 1500, 5000)
    peaks = [700.0, 1000.0, 1300.0]
    array = np.vstack([_gaussians(x, peaks, shift, scale) for shift, scale in ((2.5, 1.0), (-4.0, 1.001))])
    aligner = Aligner(x, array, peaks, method="pchip", width=3, iterations=10, shift_range=(-10, 10))
    aligner.run()
    # peak `P` of a signal distorted by `x * scale + shift` sits at `(P - shift) / scale`; shift and scale trade off
    # against each other, so check where the reference peaks are mapped to rather than the raw values
    for i, (shift, scale) in enumerate(((2.5, 1.0), (-4.0, 1.001))):
        mapped = aligner.scale_opt[i, 0] * np.asarray(peaks) + aligner.shift_opt[i, 0]
        np.testing.assert_allclose(mapped, (np.asarray(peaks) - shift) / scale, atol=0.05)


def test_run_more_iterations(synthetic):
    """Previously `run(n_iterations=...)` with more iterations than at init raised IndexError."""
    x, array = synthetic
    aligner = Aligner(x, array, SYNTHETIC_PEAKS, width=3, iterations=2)
    aligner.run(n_iterations=8)
    assert aligner.n_iterations == 8
    assert aligner._search_space.shape[0] == 8


class TestSearchSpace:
    def test_latin_reproducible(self, synthetic):
        x, array = synthetic
        a = Aligner(x, array, SYNTHETIC_PEAKS, width=3, search_space="latin", seed=1)
        b = Aligner(x, array, SYNTHETIC_PEAKS, width=3, search_space="latin", seed=1)
        np.testing.assert_array_equal(a._search_space, b._search_space)
        np.testing.assert_array_equal(a.compute_many(array)[0], b.compute_many(array)[0])

    def test_latin_hypercube_property(self, synthetic):
        x, _ = synthetic
        aligner = Aligner(x, None, SYNTHETIC_PEAKS, width=3, search_space="latin", seed=0, grid_steps=10)
        n = 100
        for i in range(aligner.n_iterations):
            for j in range(2):
                # exactly one sample in each of the `n` strata
                strata = np.floor(aligner._search_space[i, :, j] * n).astype(int)
                np.testing.assert_array_equal(np.sort(strata), np.arange(n))

    def test_latin_recovers_shift(self):
        x = np.linspace(500, 1500, 5000)
        peaks = [700.0, 1000.0, 1300.0]
        aligner = Aligner(x, None, peaks, width=3, search_space="latin", seed=0, iterations=10, method="pchip")
        shift, scale = aligner.compute(_gaussians(x, peaks, shift=3.0))
        assert abs(shift + 3.0) < 0.5
        assert abs(scale - 1) < 1e-3

    def test_invalid(self, synthetic):
        x, _ = synthetic
        with pytest.raises(ValueError, match="Search space"):
            Aligner(x, None, SYNTHETIC_PEAKS, search_space="random")


class TestWidth:
    def test_sequence_and_callable_equal_scalar(self, synthetic):
        x, _array = synthetic
        scalar = Aligner(x, None, SYNTHETIC_PEAKS, width=3)
        sequence = Aligner(x, None, SYNTHETIC_PEAKS, width=[3, 3, 3])
        func = Aligner(x, None, SYNTHETIC_PEAKS, width=lambda peak: 3)
        for other in (sequence, func):
            np.testing.assert_array_equal(other._corr_sig_x, scalar._corr_sig_x)
            np.testing.assert_array_equal(other._corr_sig_y, scalar._corr_sig_y)

    def test_callable_receives_peak(self, synthetic):
        x, _ = synthetic
        aligner = Aligner(x, None, SYNTHETIC_PEAKS, width=lambda peak: peak / 500)
        np.testing.assert_allclose(aligner._get_widths(), np.asarray(SYNTHETIC_PEAKS) / 500)

    def test_wrong_length(self, synthetic):
        x, _ = synthetic
        with pytest.raises(ValueError, match="Number of widths"):
            Aligner(x, None, SYNTHETIC_PEAKS, width=[1, 2])

    @pytest.mark.parametrize("width", [0, -1, [1, 0, 1]])
    def test_not_positive(self, synthetic, width):
        x, _ = synthetic
        with pytest.raises(ValueError, match="above 0"):
            Aligner(x, None, SYNTHETIC_PEAKS, width=width)

    def test_larger_than_shift_warns(self, synthetic):
        x, _ = synthetic
        with pytest.warns(UserWarning, match="maximum allowed shift"):
            Aligner(x, None, SYNTHETIC_PEAKS, width=20, shift_range=(-10, 10))


class TestValidation:
    def test_reversed_shift_range(self, synthetic):
        x, _ = synthetic
        with pytest.raises(ValueError, match="increasing"):
            Aligner(x, None, SYNTHETIC_PEAKS, shift_range=(100, -100))

    def test_ratio_warns(self, synthetic):
        x, _ = synthetic
        with pytest.warns(UserWarning, match="ratio"):
            Aligner(x, None, SYNTHETIC_PEAKS, ratio=0.9)

    def test_ratio_ok(self, synthetic):
        x, _ = synthetic
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Aligner(x, None, SYNTHETIC_PEAKS, ratio=2.5, width=3)


def test_group(synthetic):
    x, array = synthetic
    plain = Aligner(x, array, SYNTHETIC_PEAKS, width=3, method="pchip")
    plain.run()
    grouped = Aligner(x, array, SYNTHETIC_PEAKS, width=3, method="pchip", group=True)
    grouped.run()

    peaks = np.asarray(SYNTHETIC_PEAKS)
    shifts, scales = plain.shift_opt.ravel().astype(float), plain.scale_opt.ravel().astype(float)
    expected = np.mean(scales[:, None] * peaks + shifts[:, None] - peaks)
    # plain results are stored as float32, hence the loose tolerance
    assert grouped.group_shift == pytest.approx(expected, abs=1e-3)
    np.testing.assert_allclose(grouped.shift_opt.ravel(), shifts - grouped.group_shift, rtol=1e-5, atol=1e-4)
    # mean correction is now zero
    corrected = grouped.scale_opt.astype(float) * peaks + grouped.shift_opt.astype(float) - peaks
    assert abs(corrected.mean()) < 1e-4


def test_group_single_signal(synthetic):
    x, array = synthetic
    aligner = Aligner(x, array[:1], SYNTHETIC_PEAKS, width=3, group=True)
    aligner.run()
    assert aligner.group_shift == 0.0


class TestReturns:
    def test_return_scales(self, synthetic):
        x, array = synthetic
        aligned, scales = msalign(x, array, SYNTHETIC_PEAKS, width=3, return_scales=True)
        assert aligned.shape == array.shape
        assert scales.shape == (array.shape[0], 1)

    def test_return_shifts_and_scales(self, synthetic):
        x, array = synthetic
        _aligned, shifts, scales = msalign(x, array, SYNTHETIC_PEAKS, width=3, return_shifts=True, return_scales=True)
        assert shifts.shape == scales.shape == (array.shape[0], 1)
        assert np.all(scales != 1)

    def test_only_shift_scales_are_one(self, synthetic):
        x, array = synthetic
        _, scales = msalign(x, array, SYNTHETIC_PEAKS, width=3, only_shift=True, return_scales=True)
        np.testing.assert_array_equal(scales, 1)


class TestShiftMode:
    def test_interpolate_keeps_x_units(self):
        x = np.linspace(500, 1500, 5000)  # 0.2 spacing
        peaks = [1000.0]
        y = _gaussians(x, peaks, shift=-1.3)
        aligner = Aligner(
            x, y[None, :], peaks, width=3, method="pchip", shift_mode="interpolate", return_shifts=True, iterations=10
        )
        assert not aligner._align_by_index
        aligner.run()
        aligned, shifts = aligner.apply()
        # fractional shift in x units, applied by interpolation
        assert shifts[0, 0] == pytest.approx(1.3, abs=0.02)
        assert x[np.argmax(aligned[0])] == pytest.approx(1000.0, abs=0.2)

    def test_index_is_default(self):
        x = np.linspace(500, 1500, 5000)
        aligner = Aligner(x, None, [1000.0], width=3, only_shift=True)
        assert aligner._align_by_index

    def test_invalid(self):
        with pytest.raises(ValueError, match="Shift mode"):
            Aligner(np.arange(10.0), None, [5], shift_mode="foo")
