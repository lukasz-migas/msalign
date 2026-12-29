"""Main alignment class."""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from msalign import _kernels
from msalign.utilities import check_xy, convert_peak_values_to_index, generate_function, shift, time_loop

METHODS = ["pchip", "zero", "slinear", "quadratic", "cubic", "linear"]
SEARCH_SPACES = ["regular", "latin"]
SHIFT_MODES = ["index", "interpolate"]
LOGGER = logging.getLogger(__name__)

WidthType = float | Sequence[float] | Callable[[float], float]


class Aligner:
    """Signal calibration and alignment by reference peaks.

    A Python port of the MSALIGN function from MATLAB's Bioinformatics Toolbox (see references).

    Every signal is compared against a synthetic target made of Gaussian pulses centred at the reference `peaks`. The
    optimal shift and scale of the x-axis is found by an exhaustive search over a multi-resolution grid that gets
    finer at every iteration. Signals are then interpolated back onto the original x-axis.

    The search and the re-alignment use numba kernels for the 'pchip', 'cubic', 'linear', 'slinear' and 'zero'
    methods; 'quadratic' uses scipy.

    See the "Differences from MATLAB" page in the documentation for a detailed comparison with the MATLAB version.

    References
    ----------
    Monchamp, P., Andrade-Cetto, L., Zhang, J.Y., and Henson, R. (2007) Signal Processing Methods for Mass
    Spectrometry. In Systems Bioinformatics: An Engineering Case-Based Approach, G. Alterovitz and M.F. Ramoni, eds.
    Artech House Publishers).
    MSALIGN: https://www.mathworks.com/help/bioinfo/ref/msalign.html

    Parameters
    ----------
    x : np.ndarray
        1D array of separation units (N). The number of elements of `x` must equal `array.shape[1]`.
    array : np.ndarray, optional
        2D array of intensities that must have common separation units (M x N) where M is the number of signals and N
        is number of points in each signal. Can be `None` if you only intend to use `compute` / `compute_many`.
    peaks : list of float
        reference peaks that must be found in the `x` array.
    method : str
        interpolation method. One of 'pchip', 'zero', 'slinear', 'quadratic', 'cubic' or 'linear'. Default: 'cubic'.
        The MATLAB version uses 'pchip'.
    width : float, list of float or callable
        width (standard deviation) of the Gaussian pulses in separation units. Can be a single value, one value per
        peak or a callable that receives the peak position and returns its width. Default: 10
    ratio : float
        scaling value that determines the size of the window around every alignment peak. The synthetic signal is
        compared to the input signal within these regions. Should be above 1. Default: 2.5
    resolution : int
        number of points used to sample every Gaussian pulse. Default: 100
    iterations : int
        number of refinement iterations. Increasing this value will (slightly) slow down the function but will
        improve accuracy. Default: 5
    grid_steps : int
        number of steps in each dimension of the search grid. Default: 20
    shift_range : tuple of float
        minimum and maximum allowed shift. Default: (-100, 100)
    weights : list of float, optional
        weight of each peak. Must be the same length as `peaks`. Default: all ones
    return_shifts : bool
        if True, `apply` also returns the shift applied to each signal. Default: False
    align_by_index : bool
        if True, alignment is done on index rather than `x` values - peaks are converted to the nearest index and
        `shift_range` and `width` are interpreted in index units. Default: False
    only_shift : bool
        if True, signals are only shifted and not rescaled. Always True when a single peak is provided. Default: False
    search_space : str
        type of search space. 'regular' uses a regular grid (default), 'latin' uses a latin hypercube sample of the
        same size, generated once for every iteration (as in MATLAB).
    seed : int, optional
        random seed used to generate the 'latin' search space.
    group : bool
        if True, shifts are re-centred so that their mean correction across all signals and peaks is zero, i.e. the
        signals are aligned to each other rather than to the reference peaks. The average correction is stored in
        `group_shift`. Only applies to `run`. Default: False
    return_scales : bool
        if True, `apply` also returns the scale applied to each signal (after shifts if `return_shifts` is set).
        Default: False
    shift_mode : str
        how `only_shift` is applied. 'index' (default) converts the alignment to index units and applies an integer
        shift without interpolation. 'interpolate' keeps `x` units and applies a fractional shift by interpolation,
        as in MATLAB.
    """

    _method, _gaussian_ratio, _gaussian_resolution, _gaussian_width, _n_iterations = None, None, None, None, None
    _corr_sig_l, _corr_sig_x, _corr_sig_y, _reduce_range_factor, _scale_range = None, None, None, None, None
    _search_space, _computed = None, False

    def __init__(
        self,
        x: np.ndarray,
        array: np.ndarray | None,
        peaks: Iterable[float],
        method: str = "cubic",
        width: WidthType = 10,
        ratio: float = 2.5,
        resolution: int = 100,
        iterations: int = 5,
        grid_steps: int = 20,
        shift_range: tuple[float, float] | None = None,
        weights: Sequence[float] | None = None,
        return_shifts: bool = False,
        align_by_index: bool = False,
        only_shift: bool = False,
        search_space: str = "regular",
        seed: int | None = None,
        group: bool = False,
        return_scales: bool = False,
        shift_mode: str = "index",
    ):
        self.x = np.asarray(x)
        if array is not None:
            self.array = check_xy(self.x, np.asarray(array))
        else:
            self.array = np.empty((0, len(self.x)))

        self.n_signals = self.array.shape[0]
        self.array_aligned = np.zeros_like(self.array)
        self.peaks = list(peaks)

        # set attributes
        self.n_peaks = len(self.peaks)

        # accessible attributes
        self.scale_opt = np.ones((self.n_signals, 1), dtype=np.float32)
        self.shift_opt = np.zeros((self.n_signals, 1), dtype=np.float32)
        self.shift_values = np.zeros_like(self.shift_opt)
        self.scale_values = np.ones_like(self.scale_opt)
        self.group_shift = 0.0

        self.method = method
        self.gaussian_ratio = ratio
        self.gaussian_resolution = resolution
        self.gaussian_width = width
        self.n_iterations = iterations
        self.grid_steps = grid_steps
        if shift_range is None:
            shift_range = [-100, 100]
        self.shift_range = shift_range
        self.weights = weights
        if search_space not in SEARCH_SPACES:
            raise ValueError(f"Search space `{search_space}` not found in the options: {SEARCH_SPACES}")
        self._search_space_type = search_space
        self._seed = seed
        self._group = group
        if shift_mode not in SHIFT_MODES:
            raise ValueError(f"Shift mode `{shift_mode}` not found in the options: {SHIFT_MODES}")
        self._shift_mode = shift_mode

        # return shift/scale vectors
        self._return_shifts = return_shifts
        self._return_scales = return_scales
        # If the number of points is equal to 1, then only shift
        if self.n_peaks == 1:
            only_shift = True
        if only_shift and shift_mode == "index" and not align_by_index:
            align_by_index = True
            LOGGER.warning("Only computing shifts - changed `align_by_index` to `True`.")

        # align signals by index rather than peak value
        self._align_by_index = align_by_index
        # align by index - rather than aligning to arbitrary non-integer values in the xvals, you can instead
        # use index of those values
        if self._align_by_index:
            self.peaks = convert_peak_values_to_index(self.x, self.peaks)
            self.x = np.arange(self.x.shape[0])
            LOGGER.debug(f"Aligning by index - peak positions: {self.peaks}")
        self._only_shift = only_shift

        self._initialize()

    @property
    def method(self) -> str:
        """Interpolation method."""
        return self._method

    @method.setter
    def method(self, value: str) -> None:
        if value not in METHODS:
            raise ValueError(f"Method `{value}` not found in the method options: {METHODS}")
        self._method = value

    @property
    def gaussian_ratio(self) -> float:
        """Size of the window around every peak, as a multiple of the peak width."""
        return self._gaussian_ratio

    @gaussian_ratio.setter
    def gaussian_ratio(self, value: float) -> None:
        if value <= 0:
            raise ValueError("Value of 'ratio' must be above 0!")
        if value <= 1:
            warnings.warn("Value of 'ratio' should be above 1 (MATLAB requires it).", UserWarning, stacklevel=2)
        self._gaussian_ratio = value

    @property
    def gaussian_resolution(self) -> int:
        """Gaussian resolution of every Gaussian pulse (number of points)."""
        return self._gaussian_resolution

    @gaussian_resolution.setter
    def gaussian_resolution(self, value: int) -> None:
        if value <= 0:
            raise ValueError("Value of 'resolution' must be above 0!")
        self._gaussian_resolution = value

    @property
    def gaussian_width(self) -> WidthType:
        """Width of the Gaussian pulses (std dev in x) - scalar, one value per peak or callable."""
        return self._gaussian_width

    @gaussian_width.setter
    def gaussian_width(self, value: WidthType) -> None:
        if not callable(value) and np.ndim(value) == 1 and len(value) != self.n_peaks:
            raise ValueError("Number of widths does not match the number of peaks.")
        self._gaussian_width = value

    @property
    def n_iterations(self) -> int:
        """Total number of iterations - increase to improve accuracy."""
        return self._n_iterations

    @n_iterations.setter
    def n_iterations(self, value: int) -> None:
        if value < 1 or not isinstance(value, int):
            raise ValueError("Value of 'iterations' must be above 0 and be an integer!")
        self._n_iterations = value

    @property
    def grid_steps(self) -> int:
        """Number of steps in each dimension of the search grid."""
        return self._grid_steps

    @grid_steps.setter
    def grid_steps(self, value: int) -> None:
        if value < 1 or not isinstance(value, int):
            raise ValueError("Value of 'grid_steps' must be above 0 and be an integer!")
        self._grid_steps = value

    @property
    def shift_range(self) -> np.ndarray:
        """Minimum and maximum allowed shift."""
        return self._shift_range

    @shift_range.setter
    def shift_range(self, value: tuple[float, float]) -> None:
        if len(value) != 2:
            raise ValueError(
                "Number of 'shift_values' is not correct. Shift range accepts numpy array with two values."
            )
        if np.diff(value) == 0:
            raise ValueError("Values of 'shift_values' must not be the same!")
        if np.diff(value) < 0:
            raise ValueError("Values of 'shift_range' must be increasing, e.g. (-100, 100)!")
        self._shift_range = np.asarray(value)

    @property
    def weights(self) -> np.ndarray:
        """Weight of each peak."""
        return self._weights

    @weights.setter
    def weights(self, value: Iterable[float] | None) -> None:
        if value is None:
            value = np.ones(self.n_peaks)
        if not isinstance(value, Iterable):
            raise ValueError("Weights must be provided as an iterable.")
        if len(value) != self.n_peaks:
            raise ValueError("Number of weights does not match the number of peaks.")
        self._weights = np.asarray(value)

    def _get_widths(self) -> np.ndarray:
        """Return width of every peak."""
        width = self.gaussian_width
        if callable(width):
            widths = np.asarray([width(peak) for peak in self.peaks], dtype=np.float64)
        else:
            widths = np.broadcast_to(np.asarray(width, dtype=np.float64), (self.n_peaks,))
        if np.any(widths <= 0):
            raise ValueError("Value of 'width' must be above 0!")
        if np.any(widths > np.max(np.abs(self.shift_range))):
            warnings.warn(
                "Value of 'width' is larger than the maximum allowed shift (MATLAB does not allow it).",
                UserWarning,
                stacklevel=3,
            )
        return widths

    def _make_search_space(self) -> np.ndarray:
        """Make search space with shape (n_iterations, grid_steps**2, 2) where last axis is (scale, shift)."""
        n_grid = self.grid_steps**2
        if self._search_space_type == "latin":
            rng = np.random.default_rng(self._seed)
            search_space = np.empty((self.n_iterations, n_grid, 2))
            for i in range(self.n_iterations):
                for j in range(2):
                    search_space[i, :, j] = (rng.permutation(n_grid) + rng.random(n_grid)) / n_grid
            return search_space
        grid = np.divide(np.arange(0, self.grid_steps), self.grid_steps - 1)
        mesh_a, mesh_b = np.meshgrid(grid, grid)
        search_space = np.vstack([mesh_a.flatten(order="F"), mesh_b.flatten(order="F")]).T
        return np.ascontiguousarray(np.broadcast_to(search_space, (self.n_iterations, n_grid, 2)))

    def _initialize(self) -> None:
        """Prepare dataset for alignment."""
        gaussian_widths = self._get_widths()

        # set the synthetic target signal
        corr_sig_x = np.zeros((self.gaussian_resolution + 1, self.n_peaks))
        corr_sig_y = np.zeros((self.gaussian_resolution + 1, self.n_peaks))

        gaussian_resolution_range = np.arange(0, self.gaussian_resolution + 1)
        for i in range(self.n_peaks):
            left_l = self.peaks[i] - self.gaussian_ratio * gaussian_widths[i]
            right_l = self.peaks[i] + self.gaussian_ratio * gaussian_widths[i]
            corr_sig_x[:, i] = left_l + (gaussian_resolution_range * (right_l - left_l) / self.gaussian_resolution)
            corr_sig_y[:, i] = self.weights[i] * np.exp(
                -np.square((corr_sig_x[:, i] - self.peaks[i]) / gaussian_widths[i])
            )

        self._corr_sig_l = (self.gaussian_resolution + 1) * self.n_peaks
        self._corr_sig_x = corr_sig_x.flatten("F")
        self._corr_sig_y = corr_sig_y.flatten("F")

        # set reduce_range_factor to take 5 points of the previous ranges or half of
        # the previous range if grid_steps < 10
        self._reduce_range_factor = min(0.5, 5 / self.grid_steps)

        # set scl such that the maximum peak can shift no more than the limits imposed by shift when scaling
        self._scale_range = 1 + self.shift_range / max(self.peaks)

        if self._only_shift:
            self._scale_range = np.array([1, 1])

        # create the search space only once
        self._search_space = self._make_search_space()

        # the numba kernels require strictly increasing `x` and a few points - otherwise we fall back to scipy
        self._x64 = np.ascontiguousarray(self.x, dtype=np.float64)
        self._method_code = _kernels.NATIVE_METHODS.get(self.method, -1)
        self._native = (
            self._method_code >= 0
            and self._x64.shape[0] >= _kernels.MIN_POINTS
            and bool(np.all(np.diff(self._x64) > 0))
        )
        if self._native:
            self._lookup = _kernels.make_lookup(self._x64)

    def _search_args(self) -> tuple:
        """Arguments shared by the numba search kernels (after `y` or `array`)."""
        return (
            self._corr_sig_x,
            self._corr_sig_y,
            self._search_space,
            self.shift_range.astype(np.float64),
            np.asarray(self._scale_range, dtype=np.float64),
            float(self._reduce_range_factor),
        )

    def run(self, n_iterations: int | None = None) -> None:
        """Execute the alignment procedure for each signal in the 2D array and collate the shift/scale vectors."""
        if n_iterations is not None and n_iterations != self.n_iterations:
            self.n_iterations = n_iterations
            self._initialize()
        t_start = time.time()

        # main loop: searches for the optimum values of Scale and Shift factors by search over a multi-resolution
        # grid, getting better at each iteration. Increasing the number of iterations improves the shift and scale
        # parameters
        shifts, scales = self.compute_many(self.array)
        if self._group and self.n_signals > 1:
            peaks = np.asarray(self.peaks, dtype=np.float64)
            self.group_shift = float(np.mean(scales[:, None] * peaks[None, :] + shifts[:, None] - peaks[None, :]))
            shifts = shifts - self.group_shift
        self.shift_opt[:, 0] = shifts
        self.scale_opt[:, 0] = scales
        LOGGER.debug(f"Processed {self.n_signals} signals " + time_loop(t_start, self.n_signals + 1, self.n_signals))
        self._computed = True

    def compute(self, y: np.ndarray) -> tuple[float, float]:
        """Compute correction factors for a single signal.

        This function does not set value in any of the class attributes so can be used in a iterator where values
        are computed lazily.

        Returns
        -------
        shift_opt : float
            optimal shift
        scale_opt : float
            optimal scale
        """
        if self._native:
            return _kernels.compute_one(
                self._method_code,
                self._x64,
                *self._lookup,
                np.ascontiguousarray(y, dtype=np.float64),
                *self._search_args(),
            )
        return self._compute_scipy(y)

    def compute_many(self, array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute correction factors for every signal (row) of a 2D array, in parallel when possible.

        The number of threads can be controlled with the `NUMBA_NUM_THREADS` environment variable.

        Returns
        -------
        shifts : np.ndarray
            optimal shift of each signal
        scales : np.ndarray
            optimal scale of each signal
        """
        array = np.atleast_2d(np.asarray(array))
        if array.shape[0] == 0:
            return np.zeros(0), np.ones(0)
        if self._native:
            return _kernels.compute_many(self._method_code, self._x64, *self._lookup, array, *self._search_args())
        shifts, scales = np.zeros(array.shape[0]), np.ones(array.shape[0])
        for i, y in enumerate(array):
            shifts[i], scales[i] = self._compute_scipy(y)
        return shifts, scales

    def _compute_scipy(self, y: np.ndarray) -> tuple[float, float]:
        """Compute correction factors using scipy interpolators (used for 'quadratic' or unsorted `x`)."""
        step_range = np.array([-0.5, 0.5])
        scale_opt, shift_opt = 1.0, 0.0

        # set to back to the user input arguments (or default)
        _shift = self.shift_range.copy()
        _scale = self._scale_range.copy()

        # generate interpolation function for each signal
        func = generate_function(self.method, self.x, y)

        # iterate to estimate the shift and scale - at each iteration, the grid search is readjusted and the
        # shift/scale values are optimized further
        for n_iter in range(self.n_iterations):
            # scale and shift search space
            scale_grid = _scale[0] + self._search_space[n_iter, :, 0] * np.diff(_scale)
            shift_grid = _shift[0] + self._search_space[n_iter, :, 1] * np.diff(_shift)
            temp = (
                np.reshape(scale_grid, (scale_grid.shape[0], 1)) * np.reshape(self._corr_sig_x, (1, self._corr_sig_l))
                + np.tile(shift_grid, [self._corr_sig_l, 1]).T
            )
            # interpolate at each iteration. Need to remove NaNs which can be introduced by certain (e.g.
            # PCHIP) interpolator
            temp = np.nan_to_num(func(temp.flatten("C")).reshape(temp.shape))

            # determine the best position
            i_max = np.dot(temp, self._corr_sig_y).argmax()

            # save optimum value
            scale_opt = scale_grid[i_max]
            shift_opt = shift_grid[i_max]

            # readjust grid for next iteration
            _scale = scale_opt + step_range * np.diff(_scale) * self._reduce_range_factor
            _shift = shift_opt + step_range * np.diff(_shift) * self._reduce_range_factor
        return shift_opt, scale_opt

    def apply(
        self, return_shifts: bool | None = None, return_scales: bool | None = None
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Align the signals against the computed values.

        Returns
        -------
        array_aligned : np.ndarray
            aligned signals
        shift_values : np.ndarray
            shift of each signal, only returned when `return_shifts` is True
        scale_values : np.ndarray
            scale of each signal, only returned when `return_scales` is True
        """
        if not self._computed:
            warnings.warn("Aligning data without computing optimal alignment parameters", UserWarning, stacklevel=2)
        self._return_shifts = return_shifts if return_shifts is not None else self._return_shifts
        self._return_scales = return_scales if return_scales is not None else self._return_scales

        if self._only_shift and self._shift_mode == "index":
            self.shift()
        else:
            self.align()

        out: list[np.ndarray] = [self.array_aligned]
        if self._return_shifts:
            out.append(self.shift_values)
        if self._return_scales:
            out.append(self.scale_values)
        return out[0] if len(out) == 1 else tuple(out)

    def align(self, shift_opt: np.ndarray | None = None, scale_opt: np.ndarray | None = None) -> None:
        """Realign array based on the optimized shift and scale parameters.

        This method does not return anything, the aligned signals are stored in `array_aligned`. Use `apply` to have
        them returned, optionally with the shift and scale of each signal.

        Parameters
        ----------
        shift_opt: np.ndarray, optional
            vector containing values by which to shift the array
        scale_opt : np.ndarray, optional
            vector containing values by which to rescale the array
        """
        t_start = time.time()
        if shift_opt is None:
            shift_opt = self.shift_opt
        if scale_opt is None:
            scale_opt = self.scale_opt
        shifts = np.asarray(shift_opt, dtype=np.float64).ravel()
        scales = np.asarray(scale_opt, dtype=np.float64).ravel()

        # realign based on provided values
        if self.n_signals and self._native and np.all(scales > 0):
            self.array_aligned[:] = _kernels.realign_many(self._method_code, self._x64, self.array, shifts, scales)
        else:
            for iteration, y in enumerate(self.array):
                # interpolate back to the original domain
                self.array_aligned[iteration] = self._apply(y, shift_opt[iteration], scale_opt[iteration])
        self.shift_values = self.shift_opt
        self.scale_values = self.scale_opt

        LOGGER.debug(f"Re-aligned {self.n_signals} signals " + time_loop(t_start, self.n_signals + 1, self.n_signals))

    def _apply(self, y: np.ndarray, shift_value: float, scale_value: float) -> np.ndarray:
        """Apply alignment correction to array `y`."""
        shift_value = float(np.ravel(shift_value)[0])
        scale_value = float(np.ravel(scale_value)[0])
        if self._native and scale_value > 0:
            return _kernels.realign_one(
                self._method_code, self._x64, np.ascontiguousarray(y, dtype=np.float64), shift_value, scale_value
            )
        func = generate_function(self.method, (self.x - shift_value) / scale_value, y)
        return np.nan_to_num(func(self.x))

    def shift(self, shift_opt: np.ndarray | None = None) -> None:
        """Quickly shift array based on the optimized shift parameters.

        This method does not interpolate but rather moves the data left and right without applying any scaling.

        Parameters
        ----------
        shift_opt: np.ndarray, optional
            vector containing values by which to shift the array
        """
        t_start = time.time()
        if shift_opt is None:
            shift_opt = np.round(self.shift_opt).astype(np.int32)

        # quickly shift based on provided values
        for iteration, y in enumerate(self.array):
            self.array_aligned[iteration] = self._shift(y, shift_opt[iteration])
        self.shift_values = shift_opt
        self.scale_values = np.ones_like(self.scale_opt)

        LOGGER.debug(f"Re-aligned {self.n_signals} signals " + time_loop(t_start, self.n_signals + 1, self.n_signals))

    @staticmethod
    def _shift(y: np.ndarray, shift_value: int | np.ndarray) -> np.ndarray:
        """Apply shift correction to array `y`."""
        return shift(y, -int(np.ravel(shift_value)[0]))
