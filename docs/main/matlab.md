# Differences from MATLAB

`msalign` is a port of the [MSALIGN](https://www.mathworks.com/help/bioinfo/ref/msalign.html) function from MATLAB's
Bioinformatics Toolbox. The core algorithm is identical:

- a synthetic target signal is built from Gaussian pulses centred at the reference peaks
  (`width` = `WidthOfPulses`, `ratio` = `WindowSizeRatio`, `resolution` points per pulse)
- the optimal scale and shift of the x-axis is found by an exhaustive search over a `grid_steps` x `grid_steps` grid
  (`GridSteps`) which is refined over `iterations` iterations (`Iterations`)
- the range of the grid is reduced by `min(0.5, 5 / grid_steps)` at every iteration
- the scale range is set so that the largest peak can not move by more than the allowed shift
  (`1 + shift_range / max(peaks)`)
- signals are interpolated back onto the original x-axis

All default values match MATLAB (`width=10`, `ratio=2.5`, `resolution=100`, `iterations=5`, `grid_steps=20`,
`shift_range=(-100, 100)`).

## Parameter names

| MATLAB             | Python                                     |
|--------------------|--------------------------------------------|
| `Weights`          | `weights`                                  |
| `MaxShift`         | `shift_range`                              |
| `WidthOfPulses`    | `width`                                    |
| `WindowSizeRatio`  | `ratio`                                    |
| `Iterations`       | `iterations`                               |
| `GridSteps`        | `grid_steps`                               |
| `SearchSpace`      | `search_space` (`"regular"` or `"latin"`)  |
| `Rescaling`        | `only_shift` (inverted)                    |
| `Group`            | `group`                                    |
| `ShowPlot`         | not supported                              |
| -                  | `resolution` (fixed to 100 in MATLAB)      |

## Behavioural differences

### Interpolation method

MATLAB uses `pchip` interpolation, both for the search and the final re-alignment. `msalign` defaults to `cubic`
(a not-a-knot cubic spline) for historic reasons - scipy's PCHIP used to be very slow. Pass `method="pchip"` to match
MATLAB. The default may change to `pchip` in version 1.0.

### Shift-only alignment

In MATLAB, `Rescaling=false` (or a single reference peak) still applies a fractional shift in x units using
interpolation.

In `msalign`, `only_shift=True` (or a single reference peak) by default switches to `align_by_index=True`: peaks are
converted to the nearest index, `shift_range` and `width` are interpreted in index units, and the signals are shifted
by a whole number of points without interpolation. Pass `shift_mode="interpolate"` to get the MATLAB behaviour.

### Values outside of the x-axis range

MATLAB fills values that fall outside of the x-axis range after re-alignment with `NaN`, `msalign` fills them with
`0`.

### Latin hypercube search space

MATLAB uses `lhsdesign`, which by default picks the best of 5 latin hypercube samples using the maximin criterion.
`msalign` uses a single plain latin hypercube sample. Pass `seed` for reproducible results.

### Validation

MATLAB raises an error when `ratio <= 1` or when the pulse width is larger than the maximum allowed shift. `msalign`
only issues a warning in these cases to remain backwards compatible.

### Returned values

MATLAB returns the aligned signals and the (possibly group-adjusted) reference peaks. `msalign` returns the aligned
signals and, optionally, the shift (`return_shifts=True`) and scale (`return_scales=True`) of each signal. With
`group=True`, the average correction is stored in `Aligner.group_shift`, i.e. the adjusted peaks are
`peaks + aligner.group_shift`.

## Extra features

- `align_by_index` - align by index rather than x values
- additional interpolation methods - `zero`, `slinear`, `quadratic`, `cubic` and `linear`
- `Aligner.compute` and `Aligner.compute_many` - compute correction factors without storing the signals, which is
  useful when processing large datasets in chunks
- the search and re-alignment run in parallel across signals using numba
