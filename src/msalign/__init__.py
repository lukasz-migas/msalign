"""Signal calibration and alignment by reference peaks - a Python port of MATLAB's MSALIGN."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"
from .align import Aligner, WidthType

__all__ = ["Aligner", "msalign"]


def msalign(
    x: np.ndarray,
    array: np.ndarray,
    peaks: Sequence[float],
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
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Align signals by reference peaks. See `Aligner` for description of the parameters."""
    aligner = Aligner(
        x,
        array,
        peaks,
        method=method,
        width=width,
        ratio=ratio,
        resolution=resolution,
        iterations=iterations,
        grid_steps=grid_steps,
        shift_range=shift_range,
        weights=weights,
        return_shifts=return_shifts,
        align_by_index=align_by_index,
        only_shift=only_shift,
        search_space=search_space,
        seed=seed,
        group=group,
        return_scales=return_scales,
        shift_mode=shift_mode,
    )
    aligner.run()
    return aligner.apply()


msalign.__doc__ = f"{msalign.__doc__}\n\n{Aligner.__doc__}"
