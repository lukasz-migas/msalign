"""Benchmark the numba implementation against the original scipy implementation.

Usage: `uv run python benchmarks/bench_align.py [--quick]`

The scipy path is slow, so it is only timed on the first few spectra and reported per spectrum. The numba path is
timed on all spectra, both single-threaded (`compute` in a loop, as used by imspy-pre) and parallel (`compute_many`).
JIT compilation time (first call, which may be served from the on-disk cache) is reported separately.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings

import numba
import numpy as np

from msalign import Aligner
from msalign.utilities import generate_function

warnings.simplefilter("ignore")


def make_data(n_points: int, n_signals: int, n_peaks: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list]:
    """Make mass-spectrum-like data on a non-uniform m/z axis."""
    rng = np.random.default_rng(seed)
    x = 100 + 1900 * np.linspace(0, 1, n_points) ** 1.5
    peaks = list(np.linspace(300, 1800, n_peaks))
    array = np.empty((n_signals, n_points), dtype=np.float32)
    for i in range(n_signals):
        x_distorted = x * rng.uniform(0.999, 1.001) + rng.uniform(-3, 3)
        y = rng.normal(0, 0.01, n_points)
        for peak in peaks:
            y += np.exp(-(((x_distorted - peak) / 1.5) ** 2))
        array[i] = y
    return x, array, peaks


def timeit(func, *args) -> float:
    """Time a single call."""
    t_start = time.perf_counter()
    func(*args)
    return time.perf_counter() - t_start


def scipy_realign(aligner: Aligner, y: np.ndarray, shift: float, scale: float) -> np.ndarray:
    """Original realignment using scipy."""
    func = generate_function(aligner.method, (aligner.x - shift) / scale, y)
    return np.nan_to_num(func(aligner.x))


def bench(n_points: int, n_signals: int, n_peaks: int, method: str, n_scipy: int) -> dict:
    """Run benchmark for one configuration."""
    x, array, peaks = make_data(n_points, n_signals, n_peaks)
    aligner = Aligner(x, array, peaks, method=method, width=1.5, shift_range=(-10, 10))
    y0 = array[0]

    # JIT / first call
    t_jit = timeit(aligner.compute, y0) + timeit(aligner._apply, y0, 0.0, 1.0)

    # scipy - first `n_scipy` spectra
    t_start = time.perf_counter()
    for y in array[:n_scipy]:
        shift, scale = aligner._compute_scipy(y)
    t_scipy_search = (time.perf_counter() - t_start) / n_scipy
    t_start = time.perf_counter()
    for y in array[:n_scipy]:
        scipy_realign(aligner, y, shift, scale)
    t_scipy_realign = (time.perf_counter() - t_start) / n_scipy

    # numba - serial `compute` loop
    t_start = time.perf_counter()
    for y in array:
        aligner.compute(y)
    t_numba_serial = (time.perf_counter() - t_start) / n_signals

    # numba - parallel
    aligner.compute_many(array[:2])  # compile
    t_numba_parallel = timeit(aligner.compute_many, array) / n_signals
    aligner.run()
    aligner.align()  # compile for this dtype
    t_realign_parallel = timeit(aligner.align) / n_signals

    return {
        "N": n_points,
        "peaks": n_peaks,
        "M": n_signals,
        "jit_s": t_jit,
        "scipy_search_ms": t_scipy_search * 1e3,
        "numba_search_ms": t_numba_serial * 1e3,
        "numba_parallel_ms": t_numba_parallel * 1e3,
        "scipy_realign_ms": t_scipy_realign * 1e3,
        "numba_realign_parallel_ms": t_realign_parallel * 1e3,
    }


def main() -> None:
    """Run benchmarks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a small subset.")
    parser.add_argument("--method", default="cubic")
    args = parser.parse_args()

    if args.quick:
        configs = [(10_000, 100, 5)]
    else:
        # (n_points, n_signals, n_peaks) - fewer signals for 500k points to keep memory reasonable
        configs = [(n, m, p) for n, m in ((10_000, 1000), (100_000, 1000), (500_000, 200)) for p in (5, 20)]

    print(f"method={args.method} threads={numba.get_num_threads()} cpus={os.cpu_count()}")
    header = None
    for n_points, n_signals, n_peaks in configs:
        result = bench(n_points, n_signals, n_peaks, args.method, n_scipy=min(20, n_signals))
        if header is None:
            header = list(result)
            print(" | ".join(f"{h:>12}" for h in header))
        print(" | ".join(f"{v:>12.3f}" if isinstance(v, float) else f"{v:>12}" for v in result.values()))
        speedup = result["scipy_search_ms"] / result["numba_search_ms"]
        speedup_par = result["scipy_search_ms"] / result["numba_parallel_ms"]
        print(f"    search speed-up: serial {speedup:.1f}x, parallel {speedup_par:.1f}x")


if __name__ == "__main__":
    main()
