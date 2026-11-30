"""Regression tests against outputs of the original scipy-based implementation."""

import numpy as np
import pytest
from golden_cases import GOLDEN_PATH, STRIDE, get_cases, get_data

from msalign import Aligner

CASES = get_cases()


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN_PATH) as data:
        return dict(data)


@pytest.mark.parametrize("name", list(CASES))
def test_golden(name, golden):
    case = CASES[name]
    x, array = get_data(case["data"])
    aligner = Aligner(x, array, case["peaks"], return_shifts=True, **case["kwargs"])
    aligner.run()
    aligned, shift_values = aligner.apply()

    # shift/scale are stored as float32 so can only be compared at that precision
    np.testing.assert_allclose(aligner.shift_opt.ravel(), golden[f"{name}/shift_opt"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(aligner.scale_opt.ravel(), golden[f"{name}/scale_opt"], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(shift_values).ravel(), golden[f"{name}/shift_values"], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(aligned[:, :: STRIDE[case["data"]]], golden[f"{name}/aligned"], rtol=1e-10, atol=1e-12)
