"""Generate golden outputs using the ORIGINAL scipy-based implementation.

This was run once against msalign at commit d5b2f1d. Do not re-run it with the new implementation unless a
deliberate change in default behaviour is intended.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from golden_cases import GOLDEN_PATH, STRIDE, get_cases, get_data

from msalign import Aligner


def main() -> None:
    """Generate golden outputs."""
    out = {}
    for name, case in get_cases().items():
        x, array = get_data(case["data"])
        aligner = Aligner(x, array, case["peaks"], return_shifts=True, **case["kwargs"])
        aligner.run()
        aligned, shift_values = aligner.apply()
        aligned = aligned[:, :: STRIDE[case["data"]]]
        out[f"{name}/shift_opt"] = aligner.shift_opt.ravel()
        out[f"{name}/scale_opt"] = aligner.scale_opt.ravel()
        out[f"{name}/shift_values"] = np.asarray(shift_values).ravel()
        out[f"{name}/aligned"] = aligned
        print(name, aligner.shift_opt.ravel()[:3], aligner.scale_opt.ravel()[:3])
    np.savez_compressed(GOLDEN_PATH, **out)


if __name__ == "__main__":
    main()
