# msalign - signal calibration and alignment

[![Tests](https://github.com/lukasz-migas/msalign/actions/workflows/test_and_deploy.yml/badge.svg)](https://github.com/lukasz-migas/msalign/actions/workflows/test_and_deploy.yml)
[![codecov](https://codecov.io/gh/lukasz-migas/msalign/branch/master/graph/badge.svg)](https://codecov.io/gh/lukasz-migas/msalign)

[![Wheel](https://img.shields.io/pypi/wheel/msalign.svg)](https://pypi.org/project/msalign/)
[![PyPI](https://img.shields.io/pypi/v/msalign.svg)](https://pypi.org/project/msalign/)
[![Versions](https://img.shields.io/pypi/pyversions/msalign.svg)](https://pypi.org/project/msalign/)
[![Downloads](https://pepy.tech/badge/msalign)](https://pepy.tech/project/msalign)

This package was inspired by MATLAB's [msalign](https://mathworks.com/help/bioinfo/ref/msalign.html) function which
allows alignment of multiple signals to reference peaks.

## Installation

Install from PyPI

```bash
pip install msalign
```

Install directly from GitHub

```bash
pip install git+https://github.com/lukasz-migas/msalign.git
```

Set up a development environment with [uv](https://docs.astral.sh/uv/)

```bash
uv sync
uv run pytest
```

## Usage

Usage is relatively straightforward. Simply import `msalign` from the package and provide `x`, `array`
and `peaks` values. `msalign` accepts a lot of other parameters that might improve your alignment - simply provide them
as `keyword` parameters.

```python
import numpy as np
from msalign import msalign


filename = r"./example_data/msalign_test_data.csv"
data = np.genfromtxt(filename, delimiter=",")
x = data[1:, 0]
array = data[1:, 1:].T
peaks = [3991.4, 4598, 7964, 9160]

aligned = msalign(x, array, peaks, weights=[60, 100, 60, 100], only_shift=False)
```

For large datasets, use the `Aligner` class directly. `compute_many` computes the correction factors for all signals in
parallel and `compute` can be used to process signals one at a time:

```python
from msalign import Aligner

aligner = Aligner(x, None, peaks, weights=[60, 100, 60, 100], method="pchip")
shifts, scales = aligner.compute_many(array)
```

See [Differences from MATLAB](https://msalign.lukasz-migas.com/main/matlab/) for a comparison with the original
MATLAB function.

![spectrum](https://github.com/lukasz-migas/msalign/blob/master/docs/img/ms-spectrum.png)

Zoom-in on each peak the spectrum was aligned against

![peaks](https://github.com/lukasz-migas/msalign/blob/master/docs/img/ms-peaks.png)

## Reference

Monchamp, P., Andrade-Cetto, L., Zhang, J.Y., and Henson, R. (2007) Signal Processing Methods for Mass
Spectrometry. In Systems Bioinformatics: An Engineering Case-Based Approach, G. Alterovitz and M.F. Ramoni, eds.
Artech House Publishers).

[MATLAB's msalign](https://mathworks.com/help/bioinfo/ref/msalign.html)


## Citing msalign

If you find `msalign` useful in your research and wish to cite it, please use the following BibTex entry:

```
@software{msalign2024,
  author = {Lukasz G. Migas},
  title = {{msalign}: Spectral alignment based on MATLAB's `msalign` function.},
  url = {https://github.com/lukasz-migas/msalign},
  version = {0.2.0},
  year = {2024},
}
```

