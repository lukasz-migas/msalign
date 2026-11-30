# Installation

Install from PyPI using `pip`:

```bash
pip install msalign
```

or using `uv`:

```bash
uv add msalign
```

To upgrade an existing installation:

```bash
pip install -U msalign
```

To install the latest development version:

```bash
pip install git+https://github.com/lukasz-migas/msalign.git
```

## Development

The project uses [uv](https://docs.astral.sh/uv/) to manage the development environment:

```bash
git clone https://github.com/lukasz-migas/msalign.git
cd msalign
uv sync
uv run pytest
```

Build the documentation with:

```bash
uv run zensical serve
```
