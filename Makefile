.PHONY: sync test lint pre docs docs-serve bench dist check-manifest

sync:
	uv sync

test:
	uv run pytest -v --cov=msalign --cov-report=term

lint:
	uv run ruff check --fix src tests benchmarks
	uv run ruff format src tests benchmarks

pre:
	uv run pre-commit run -a

docs:
	uv run zensical build --strict --clean

docs-serve:
	uv run zensical serve

bench:
	uv run python benchmarks/bench_align.py

check-manifest:
	uvx check-manifest

dist: check-manifest
	uv build
