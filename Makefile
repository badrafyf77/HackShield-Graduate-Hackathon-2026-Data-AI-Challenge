.PHONY: demo test gen freeze-test verify-test fetch-models

demo:
	uv run --locked vericlaim data/synthetic-dataset

test:
	uv run --locked pytest -q

gen:
	uv run --locked python evals/generator/generate.py dev perturb

freeze-test:
	@if [ ! -d evals/splits/test ]; then uv run --locked python evals/generator/generate.py test; fi
	uv run --locked python evals/generator/freeze.py freeze

verify-test:
	uv run --locked python evals/generator/freeze.py verify

fetch-models:
	uv run --locked python scripts/fetch_models.py
