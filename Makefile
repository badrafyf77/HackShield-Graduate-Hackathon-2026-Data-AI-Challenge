.PHONY: demo test gen

demo:
	uv run --locked vericlaim data/synthetic-dataset

test:
	uv run --locked pytest -q

gen:
	uv run --locked python evals/generator/generate.py dev perturb
