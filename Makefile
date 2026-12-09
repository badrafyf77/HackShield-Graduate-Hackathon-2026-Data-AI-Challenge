.PHONY: demo test

demo:
	uv run --locked vericlaim data/synthetic-dataset

test:
	uv run --locked pytest -q
