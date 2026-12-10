.PHONY: setup fetch-models demo demo-offline test gen freeze-test verify-test traces eval review

# Every model on: vision LLM + YOLO (vision extra), LightGBM prior (fraud extra), LLM extraction and arbiter.
EXTRAS = --extra vision --extra fraud
CONTRACT = data/synthetic-dataset/contracts/auto-policy-synthetic.md
SPLIT ?= dev
TRACES = results/traces/$(SPLIT)

setup:
	uv sync --locked $(EXTRAS)
	uv run --locked python scripts/fetch_models.py

fetch-models:
	uv run --locked python scripts/fetch_models.py

demo:
	uv run --locked $(EXTRAS) vericlaim data/synthetic-dataset --mode api --llm-agents

demo-offline:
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

# Runs the full pipeline (API, every model on) on a split and exports traces.csv + traces.jsonl.
# SPLIT=dev | perturb | photo/dev. The frozen test split is refused until Phase 9.
traces:
	@case "$(SPLIT)" in test|test/*|photo-test*) echo "The test split is frozen until Phase 9." >&2; exit 1;; esac
	@test -f evals/splits/$(SPLIT)/claims.json || { echo "No split at evals/splits/$(SPLIT). Run make gen." >&2; exit 1; }
	mkdir -p $(TRACES)
	uv run --locked $(EXTRAS) vericlaim evals/splits/$(SPLIT) --dataset-root evals/splits/$(SPLIT) \
		--contract $(CONTRACT) --output $(TRACES) --mode api --llm-agents
	uv run --locked python evals/traces.py $$(ls -td $(TRACES)/run-* | head -1) evals/splits/$(SPLIT)

# Re-scores the newest traces run of SPLIT against its labels (no model calls).
eval:
	@test -d $(TRACES) || { echo "No traces for $(SPLIT). Run make traces SPLIT=$(SPLIT)." >&2; exit 1; }
	uv run --locked python evals/traces.py $$(ls -td $(TRACES)/run-* | head -1) evals/splits/$(SPLIT)
	@case "$(SPLIT)" in photo*) uv run --locked python evals/vision_metrics.py $$(ls -td $(TRACES)/run-* | head -1) evals/splits/$(SPLIT);; esac

# Opens the newest export (or EXPORT=path/to/traces.jsonl) at http://127.0.0.1:8501.
review:
	uv run --locked python app/review.py $(EXPORT)
