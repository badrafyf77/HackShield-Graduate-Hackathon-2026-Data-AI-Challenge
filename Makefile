.PHONY: app portal figures setup fetch-models demo demo-offline test gen freeze-test verify-test traces eval review judge golden perturb injection guardrail-fpr ablate optimize

# Every model on: vision LLM + YOLO (vision extra), LightGBM prior (fraud extra), LLM extraction and arbiter.
EXTRAS = --extra vision --extra fraud --extra selfhosted --extra demo
CONTRACT = data/synthetic-dataset/contracts/auto-policy-synthetic.md
SPLIT ?= dev
TRACES = results/traces/$(SPLIT)
JUDGE_VALIDATION ?= results/dev/judge-kimi-holdout.json
JUDGE_PREDICTIONS ?= results/$(SPLIT)/judge-kimi-predictions.json
JUDGE_OUT ?= results/$(SPLIT)/judge.json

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

# Deterministic API regression suite. Set GOLDEN_LIVE=1 to use the configured models.
golden:
	uv run --locked $(if $(filter 1,$(GOLDEN_LIVE)),$(EXTRAS)) python -m evals.golden.run \
		$(if $(filter 1,$(GOLDEN_LIVE)),--live --retries 3) $(GOLDEN_ARGS)

perturb:
	uv run --locked $(if $(filter 1,$(PERTURB_LIVE)),$(EXTRAS)) python -m evals.perturb \
		$(if $(filter 1,$(PERTURB_LIVE)),--live --jobs 4) $(PERTURB_ARGS)

injection:
	uv run --locked $(if $(filter 1,$(INJECTION_LIVE)),$(EXTRAS)) python -m evals.injection_regressions \
		$(if $(filter 1,$(INJECTION_LIVE)),--live) $(INJECTION_ARGS)

guardrail-fpr:
	uv run --locked python -m evals.guardrail_report $(GUARDRAIL_ARGS)

ablate:
	uv run --locked $(if $(filter 1,$(ABLATION_LIVE)),$(EXTRAS)) python -m evals.ablation run \
		$(if $(filter 1,$(ABLATION_LIVE)),--live) $(ABLATION_ARGS)

optimize:
	uv run --locked --extra selfhosted python -m evals.gepa_experiment $(GEPA_ARGS)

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

# Re-scores a completed run without model calls. RUN can pin the input run directory.
eval:
	uv run --locked python -m evals.report "$(SPLIT)" $(if $(RUN),--run "$(RUN)")

# Report citation prevalence from saved outputs of an independently validated judge.
judge:
	uv run --locked python -m evals.judges.measurement "$(SPLIT)" --validation "$(JUDGE_VALIDATION)" \
		--predictions "$(JUDGE_PREDICTIONS)" --out "$(JUDGE_OUT)"

# Opens the newest export (or EXPORT=path/to/traces.jsonl) at http://127.0.0.1:8501.
review:
	uv run --locked python app/review.py $(EXPORT)

# The demo app, at http://localhost:8501.
app:
	uv run --locked $(EXTRAS) streamlit run app/streamlit_app.py

# The local React claim submission portal, at http://127.0.0.1:8080.
portal:
	npm --prefix frontend ci
	npm --prefix frontend run build
	uv run --locked $(EXTRAS) python scripts/fetch_models.py
	uv run --locked $(EXTRAS) python -m app.customer_portal

# Report figures and tables, from the saved results.
figures:
	uv run --locked $(EXTRAS) python -m evals.figures
