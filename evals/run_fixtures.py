"""Run the perturbation claims that need a fake backend (labels with `evaluation_fixture`), every other model real.

    python evals/run_fixtures.py evals/splits/perturb [--output results/traces/perturb-fixtures] [-- extra vericlaim args]

The fake replaces only the estimate reader (`DSPyEstimateExtractor`):
    estimate_timeout    raises DSPy's LMTimeoutError, as a model that never answers
    estimate_malformed  raises DSPy's AdapterParseError on a garbage answer, as DSPy does when the model's reply
                        cannot be parsed into the estimate fields
Each fixture runs as its own batch in one run folder; export it with evals/traces.py as usual.
"""

import argparse
import json
import sys
from pathlib import Path

from dspy.utils.exceptions import AdapterParseError, LMTimeoutError

from vericlaim import cli
from vericlaim.agents.document import DSPyEstimateExtractor, ExtractRepairEstimate

FAKES = {
    "estimate_timeout": lambda: LMTimeoutError("evaluation fixture: the estimate model timed out"),
    "estimate_malformed": lambda: AdapterParseError("JSONAdapter", ExtractRepairEstimate,
                                                    "{\"estimate\": \"<<garbage>>\"", "evaluation fixture: malformed output"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/traces/perturb-fixtures"))
    parser.add_argument("--contract", type=Path, default=Path("data/synthetic-dataset/contracts/auto-policy-synthetic.md"))
    args, extra = parser.parse_known_args()
    claims = {c["claim_id"]: c for c in json.loads((args.split / "claims.json").read_text(encoding="utf-8"))}
    groups: dict[str, list[dict]] = {}
    for label in json.loads((args.split / "labels.json").read_text(encoding="utf-8")):
        if label.get("evaluation_fixture") in FAKES:
            groups.setdefault(label["evaluation_fixture"], []).append(claims[label["claim_id"]])
    if not groups:
        sys.exit("no claim in this split names an evaluation_fixture")

    original = DSPyEstimateExtractor.__call__
    try:
        for fixture, batch in sorted(groups.items()):
            def fake(self, text, _make=FAKES[fixture]):
                raise _make()

            DSPyEstimateExtractor.__call__ = fake
            # The batch file sits in the split folder so attachment paths resolve exactly as in the real split.
            batch_file = args.split / f"_fixture-{fixture}.json"
            batch_file.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
            try:
                print(f"== {fixture}: {len(batch)} claims")
                code = cli.main([str(batch_file), "--dataset-root", str(args.split), "--contract", str(args.contract),
                                 "--output", str(args.output / fixture), "--mode", "api", "--llm-agents", *extra])
                if code:
                    return code
            finally:
                batch_file.unlink(missing_ok=True)
    finally:
        DSPyEstimateExtractor.__call__ = original
    return 0


if __name__ == "__main__":
    sys.exit(main())
