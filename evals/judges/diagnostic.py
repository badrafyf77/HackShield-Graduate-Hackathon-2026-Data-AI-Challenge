"""Run a same-family DeepSeek diagnostic on judge-dev only."""

import argparse
import json
from pathlib import Path

from evals.context_swap import MODEL_ID, modal_lm
from evals.judges.calibration import build_judge, calibrate, reviewed_cases, training_examples

DATA = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = [json.loads(line) for line in (DATA / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    labels = [json.loads(line) for line in (DATA / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    train, dev = reviewed_cases(pairs, manifest, labels)
    examples = training_examples(train)
    rubric = (DATA / "citation_support.md").read_text(encoding="utf-8")
    judge, version = build_judge(modal_lm(), rubric, examples)
    report = calibrate(judge, dev, version=version, model=MODEL_ID)
    report.update(kind="same_family_diagnostic", independent=False,
                  training_example_ids=[pair["pair_id"] for pair in examples])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Judge-dev diagnostic: TPR {report['tpr']['value']:.1%}, TNR {report['tnr']['value']:.1%}.")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
