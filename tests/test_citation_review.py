import json
from collections import Counter
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from app.review import make_handler
from evals.judges.prepare import prepare


def make_record(index, decision, citations):
    return {
        "run": "run-dev-fixture", "claim_id": f"CLM-{index:02}",
        "decision_json": {"decision": decision, "route": "automatic", "explanation": f"Conclusion for claim {index}.",
                          "eligible_amount_eur": 100 if decision == "covered" else None, "citations": citations},
        "evidence_store": {"evidences": [
            {"evidence_id": f"ev-contract-{number}", "source_type": "contract",
             "claim": f"Clause wording {number}.", "attributes": {"clause_id": f"C-{number:02}"}}
            for number in range(1, 6)
        ] + [{"evidence_id": "ev-pdf-estimate-amount", "source_type": "pdf",
              "claim": f"Estimate for claim {index}."}]},
    }


def test_citation_pairs_keep_source_evidence_and_group_variants_by_claim():
    records = [
        make_record(i, "covered", ["C-01", "C-05", "ev-pdf-estimate-amount"]) if i < 15
        else make_record(i, "not_covered", ["C-02"]) if i < 30
        else make_record(i, "undetermined", ["C-03"])
        for i in range(55)
    ] + [make_record(55, "undetermined", [])]
    pairs, manifest = prepare(records)
    assert (pairs, manifest) == prepare(list(reversed(records)))
    assert len({item["pair_id"] for item in pairs}) == 120
    assert manifest["excluded_no_citations"] == 1
    assert Counter(pair["variant"] for pair in pairs) == {
        "original": 55, "unrelated_clause": 55, "missing_decisive_item": 10,
    }
    assert {name: len(ids) for name, ids in manifest["splits"].items()} == {"train": 18, "dev": 48, "test": 54}
    assert [item["pair_id"] for item in pairs[:12]] == manifest["pilot_pair_ids"]
    assert set(manifest["pilot_pair_ids"]) <= set(manifest["splits"]["train"])
    by_id = {item["pair_id"]: item for item in pairs}
    claims_by_split = [
        {by_id[key]["claim_id"] for key in manifest["splits"][name]}
        for name in ("train", "dev", "test")
    ]
    assert sum(map(len, claims_by_split)) == len(set.union(*claims_by_split)) == 55
    originals = {pair["claim_id"]: pair for pair in pairs if pair["variant"] == "original"}
    for pair in pairs:
        assert "answer" not in pair and "verdict" not in pair
        if pair["variant"] == "missing_decisive_item":
            original = originals[pair["claim_id"]]
            assert len(original["evidence"]) == len(pair["evidence"]) + 1
            assert all(item in original["evidence"] for item in pair["evidence"])


def test_citation_review_hides_provenance_and_saves_editable_verdicts(tmp_path):
    records = [{
        "pair_id": "P-example", "claim_id": "CLM-private", "variant": "unrelated_clause",
        "conclusion": {"decision": "covered"}, "evidence": [{"citation_id": "C-01", "text": "Coverage conditions."}],
    }]
    annotations = tmp_path / "labels.jsonl"
    handler = make_handler(records, citation_mode=True, annotations=annotations)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def post(verdict, note="", pair_id="P-example"):
            request = Request(base + "/api/label", data=json.dumps({
                "pair_id": pair_id, "verdict": verdict, "note": note,
            }).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=5) as response:
                return json.load(response)

        try:
            with urlopen(base + "/api/claims", timeout=5) as response:
                assert set(json.load(response)[0]) == {"pair_id", "conclusion", "evidence"}
            with pytest.raises(HTTPError) as error:
                post("defer")
            assert error.value.code == 400
            assert not annotations.exists()
            with pytest.raises(HTTPError):
                post("pass", pair_id="P-other")
            assert post("defer", "Which date governs?")["verdict"] == "defer"
            assert post("fail")["verdict"] == "fail"
            with urlopen(base + "/api/labels", timeout=5) as response:
                loaded = json.load(response)
                assert loaded["P-example"]["verdict"] == "fail"
                assert "claim_id" not in loaded["P-example"]
            assert len(annotations.read_text().splitlines()) == 2
        finally:
            server.shutdown()
            thread.join(timeout=5)
