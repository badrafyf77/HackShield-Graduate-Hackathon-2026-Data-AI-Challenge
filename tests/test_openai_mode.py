import json
from pathlib import Path

import pytest
from dspy._vendor.lm15.testing import FakeResponse, FakeTransport
from dspy._vendor.lm15.transports import StdlibTransport

from vericlaim import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def api_args(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    for name in ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return [
        str(ROOT / "data/sample-claim"), "--dataset-root", str(ROOT / "data"),
        "--schema", str(ROOT / "contracts/evidence-store.schema.json"),
        "--output", str(tmp_path), "--mode", "api",
    ]


def test_openai_mode_uses_responses_and_the_openai_key(api_args, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("LLM_API_KEY", "test-legacy-key")
    estimate = {"estimate": {
        "amount": {"value": "1850", "quote": "Montant total TTC: 1850 EUR"},
        "estimate_date": {"value": "2026-11-18", "quote": "Date du devis: 2026-11-18"},
        "damaged_parts": [],
    }}
    payload = {
        "id": "resp_test", "model": "gpt-6-luna", "status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": json.dumps(estimate), "annotations": []},
            ]},
        ],
    }
    transport = FakeTransport([FakeResponse(status=200, body=json.dumps(payload).encode())])
    monkeypatch.setattr(StdlibTransport, "stream", lambda _self, request: transport.stream(request))

    assert cli.main(api_args) == 0

    request, = transport.requests
    assert request.url == "https://api.openai.com/v1/responses"
    headers = {name.lower(): value for name, value in request.headers}
    assert headers["authorization"] == "Bearer test-openai-key"
    evidence_file, = tmp_path.glob("run-*/CLM-DEMO-001/evidence-store.json")
    store = json.loads(evidence_file.read_text(encoding="utf-8"))
    amount = next(item for item in store["evidences"] if item["evidence_id"] == "ev-pdf-estimate-amount")
    assert amount["attributes"]["amount_eur"] == 1850


def test_openai_mode_reports_missing_key_before_writing_artifacts(api_args, tmp_path, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(api_args)

    assert result.value.code == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
