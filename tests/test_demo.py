import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import demo_runner as runner  # noqa: E402

OFFICIAL = "Official cases"


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "WORK", tmp_path)
    return tmp_path


def run(work, index, changes=runner.Changes()):
    claim = runner.claims(OFFICIAL)[index]
    events = []
    folder = runner.stage(OFFICIAL, claim, changes, work=work)
    case = runner.execute(folder, live=False, on_event=events.append, work=work)
    return runner.load(case), events


def test_app_run_reports_every_node(work):
    result, events = run(work, 0)
    assert result["decision"]["decision"] == "covered" and result["decision"]["eligible_amount_eur"] == 1550
    assert [event.node for event in events][0] == "intake" and len(events) == 14
    assert result["letter"]


def test_paused_claim_resumes_after_review(work):
    result, _ = run(work, 2)
    assert runner.pending(work) == [result["case"]] and result["letter"] is None
    done = runner.load(runner.review(result["case"], "undetermined", "Dates do not match.", work=work))
    assert done["letter"] and done["review"] and runner.pending(work) == []


def test_changes_touch_only_the_copy(work):
    original = runner.attachment(OFFICIAL, next(a for a in runner.claims(OFFICIAL)[0]["attachments"]
                                                if a.endswith(".txt")))
    before = original.read_bytes()
    result, _ = run(work, 0, runner.Changes(inject=True))
    assert result["decision"]["eligible_amount_eur"] == 1550 and original.read_bytes() == before
    result, _ = run(work, 0, runner.Changes(remove_estimate=True))
    assert result["decision"]["route"] == "human_review"


def test_attachment_outside_the_dataset_is_refused():
    with pytest.raises(runner.DemoError):
        runner.attachment(OFFICIAL, "../../pyproject.toml")


def test_test_splits_are_not_offered():
    assert not any("test" in str(folder) for folder, _ in runner.SOURCES.values())


@pytest.mark.parametrize("index", [0, 2])
def test_screens_render(work, index):
    app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    app.selectbox[1].set_value(runner.claims(OFFICIAL)[index]["claim_id"]).run()
    app.toggle[0].set_value(False)
    app.button[0].click().run()
    assert not app.exception
    assert app.header[0].value == runner.claims(OFFICIAL)[index]["claim_id"]


@pytest.mark.parametrize("page", ["review_page", "results_page"])
def test_other_pages_render(work, page):
    run(work, 2)
    app = AppTest.from_string(f"""
import sys
sys.path.insert(0, {str(APP)!r})
import streamlit_app
streamlit_app.{page}()
""", default_timeout=60).run()
    assert not app.exception
