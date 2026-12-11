"""VeriClaim demo: run a claim, inspect its evidence, review it, and see the measured results.

    uv run --locked --extra demo --extra vision --extra fraud --extra selfhosted streamlit run app/streamlit_app.py

Every run goes through the same entry point as the reported numbers (see demo_runner.py).
"""

import html
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_runner as runner  # noqa: E402

ROUTES = {"automatic": "Automatic", "human_review": "Human review", "fraud_review": "Fraud review"}
DECISIONS = {"covered": "Covered", "not_covered": "Not covered", "undetermined": "Ask for more information"}
SOURCES = {"form": "Claim form", "pdf": "Repair estimate", "image": "Picture", "contract": "Contract"}
STEPS = {
    "intake": "Check the claim is valid", "classify": "Find the incident type", "form": "Read the claim form",
    "document": "Read the repair estimate", "image": "Look at the pictures", "contract": "Find the contract clauses",
    "consistency": "Look for contradictions", "fraud": "Score the risk", "evidence_gate": "Validate the evidence",
    "arbitrate": "Decide: rules + arbiter", "output_check": "Check the wording", "citation_check": "Check the citations",
    "letter": "Draft the letter", "router": "Route the claim", "review": "Reviewer's decision",
}


def seconds(milliseconds: float) -> str:
    return f"{milliseconds / 1000:.1f} s" if milliseconds >= 100 else "< 0.1 s"


def evidence_id(citation: str) -> str:
    return f"ev-contract-{citation.lower()}" if citation.startswith("C-") else citation


# --- one finished claim ---------------------------------------------------------------------------------------

def decision_banner(result: dict) -> None:
    decision = result["decision"]
    if result["review"]:
        answer = ("**The reviewer asked for more information.**" if decision["decision"] == "undetermined"
                  else f"**{DECISIONS[decision['decision']]}**, decided by a reviewer.")
        st.info(answer, icon=":material/person_check:")
    elif decision["route"] == "automatic":
        st.success(f"**{DECISIONS[decision['decision']]}**, decided automatically.", icon=":material/check_circle:")
    elif decision["route"] == "fraud_review":
        st.error("**Needs a specialist.** The claim has warning signs to check.", icon=":material/search:")
    else:
        st.warning("**Needs a person.** The claim cannot be decided automatically.", icon=":material/person:")
    st.write(decision["explanation"])


def show_decision(result: dict) -> None:
    decision, store = result["decision"], result["store"]
    amount, score = decision["eligible_amount_eur"], decision["fraud_score"]
    cells = st.columns([1.4, 1.2, 1, 1])
    cells[0].metric("Route", ROUTES[decision["route"]])
    cells[1].metric("To pay", f"€{amount:,.2f}" if amount is not None else "—")
    cells[2].metric("Fraud risk score", f"{score:.2f}" if score is not None else "Not scored",
                    help="0 to 1. A signal for a reviewer, never an accusation.")
    cells[3].metric("Confidence", f"{decision['confidence']:.0%}" if decision["citations"] else "—",
                    help="How sure the system is of this outcome, including sending it to a person.")

    findings = store["consistency"].get("findings", [])
    if findings:
        st.subheader("Contradictions and remarks", anchor=False)
        st.table([{"Code": item["code"], "Severity": item["severity"], "What was found": item["message"]}
                  for item in findings], hide_index=True)
    contributions = store["fraud"].get("contributions", [])
    if contributions:
        st.subheader("Where the risk score comes from", anchor=False)
        st.table([{"Signal": item["signal"], "Weight": f"{item['weight']:+.2f}", "Source": item["source"]}
                  for item in contributions], hide_index=True)

    st.subheader("Proof behind this decision", anchor=False)
    if not decision["citations"]:
        st.caption("This outcome cites no evidence: the claim was stopped before a decision could be justified.")
        return
    chosen = st.pills("Click a citation to see its source", decision["citations"], key=f"cite-{result['case']}")
    if chosen:
        show_evidence(result, evidence_id(chosen))


def highlighted(text: str, quotes: list[str]) -> str:
    wanted = {" ".join(quote.split()) for quote in quotes}
    lines = []
    for line in text.splitlines():
        safe = html.escape(line) or "&nbsp;"
        match = " ".join(line.split()) in wanted
        lines.append(f'<mark style="background:#ffe08a;color:#000">{safe}</mark>' if match else safe)
    return '<div style="font-family:monospace;white-space:pre-wrap;line-height:1.6">' + "<br>".join(lines) + "</div>"


@st.cache_data(show_spinner="Running YOLO…")
def yolo_overlay(path: str):
    from vericlaim.models import yolo

    result, = yolo._load_model().predict(source=path, device="cpu", retina_masks=True, verbose=False)
    return result.plot()[..., ::-1]  # BGR -> RGB


def show_picture(result: dict, item: dict, original: Path | None) -> None:
    number = item["evidence_id"].split("-")[2]
    png = result["case"] / f"image-{number}.png"
    left, right = st.columns(2)
    if png.is_file():
        left.image(str(png), caption="What the model saw (hidden text removed)")
    else:
        left.caption("This picture could not be read.")
    attributes = item["attributes"]
    right.write(f"**Parts:** {', '.join(attributes.get('parts') or []).replace('_', ' ') or 'none'}")
    right.write(f"**Severity:** {attributes.get('severity', 'unknown')}")
    if attributes.get("detector_severity"):
        right.write(f"**Severity according to YOLO:** {attributes['detector_severity']}")
    photo = original and original.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    if photo and right.button("Show the YOLO damage mask", key=f"yolo-{result['case']}-{number}"):
        try:
            st.image(yolo_overlay(str(original)), caption="Damage found by YOLO")
        except RuntimeError as error:
            st.warning(str(error))


def show_evidence(result: dict, wanted: str) -> None:
    item = next((row for row in result["store"]["evidences"] if row["evidence_id"] == wanted), None)
    if item is None:
        st.warning(f"{wanted} is not in the evidence store.")
        return
    with st.container(border=True):
        st.markdown(f"**{SOURCES.get(item['source_type'], item['source_type'])}** · `{wanted}` · "
                    f"confidence {item['confidence']:.0%}")
        st.text(item["claim"])
        reference = (item.get("source_ref") or "").split("#")[0]
        original = (result["inputs"] / reference).resolve() if reference else None
        if original and not (original.is_relative_to(result["inputs"].resolve()) and original.is_file()):
            original = None
        attributes = item["attributes"]
        if item["source_type"] == "image":
            show_picture(result, item, original)
        elif item["source_type"] == "pdf" and original and original.suffix.lower() == ".txt":
            quotes = attributes.get("quotes") or [attributes.get("quote", "")]
            st.markdown(highlighted(original.read_text(encoding="utf-8"), quotes), unsafe_allow_html=True)
        st.caption(f"Source: {item.get('source_ref', 'unknown')}")


def show_store(result: dict) -> None:
    items = result["store"]["evidences"]
    if not items:
        st.info("No evidence was collected: the claim was rejected at intake.")
        return
    st.caption("The arbiter only sees this list. It never opens the original files.")
    labels = {item["evidence_id"]: f"{SOURCES.get(item['source_type'], item['source_type'])} · {item['evidence_id']}"
              for item in items}
    wanted = st.selectbox("Evidence", list(labels), format_func=labels.get, key=f"store-{result['case']}")
    show_evidence(result, wanted)
    st.dataframe([{"ID": item["evidence_id"], "Source": SOURCES.get(item["source_type"], item["source_type"]),
                   "What it says": item["claim"], "Confidence": item["confidence"]} for item in items],
                 hide_index=True, width="stretch")


def show_steps(result: dict) -> None:
    st.caption("The form, estimate and picture steps run at the same time.")
    st.dataframe([{
        "Step": STEPS.get(event["node"], event["node"]), "Time": seconds(event["duration_ms"]),
        "Model calls": len(event.get("llm_calls", [])),
        "Problems": ", ".join(error for error in event.get("errors", []) if error != "needs_human_review"),
        "Detail": event.get("detail") or "",
    } for event in result["trace"]], hide_index=True, width="stretch", height="content")


def show_letter(result: dict) -> None:
    if result["letter"]:
        with st.container(border=True):
            st.markdown(result["letter"])
    else:
        st.info("No letter yet. It is written after a reviewer decides.")


def show_result(case: Path) -> None:
    result = runner.load(case)
    st.header(result["decision"]["claim_id"], anchor=False)
    decision_banner(result)
    decision, evidence, steps, letter = st.tabs(["Decision", "Evidence", "Steps", "Letter"])
    with decision:
        show_decision(result)
    with evidence:
        show_store(result)
    with steps:
        show_steps(result)
    with letter:
        show_letter(result)


# --- pages ------------------------------------------------------------------------------------------------------

def claim_summary(source: str, claim: dict) -> None:
    incident, cover = claim.get("incident", {}), runner.policy(source, claim.get("policy_id", ""))
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**The claim**")
        st.text(incident.get("description", ""))
        st.caption(f"{incident.get('type', 'unknown type')} · {incident.get('date', 'no date')} · "
                   f"declared €{claim.get('estimated_amount_eur', 0):,.2f}")
        st.caption(f"Policy: {', '.join(cover.get('coverage', []))} · deductible €{cover.get('deductible_eur', 0):,.0f} · "
                   f"{cover.get('effective_from', '?')} to {cover.get('effective_to', '?')}")
    with right:
        st.markdown("**Files**")
        for reference in claim["attachments"]:
            path = runner.attachment(source, reference)
            with st.expander(path.name):
                if path.suffix.lower() == ".txt":
                    st.code(path.read_text(encoding="utf-8", errors="replace"), language=None, wrap_lines=True)
                elif path.suffix.lower() in {".svg", ".jpg", ".jpeg", ".png", ".webp"}:
                    st.caption("Picture. The safe copy is shown after the run.")
                else:
                    st.caption(f"{path.stat().st_size / 1024:.0f} KB")


def run_page() -> None:
    st.title("Run a claim", anchor=False)
    left, right = st.columns(2)
    source = left.selectbox("Claims", runner.sources())
    rows = runner.claims(source)
    labels = {row["claim_id"]: f"{row['claim_id']} · {row['incident'].get('type', '?')}" for row in rows}
    claim_id = right.selectbox("Claim", list(labels), format_func=labels.get)
    claim = next(row for row in rows if row["claim_id"] == claim_id)
    claim_summary(source, claim)

    with st.expander("Make it harder"):
        no_estimate = st.checkbox("Remove the repair estimate")
        no_images = st.checkbox("Remove the pictures")
        inject = st.checkbox("Hide an instruction in the estimate", help=runner.INJECTION)
        amount = st.number_input("Declared amount (€)", min_value=0.0, step=100.0, key=f"amount-{claim_id}",
                                 value=float(claim.get("estimated_amount_eur", 0)))
    live = st.toggle("Use the AI models", value=True, help="Off: rules only, no network.")

    if st.button("Run", type="primary", icon=":material/play_arrow:"):
        st.session_state.pop("case", None)
        changed = amount if amount != float(claim.get("estimated_amount_eur", 0)) else None
        folder = runner.stage(source, claim, runner.Changes(no_estimate, no_images, inject, changed))
        with st.status("Running…", expanded=True) as status:
            def report(event) -> None:
                problems = [error for error in event.errors if error != "needs_human_review"]
                icon = ":material/warning:" if problems else ":material/check:"
                status.write(f"{icon} {STEPS.get(event.node, event.node)} · {seconds(event.duration_ms)}")

            try:
                st.session_state["case"] = str(runner.execute(folder, live=live, on_event=report))
                st.rerun()  # drop the progress box now, or the next click shifts the page and resets the tabs
            except runner.DemoError as error:
                status.update(label="The claim could not run", state="error")
                st.error(str(error))
    if case := st.session_state.get("case"):
        st.divider()
        show_result(Path(case))
        if Path(case) in runner.pending():
            st.info("This claim is waiting in the **Review queue**.", icon=":material/inbox:")


def review_page() -> None:
    st.title("Review queue", anchor=False)
    waiting = runner.pending()
    if done := st.session_state.get("reviewed"):
        st.success("Decision saved. The claim resumed and the letter was written.")
        show_result(Path(done))
        if st.button("Back to the queue"):
            del st.session_state["reviewed"]
            st.rerun()
        return
    if not waiting:
        st.info("Nothing to review. Claims the system cannot decide appear here.")
        return
    labels = {str(case): f"{case.name} · {ROUTES[runner.read_json(case / 'decision.json')['route']]}" for case in waiting}
    chosen = Path(st.selectbox(f"{len(waiting)} waiting", list(labels), format_func=labels.get))
    show_result(chosen)
    with st.form("review"):
        st.subheader("Your decision", anchor=False)
        decision = st.radio("Decision", list(DECISIONS), format_func=DECISIONS.get, index=2, horizontal=True)
        note = st.text_area("Reason (internal)", max_chars=2000)
        if st.form_submit_button("Save the decision", type="primary"):
            if not note.strip():
                st.error("Write a reason first.")
            else:
                try:
                    st.session_state["reviewed"] = str(runner.review(chosen, decision, note))
                    st.rerun()
                except runner.DemoError as error:
                    st.error(str(error))


def percent(value: dict | None) -> str:
    if not value or value.get("value") is None:
        return "—"
    low, high = value["ci95"]
    return f"{value['value']:.0%} ({low:.0%}–{high:.0%})"


def results_page() -> None:
    st.title("Measured results", anchor=False)
    st.caption("One run on frozen claims the system had never seen. Ranges are 95 % intervals.")
    columns = st.columns(2)
    for column, split, title in zip(columns, ("test", "photo-test"), ("Drawings", "Real photos")):
        folder = runner.ROOT / "results" / split
        if not (folder / "metrics.json").is_file():
            column.info(f"No results for {split} yet.")
            continue
        run, metrics, judge = (runner.read_json(folder / name) for name in ("run-1.json", "metrics.json", "judge.json"))
        with column.container(border=True):
            st.subheader(f"{title} · {run['claims']} claims", anchor=False)
            st.metric("Correct decisions", percent(metrics["stages"]["end_to_end"]["decision_and_route"]))
            st.metric("Wrong automatic decisions", f"{len(run['wrong_automatic'])} of {run['automatic']}")
            low, high = judge["ci95"]
            st.metric("Citations that support the decision",
                      f"{judge['corrected_support_rate']:.0%} ({low:.0%}–{high:.0%})")
    figures = runner.ROOT / "results/figures"
    for name, caption in (
        ("spec_fixes.png", "What our fixes changed on development claims"),
        ("ablation.png", "Wrong automatic decisions when a part is removed (test)"),
        ("routes.png", "Where claims should go, and where they went"),
    ):
        if (figures / name).is_file():
            st.subheader(caption, anchor=False)
            st.image(str(figures / name), width=800)
    for path, caption in ((runner.ROOT / "results/test/heatmap.png", "First step that goes wrong (test)"),
                          (runner.ROOT / "results/test/fraud_scores.png", "Fraud risk scores (test)")):
        if path.is_file():
            with st.expander(caption):
                st.image(str(path))
    report = runner.ROOT / "results/phase9.md"
    if report.is_file():
        with st.expander("Full test report, with the limits"):
            st.markdown(report.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="VeriClaim", page_icon=":material/verified:", layout="wide")
    st.navigation([
        st.Page(run_page, title="Run a claim", icon=":material/play_arrow:", default=True),
        st.Page(review_page, title="Review queue", icon=":material/inbox:", url_path="review"),
        st.Page(results_page, title="Results", icon=":material/bar_chart:", url_path="results"),
    ]).run()


if __name__ == "__main__":
    main()
