import dspy

from evals import gepa_followup
from evals.gepa_followup import choose_photos, row_fingerprint, scored, unique_rows
from vericlaim.agents.arbiter import Ground, Judgment
from vericlaim.agents.vision import DamageDescription
from vericlaim.schemas import ConsistencyAssessment, Evidence, EvidenceStore, FraudAssessment


def test_followup_reserves_unique_visual_inputs_and_varied_damage_zones():
    photos = [{"source_id": index, "zone": zone} for index, zone in enumerate(
        ["hood", "door", "hood", "front_bumper", "door"]
    )]
    selected = choose_photos(photos, 3)
    assert len({photo["zone"] for photo in selected}) == 3

    def row(case, image):
        return dspy.Example(case_id=case, image=dspy.Image(url=f"https://example.invalid/{image}")).with_inputs("image")

    training = row("training", "same.jpg")
    unseen = row("new", "unseen.jpg")
    assert unique_rows([row("other-claim", "same.jpg"), unseen, row("repeat", "unseen.jpg")],
                       {row_fingerprint(training)}) == [unseen]


def test_followup_uses_one_canonical_copy_per_photo_and_reserves_unseen_sources(monkeypatch):
    photos = [{"source_id": f"photo-{i}", "zone": f"zone-{i % 6}", "partition": "dev", "redacted": True}
              for i in range(17)]
    labels = {"old-claim": {"image_observations": [
        {"source": "vehide_test_photo", "source_id": photo["source_id"]} for photo in photos[:7]
    ]}}
    encoded = []

    def bank_example(photo):
        source = photo["source_id"]
        encoded.append(source)
        return dspy.Example(case_id=source, image=dspy.Image(url=f"https://example.invalid/{source}"),
                            truth={"source": "vehide_test_photo"}).with_inputs("image")

    monkeypatch.setattr(gepa_followup, "read_json", lambda _: photos)
    monkeypatch.setattr(gepa_followup, "bank_example", bank_example)
    monkeypatch.setattr(gepa_followup, "generated_vision", lambda *_: None)
    monkeypatch.setattr(gepa_followup, "prepare", lambda _: None)
    monkeypatch.setattr(gepa_followup, "members", lambda _: ([], [], []))

    data = gepa_followup.new_vision_data(None, {"old-claim": {}}, labels)
    assert sorted(encoded) == sorted(photo["source_id"] for photo in photos)
    assert len(data["validation"]) == 6
    assert {row.case_id for row in data["validation"]}.isdisjoint(photo["source_id"] for photo in photos[:7])


def test_followup_vision_requires_source_flag_and_scores_partial_damage():
    gold = dspy.Example(case_id="photo", truth={"source": "vehide_test_photo", "part": "hood", "severity": "moderate"})
    damage = DamageDescription(view="front", damage_present=True, parts=["hood"], severity="major",
                               is_photograph=True, confidence=0.95)
    result = scored("vision", gold, dspy.Prediction(damage=damage))
    assert result["score"] == 0.5 and not result["exact"]
    damage.is_photograph = False
    assert scored("vision", gold, dspy.Prediction(damage=damage))["score"] == 0


def test_followup_arbiter_scores_the_labelled_clause_and_verbatim_grounding():
    store = EvidenceStore(claim_id="claim", domain="auto",
                          evidences=[Evidence(evidence_id=f"ev-clause-{i}", source_type="contract",
                                              claim=quote, confidence=1, attributes={"clause_id": f"C-0{i}"})
                                     for i, quote in enumerate(("Collision coverage", "Mechanical failure exclusion"), 1)],
                          fraud=FraudAssessment(score=0, risk_level="unknown", signals=[]),
                          consistency=ConsistencyAssessment(status="ambiguous", issues=[]))
    gold = dspy.Example(case_id="claim", evidence_store=store.model_dump_json(), truth="not_covered",
                        required_citations=["C-02"])

    def answer(citation, quote):
        judgment = Judgment(decision="not_covered", confidence=0.9,
                            grounds=[Ground(citation=citation, quote=quote, assertion=quote)])
        return dspy.Prediction(judgment=judgment)

    partial = scored("arbiter", gold, answer("C-01", "Collision coverage"))
    assert partial["score"] == 0.5 and partial["checks"]["grounding"]
    assert "C-02" in partial["feedback"]
    full = scored("arbiter", gold, answer("ev-clause-2", "Mechanical failure exclusion"))
    assert full["score"] == 1 and full["exact"]
    assert scored("arbiter", gold, answer("C-02", "Invented wording"))["score"] == 0
