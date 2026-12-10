import pytest

from test_day_two import _ground, run_claim
from vericlaim.agents.arbiter import BlindArbiter, Judgment
from vericlaim.agents.consistency import audit_consistency, with_finding
from vericlaim.agents.parts import Part, part_from_label
from vericlaim.schemas import ConsistencyAssessment, Evidence, EvidenceStore, Finding


def _evidence(key, **attributes):
    return Evidence(evidence_id=f"ev-{key}", source_type=key.split("-")[0], confidence=1, claim=key,
                    attributes=attributes)


def _image(index=1, confidence=0.9, **overrides):
    image = _evidence(f"image-{index}-damage", **{
        "analysis": "vision", "view": "left", "parts": ["front_left_door"], "damage_present": True,
        "severity": "moderate", **overrides,
    })
    image.confidence = confidence
    return image


def _assessment(*evidences):
    data = {
        item.evidence_id: item for item in [
            _evidence("form-incident-date", incident_date="2026-11-17"),
            _evidence("form-incident-type", incident_type="collision"),
            _evidence("form-policy-period", effective_from="2026-01-01", effective_to="2026-12-31"),
            _evidence("form-declared-amount", amount_eur=1850),
            _evidence("pdf-estimate-amount", amount_eur=1850),
            _evidence("pdf-estimate-date", estimate_date="2026-11-18"),
            _image(), *evidences,
        ]
    }
    assessment = audit_consistency(list(data.values()))
    for finding in assessment.findings:
        assert set(finding.evidence_ids) <= data.keys()
        assert finding.message.endswith(f"({', '.join(finding.evidence_ids)}).")
        assert "fraud" not in finding.message.casefold()
    return assessment


@pytest.mark.parametrize(("estimate", "material"), [("2026-11-16", True), ("2026-11-17", False)])
def test_estimate_date_comparison(estimate, material):
    result = _assessment(_evidence("pdf-estimate-date", estimate_date=estimate))
    assert [(item.code, item.severity) for item in result.findings] == ([("C04-DATE", "material")] if material else [])


@pytest.mark.parametrize(("amount", "material"), [(1943, True), (1942.5, False)])
def test_declared_amount_comparison(amount, material):
    result = _assessment(_evidence("form-declared-amount", amount_eur=amount))
    assert [(item.code, item.severity) for item in result.findings] == ([("C04-AMOUNT", "material")] if material else [])


@pytest.mark.parametrize(("description", "images", "material"), [
    ("Major damage reported.", [_image()], True),
    ("Dégâts sévères.", [_image()], True),
    ("Perte totale.", [_image()], True),
    ("Minor damage reported.", [_image()], False),
    ("No major damage reported.", [_image()], False),
    ("Major damage reported.", [_image(), _image(2, severity="major")], False),
    ("Major damage reported.", [_image(analysis="attachment_only")], False),
])
def test_major_description_compares_all_analysed_images(description, images, material):
    result = _assessment(_evidence("form-incident-description", description=description), *images)
    assert [(item.code, item.severity) for item in result.findings] == ([("C04-SEVERITY", "material")] if material else [])
    assert result.status == ("inconsistent" if material else "consistent")


@pytest.mark.parametrize(("confidence", "kind", "other_damage", "severity"), [
    (0.7, "collision", False, "material"), (0.69, "collision", False, "minor"),
    (0.95, "collision", True, None), (0.95, "mechanical_failure", False, None),
])
def test_no_visible_damage_needs_collision_and_no_damaged_image(confidence, kind, other_damage, severity):
    result = _assessment(
        _evidence("form-incident-type", incident_type=kind),
        _image(damage_present=False, severity="none", parts=[]),
        _image(2, confidence, damage_present=other_damage, severity="minor" if other_damage else "none", parts=[]),
    )
    assert [(item.code, item.severity) for item in result.findings] == ([("NO-VISIBLE-DAMAGE", severity)] if severity else [])
    assert result.status == {None: "consistent", "material": "inconsistent", "minor": "ambiguous"}[severity]


@pytest.mark.parametrize(("parts", "confidence", "second", "severity"), [
    (["rear_bumper"], 0.9, None, "material"),
    (["rear_bumper"], 0.69, None, "minor"),
    (["front_left_door"], 0.9, None, None),
    (["rear_left_door"], 0.9, None, None),
    (["other"], 0.9, None, None),
    (["rear_bumper"], 0.9, _image(2), None),
])
def test_parts_mismatch_requires_disjoint_known_sides(parts, confidence, second, severity):
    images = [_image(confidence=confidence, parts=parts, view="rear", is_photograph=True)]
    if second:
        second.attributes["is_photograph"] = True
        images.append(second)
    result = _assessment(_evidence("pdf-damaged-parts", parts=["aile avant gauche", "portière avant gauche"]), *images)
    assert [(item.code, item.severity) for item in result.findings] == ([("PARTS-MISMATCH", severity)] if severity else [])


@pytest.mark.parametrize(("kind", "parts", "info"), [
    ("mechanical_failure", ["pare-chocs arrière"], True),
    ("mechanical_failure", ["engine", "wheel"], False),
    ("collision", ["portière avant gauche"], False),
])
def test_mechanical_failure_and_body_parts_are_informational(kind, parts, info):
    result = _assessment(
        _evidence("form-incident-type", incident_type=kind), _evidence("pdf-damaged-parts", parts=parts),
        _image(analysis="attachment_only"),
    )
    assert [(item.code, item.severity) for item in result.findings] == ([("TYPE-PARTS", "info")] if info else [])
    assert result.status == "consistent"


@pytest.mark.parametrize(("filed", "info"), [("2026-12-18", True), ("2026-12-17", False)])
def test_declared_late_only_after_thirty_days(filed, info):
    result = _assessment(_evidence("form-declared-at", declared_at=filed))
    assert [(item.code, item.severity) for item in result.findings] == ([("LATE-DECLARATION", "info")] if info else [])
    assert result.status == "consistent"


@pytest.mark.parametrize(("start", "info"), [("2026-11-03", True), ("2026-11-02", False), ("2026-11-18", False)])
def test_new_policy_includes_fourteenth_day_and_excludes_prior_incidents(start, info):
    result = _assessment(_evidence("form-policy-period", effective_from=start, effective_to="2026-12-31"))
    assert [(item.code, item.severity) for item in result.findings] == ([("POLICY-NEW", "info")] if info else [])
    assert result.status == "consistent"


@pytest.mark.parametrize(("label", "part"), [
    ("Pare-chocs avant", Part.FRONT_BUMPER), ("pare-chocs arrière", Part.REAR_BUMPER),
    ("aile avant gauche", Part.FRONT_LEFT_WING), ("portière avant gauche", Part.FRONT_LEFT_DOOR),
    ("capot", Part.HOOD), ("pare-brise", Part.WINDSCREEN),
    ("lunette arrière", Part.REAR_WINDOW), ("vitre latérale", Part.SIDE_WINDOW),
])
def test_french_estimate_part_vocabulary(label, part):
    assert part_from_label(label) == part


def test_exclusion_names_findings_without_scoring_or_routing_on_them():
    state = run_claim(position=3)
    assert (state.decision.decision, state.decision.route) == ("not_covered", "automatic")
    assert state.decision.explanation.endswith("because the claim is excluded: C04-DATE, C04-AMOUNT, TYPE-PARTS.")
    assert state.store.fraud.score == 0
    assert not state.store.fraud.contributions


def test_adding_an_info_finding_preserves_status():
    finding = Finding(code="POLICY-NEW", severity="info", message="Example.", evidence_ids=[])
    assert with_finding(ConsistencyAssessment(status="consistent", issues=[]), finding).status == "consistent"



def test_arbiter_disagreement_does_not_override_rule_based_exclusion():
    def disagree(serialized, _feedback):
        store = EvidenceStore.model_validate_json(serialized)
        return Judgment(decision="undetermined", confidence=0.9, grounds=[_ground(store, "C-04")])

    state = run_claim(position=3, arbitrate_store=BlindArbiter(disagree))
    assert (state.decision.decision, state.decision.route) == ("not_covered", "automatic")
    assert "TYPE-PARTS" in state.decision.explanation
    event = next(event for event in state.trace if event.node == "arbitrate")
    assert event.attempts == 1
    assert "did not confirm the rule-based exclusion" in event.detail


def test_parts_mismatch_on_a_drawing_is_logged_but_does_not_block():
    drawing = _image(confidence=0.96, parts=["trunk"], view="rear", is_photograph=False)
    result = _assessment(_evidence("pdf-damaged-parts", parts=["capot"]), drawing)
    assert [(item.code, item.severity) for item in result.findings] == [("PARTS-MISMATCH", "info")]
    assert result.status == "consistent"
