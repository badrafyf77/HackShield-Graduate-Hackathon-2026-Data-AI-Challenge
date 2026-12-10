import pytest
from dspy.utils import DummyLM
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from vericlaim.agents.document import DSPyEstimateExtractor, analyze_documents, extract_demo_estimate
from vericlaim.intake import Attachment
from vericlaim.schemas import ErrorState


@pytest.mark.parametrize(
    ("value", "quote"),
    [
        ("9999", "Total amount: 9999 EUR"),
        ("9999", "Total amount: 1850 EUR"),
        ("850", "Total amount: 1850 EUR"),
        ("850", "850"),
    ],
)
def test_document_rejects_unsupported_model_amounts(tmp_path, value, quote):
    path = tmp_path / "estimate.txt"
    path.write_text("Total amount: 1850 EUR\nEstimate date: 2026-11-18\n", encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)
    fake_lm = DummyLM([{"estimate": {
        "amount": {"value": value, "quote": quote},
        "estimate_date": {"value": "2026-11-18", "quote": "Estimate date: 2026-11-18"},
    }}])

    output = analyze_documents([attachment], DSPyEstimateExtractor(fake_lm))

    assert output.errors == [ErrorState.EXTRACTION_FAILED]
    assert [item.evidence_id for item in output.evidences] == ["ev-pdf-estimate-date"]


def test_extracts_estimate_from_text_pdf(tmp_path):
    path = tmp_path / "estimate.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(300, 300)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })}),
    })
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 20 250 Td (Total amount: 1,850.50 EUR) Tj "
        b"0 -15 Td (Estimate date: 2026-11-18) Tj ET"
    )
    page.replace_contents(stream)
    writer.write(path)
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)

    output = analyze_documents([attachment], extract_demo_estimate)

    assert output.errors == []
    amount, estimate_date = output.evidences
    assert amount.attributes["amount_eur"] == 1850.5
    assert estimate_date.attributes["estimate_date"] == "2026-11-18"


def test_unreadable_pdf_is_low_quality(tmp_path):
    path = tmp_path / "estimate.pdf"
    path.write_bytes(b"corrupt synthetic PDF")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)

    output = analyze_documents([attachment], extract_demo_estimate)

    assert output.errors == [ErrorState.LOW_QUALITY]
    assert output.evidences == []


def test_subtotal_quote_cannot_support_a_final_repair_total(tmp_path):
    path = tmp_path / "estimate.txt"
    path.write_text("Subtotal: 1500 EUR\nTotal amount: 1850 EUR\nEstimate date: 2026-11-18\n", encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)
    fake_lm = DummyLM([{"estimate": {
        "amount": {"value": "1500", "quote": "Subtotal: 1500 EUR"},
        "estimate_date": {"value": "2026-11-18", "quote": "Estimate date: 2026-11-18"},
    }}])

    output = analyze_documents([attachment], DSPyEstimateExtractor(fake_lm))

    assert output.errors == [ErrorState.EXTRACTION_FAILED]
    assert [evidence.evidence_id for evidence in output.evidences] == ["ev-pdf-estimate-date"]


def test_conflicting_labeled_totals_withhold_amount(tmp_path):
    path = tmp_path / "estimate.txt"
    path.write_text("Total amount: 1850 EUR\nGrand total: 1500 EUR\nEstimate date: 2026-11-18\n", encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)

    output = analyze_documents([attachment], extract_demo_estimate)

    assert output.errors == [ErrorState.EXTRACTION_FAILED]
    assert [evidence.evidence_id for evidence in output.evidences] == ["ev-pdf-estimate-date"]


@pytest.mark.parametrize("use_model", [False, True], ids=["offline", "dspy"])
@pytest.mark.parametrize(("total", "date_line", "parts"), [
    ("Montant total TTC: 1850 EUR", "Date du devis: 2026-11-18", "Zone: capot"),
    ("Total TTC: 1 850,00 €", "Date: 18/11/2026", "Pieces: capot"),
    ("Total: 1\u00a0850,00 €", "Date: 18 novembre 2026", "Pièces: capot"),
    ("Amount due: 1\u202f850,00 €", "Estimate date: November 18, 2026", "Parts: capot"),
    ("Total incl. VAT: 1,850.00 EUR", "Estimate date: 2026-11-18", "Damaged parts: capot"),
    ("Total incl. VAT: EUR 1850", "Quote date: 18/11/2026", "Damage location: capot"),
])
def test_estimate_formats_preserve_verbatim_quotes(tmp_path, total, date_line, parts, use_model):
    path = tmp_path / "estimate.txt"
    path.write_text("\n".join(["Total HT: 1500 EUR", "Subtotal: 1500 EUR", total, date_line, parts]), encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)
    extract = extract_demo_estimate
    if use_model:
        extract = DSPyEstimateExtractor(DummyLM([{"estimate": {
            "amount": {"value": total.split(": ", 1)[1], "quote": total},
            "estimate_date": {"value": date_line.split(": ", 1)[1], "quote": date_line},
            "damaged_parts": [{"value": "capot", "quote": parts}],
        }}]))

    output = analyze_documents([attachment], extract)

    assert output.errors == []
    amount, issue_date, damaged = output.evidences
    assert amount.attributes == {"amount_eur": 1850, "quote": total}
    assert issue_date.attributes == {"estimate_date": "2026-11-18", "quote": date_line}
    assert damaged.attributes == {"parts": ["capot"], "quotes": [parts]}


@pytest.mark.parametrize(("month", "number"), [
    ("janvier", 1), ("février", 2), ("mars", 3), ("avril", 4), ("mai", 5), ("juin", 6),
    ("juillet", 7), ("août", 8), ("septembre", 9), ("octobre", 10), ("novembre", 11), ("décembre", 12),
])
def test_estimate_accepts_all_french_months(tmp_path, month, number):
    path = tmp_path / "estimate.txt"
    path.write_text(f"Total TTC: 1850 EUR\nDate du devis: 18 {month} 2026\n", encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)

    output = analyze_documents([attachment], extract_demo_estimate)

    assert output.errors == []
    assert output.evidences[1].attributes["estimate_date"] == f"2026-{number:02d}-18"


def test_dspy_cannot_choose_between_conflicting_final_totals(tmp_path):
    path = tmp_path / "estimate.txt"
    path.write_text("Amount due: EUR 1850\nTotal incl. VAT: 1500 EUR\nDate: 18/11/2026\n")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)
    extract = DSPyEstimateExtractor(DummyLM([{"estimate": {
        "amount": {"value": "1850", "quote": "Amount due: EUR 1850"},
        "estimate_date": {"value": "18/11/2026", "quote": "Date: 18/11/2026"},
    }}]))

    output = analyze_documents([attachment], extract)

    assert output.errors == [ErrorState.EXTRACTION_FAILED]
    assert [item.evidence_id for item in output.evidences] == ["ev-pdf-estimate-date"]


def test_quotes_read_back_with_a_normal_space_are_grounded_on_the_no_break_space_line(tmp_path):
    # taxonomy: estimate-quote-not-verbatim. The estimate uses U+00A0 as thousands separator; the model returns U+0020.
    path = tmp_path / "estimate.txt"
    path.write_text("Total amount: 2\u00a0450,00 EUR\nEstimate date: 2026-11-18\nDamage location: front bumper\n", encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)
    fake_lm = DummyLM([{"estimate": {
        "amount": {"value": "2 450,00", "quote": "Total amount: 2 450,00 EUR"},
        "estimate_date": {"value": "2026-11-18", "quote": "Estimate date: 2026-11-18"},
        "damaged_parts": [{"value": "front bumper", "quote": "Damage location: front bumper"}],
    }}])

    output = analyze_documents([attachment], DSPyEstimateExtractor(fake_lm))

    assert output.errors == []
    evidence = {item.evidence_id: item for item in output.evidences}
    assert evidence["ev-pdf-estimate-amount"].attributes["amount_eur"] == 2450.0
    assert evidence["ev-pdf-estimate-amount"].claim == "Total amount: 2\u00a0450,00 EUR"  # the source line, verbatim
    assert evidence["ev-pdf-damaged-parts"].attributes["parts"] == ["front bumper"]


def test_a_changed_word_is_still_not_grounded(tmp_path):
    path = tmp_path / "estimate.txt"
    path.write_text("Total amount: 2\u00a0450,00 EUR\nEstimate date: 2026-11-18\n", encoding="utf-8")
    attachment = Attachment(kind="pdf", path=path, source_ref=path.name)
    fake_lm = DummyLM([{"estimate": {
        "amount": {"value": "2 450,00", "quote": "Total: 2 450,00 EUR"},
        "estimate_date": {"value": "2026-11-18", "quote": "Estimate date: 2026-11-18"},
    }}])

    output = analyze_documents([attachment], DSPyEstimateExtractor(fake_lm))

    assert output.errors == [ErrorState.EXTRACTION_FAILED]
