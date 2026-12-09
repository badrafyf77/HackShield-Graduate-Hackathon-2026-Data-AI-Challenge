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
