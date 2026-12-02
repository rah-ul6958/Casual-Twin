"""Incident report (Phase 7, task C4): the PDF renderer and which alerts can be reported."""

from causaltwin.api.incident_report import markdown_to_pdf, reportable


def test_markdown_to_pdf_renders_headings_quotes_tables_and_lists() -> None:
    """A small report with every element becomes a PDF; characters outside Latin-1 do not break it."""
    markdown = (
        "# Incident report\n\n> SIMULATED DATA. Not a real machine.\n\n## State\n\n"
        "| Variable | Value |\n|---|---|\n| bearing_temp | 74.03 |\n| path | a → b |\n\n"
        "**Reduce spindle_speed by 15%.**\n\n- Cost: 9.9 illustrative units\n1. first path\n"
    )
    content = markdown_to_pdf(markdown)
    assert content[:4] == b"%PDF" and len(content) > 800


def test_only_risk_and_confirmed_drift_alerts_are_reportable() -> None:
    """Risk alerts and confirmed drifts can be exported; suspected drifts and errors cannot."""
    assert reportable({"kind": "risk", "step": 10})
    assert reportable({"kind": "drift", "status": "confirmed"})
    assert not reportable({"kind": "drift", "status": "suspected"})
    assert not reportable({"kind": "error", "message": "boom"})
