from pathlib import Path

import pytest

from deep_research_ai.research import save_report_markdown


def test_save_report_creates_markdown_file(tmp_path: Path):
    report = "# Evidence Digest\n\nA retrieved evidence summary."

    saved_path = save_report_markdown(
        report,
        "How is agentic AI changing software development in 2026?",
        reports_dir=tmp_path,
    )

    assert saved_path.parent == tmp_path
    assert saved_path.suffix == ".md"
    assert saved_path.is_file()
    assert saved_path.read_text(encoding="utf-8") == report + "\n"
    assert "agentic-ai-changing-software-development-in-2026" in saved_path.name


def test_save_report_sanitizes_query_for_filename(tmp_path: Path):
    saved_path = save_report_markdown(
        "# Report",
        "../../Unsafe: Query / with symbols!!!",
        reports_dir=tmp_path,
    )

    assert saved_path.parent == tmp_path
    assert ".." not in saved_path.name
    assert "/" not in saved_path.name
    assert "\\" not in saved_path.name


def test_save_report_does_not_accept_empty_report(tmp_path: Path):
    with pytest.raises(ValueError, match="Markdown report cannot be empty"):
        save_report_markdown("  ", "A research question", reports_dir=tmp_path)


def test_save_report_does_not_accept_empty_query(tmp_path: Path):
    with pytest.raises(ValueError, match="Research question cannot be empty"):
        save_report_markdown("# Report", "  ", reports_dir=tmp_path)
