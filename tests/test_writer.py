import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_research_ai.planner import WebSearchItem
from deep_research_ai.research import SearchBatch
from deep_research_ai.search import SearchResult
from deep_research_ai.writer import (
    collect_sources,
    create_research_report,
    extract_evidence_items,
    render_report_markdown,
)


def make_batches():
    first_batch = SearchBatch(
        search=WebSearchItem(
            query="agentic AI applications",
            reason="Understand current applications.",
        ),
        results=[
            SearchResult(
                title="AI Applications",
                url="https://example.com/applications",
                content=(
                    "AI agents can support software development tasks. "
                    "They can also create test cases and identify defects."
                ),
                score=0.95,
            ),
            SearchResult(
                title="AI Productivity",
                url="https://example.com/productivity",
                content=(
                    "Automation can change developer workflows. "
                    "Developers still need human oversight when reviewing output."
                ),
                score=0.90,
            ),
        ],
    )
    second_batch = SearchBatch(
        search=WebSearchItem(
            query="agentic AI impact",
            reason="Understand measurable impact.",
        ),
        results=[
            SearchResult(
                title="AI Applications Duplicate",
                url="https://example.com/applications/",
                content="Duplicate webpage.",
                score=0.80,
            ),
        ],
    )
    return [first_batch, second_batch]


def make_report_payload():
    return {
        "themes": [
            {
                "heading": "Software development tasks",
                "evidence_ids": ["E01", "E02"],
            },
            {
                "heading": "Workflow and human oversight",
                "evidence_ids": ["E03", "E04"],
            },
        ],
        "follow_up_questions": [
            "How should teams evaluate agent performance?",
            "What safeguards are needed for autonomous coding agents?",
        ],
    }


def make_fake_client(payload):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload))
            )
        ]
    )
    return client


def test_collect_sources_deduplicates_trailing_slashes_and_tracking_urls():
    batches = make_batches()
    extra_batch = SearchBatch(
        search=WebSearchItem(
            query="agentic AI impact",
            reason="Check duplicate article URLs.",
        ),
        results=[
            SearchResult(
                title="Forrester article",
                url=(
                    "https://www.forrester.com/blogs/agentic-software-development"
                    "?ref_search=123&utm_source=search#section"
                ),
                content="Forrester explains agentic software development clearly.",
                score=0.80,
            ),
            SearchResult(
                title="Forrester article duplicate",
                url="https://www.forrester.com/blogs/agentic-software-development",
                content="Duplicate tracked URL.",
                score=0.79,
            ),
        ],
    )
    sources = collect_sources([*batches, extra_batch])
    assert len(sources) == 3
    assert [source.source_id for source in sources] == ["S1", "S2", "S3"]


def test_extract_evidence_uses_text_from_sources_verbatim():
    sources = collect_sources(make_batches())
    evidence = extract_evidence_items(
        sources, "agentic AI software development productivity"
    )
    assert len(evidence) >= 4
    assert evidence[0].text in sources[0].content
    assert evidence[0].source_id == "S1"


def test_excerpt_filter_skips_headings_and_incomplete_fragments():
    batch = SearchBatch(
        search=WebSearchItem(
            query="agentic software testing",
            reason="Find concrete examples of agentic software testing.",
        ),
        results=[
            SearchResult(
                title="Testing evidence",
                url="https://example.com/testing",
                content=(
                    "## Software testing overview\n"
                    "An unfinished source fragment that stops because\n"
                    "AI agents can generate test cases and identify software defects.\n"
                    "A list introduction that ends with a colon:\n"
                    "Human reviewers should approve changes before deployment."
                ),
                score=0.95,
            )
        ],
    )
    sources = collect_sources([batch])
    evidence = extract_evidence_items(sources, "agentic software testing")
    returned = [item.text for item in evidence]
    assert "AI agents can generate test cases and identify software defects." in returned
    assert "Human reviewers should approve changes before deployment." in returned
    assert not any(text.startswith("##") for text in returned)
    assert not any(text.endswith("because") for text in returned)
    assert not any(text.endswith(":") for text in returned)


def test_writer_returns_validated_evidence_groups():
    client = make_fake_client(make_report_payload())
    report = create_research_report(
        "agentic AI software development productivity", make_batches(), client
    )
    assert len(report.themes) == 2
    assert len(report._evidence_items) >= 4
    client.chat.completions.create.assert_called_once()


def test_writer_rejects_unknown_evidence_ids():
    payload = make_report_payload()
    payload["themes"][0]["evidence_ids"] = ["E99", "E02"]
    with pytest.raises(ValueError, match="unknown evidence IDs"):
        create_research_report(
            "agentic AI software development productivity",
            make_batches(),
            make_fake_client(payload),
        )


def test_writer_rejects_reusing_evidence_in_multiple_themes():
    payload = make_report_payload()
    payload["themes"][1]["evidence_ids"] = ["E02", "E04"]
    with pytest.raises(ValueError, match="cannot appear in multiple themes"):
        create_research_report(
            "agentic AI software development productivity",
            make_batches(),
            make_fake_client(payload),
        )


def test_markdown_reports_source_and_excerpt_counts_and_keeps_source_lines_separate():
    batches = make_batches()
    sources = collect_sources(batches)
    report = create_research_report(
        "agentic AI software development productivity",
        batches,
        make_fake_client(make_report_payload()),
    )
    markdown = render_report_markdown(report, sources)
    assert "Unique source URLs after removing common tracking parameters: 2." in markdown
    assert "Sources represented in the themes: 2 of 2 unique source URLs." in markdown
    assert "Evidence excerpts included in the themes: 4 of 4 selected excerpts." in markdown
    assert "AI agents can support software development tasks." in markdown
    assert "https://example.com/applications" in markdown
    assert "Search relevance scores reflect retrieval ranking" in markdown
    assert "40%" not in markdown
    assert "\n\n- [S1]" in markdown
    assert "\n\n- [S2]" in markdown


def test_excerpt_filter_rejects_internal_truncation_markers():
    batch = SearchBatch(
        search=WebSearchItem(
            query="agentic software testing",
            reason="Find concrete examples of agentic software testing.",
        ),
        results=[
            SearchResult(
                title="Truncated evidence",
                url="https://example.com/truncated",
                content=(
                    "This sentence is complete and should remain available to readers. "
                    "This fragment is cut off in the middle of a thought [... ] "
                    "and then continues with unrelated text that ends here. "
                    "This fragment has a unicode omission … and then more text. "
                    "A complete final sentence explains how agents identify defects."
                ),
                score=0.95,
            )
        ],
    )
    sources = collect_sources([batch])
    evidence = extract_evidence_items(sources, "agentic software testing")
    returned = [item.text for item in evidence]

    assert any("complete final sentence" in text for text in returned)
    assert not any("cut off in the middle" in text for text in returned)
    assert not any("unicode omission" in text for text in returned)


def test_writer_rejects_empty_question():
    with pytest.raises(ValueError, match="cannot be empty"):
        create_research_report("   ", make_batches(), make_fake_client({}))


def test_source_extraction_returns_only_complete_bounded_excerpts():
    sources = collect_sources(make_batches())
    evidence = extract_evidence_items(sources, "agentic AI software development")
    assert all(item.text.strip() for item in evidence)
    assert all(35 <= len(item.text) <= 420 for item in evidence)
    assert all(item.text.rstrip()[-1] in ".!?)]'\u201d\u2019" for item in evidence)
