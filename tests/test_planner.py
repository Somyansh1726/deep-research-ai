
import pytest
from pydantic import ValidationError

from deep_research_ai.planner import (
    WebSearchItem,
    WebSearchPlan,
)


def make_item(query, reason):
    return WebSearchItem(
        query=query,
        reason=reason,
    )


def test_valid_plan_accepts_three_searches():
    plan = WebSearchPlan(
        searches=[
            make_item("AI adoption in software", "Understand adoption trends."),
            make_item("AI productivity research", "Measure developer outcomes."),
            make_item("AI security risks", "Identify important limitations."),
        ]
    )

    assert len(plan.searches) == 3


def test_plan_rejects_two_searches():
    with pytest.raises(ValidationError):
        WebSearchPlan(
            searches=[
                make_item("AI adoption in software", "Understand adoption trends."),
                make_item("AI productivity research", "Measure developer outcomes."),
            ]
        )


def test_plan_rejects_duplicate_queries():
    with pytest.raises(ValidationError):
        WebSearchPlan(
            searches=[
                make_item("AI adoption in software", "Understand adoption trends."),
                make_item("ai adoption in software", "Understand industry changes."),
                make_item("AI security risks", "Identify important limitations."),
            ]
        )


def test_plan_rejects_empty_query():
    with pytest.raises(ValidationError):
        WebSearchItem(
            query="",
            reason="Understand the research topic.",
        )
