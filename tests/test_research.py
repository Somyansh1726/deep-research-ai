
import pytest

from deep_research_ai.planner import (
    WebSearchItem,
    WebSearchPlan,
)
from deep_research_ai.search import SearchResult
from deep_research_ai.research import execute_search_plan


def make_plan():
    return WebSearchPlan(
        searches=[
            WebSearchItem(
                query="agentic AI applications",
                reason="Understand current real-world applications.",
            ),
            WebSearchItem(
                query="agentic AI developer productivity",
                reason="Understand productivity and business impact.",
            ),
            WebSearchItem(
                query="agentic AI limitations",
                reason="Understand risks and technical limitations.",
            ),
        ]
    )


def make_result(query):
    return SearchResult(
        title=f"Research result for {query}",
        url="https://example.com/research",
        content=f"Example research content about {query}.",
        score=0.9,
    )


def test_execute_searches_for_every_planned_query():
    plan = make_plan()
    executed_queries = []

    def fake_search(query):
        executed_queries.append(query)
        return [make_result(query)]

    batches = execute_search_plan(
        plan,
        search_function=fake_search,
    )

    assert executed_queries == [
        item.query for item in plan.searches
    ]

    assert len(batches) == 3

    for batch in batches:
        assert len(batch.results) == 1


def test_execute_search_preserves_query_reasons():
    plan = make_plan()

    batches = execute_search_plan(
        plan,
        search_function=lambda query: [],
    )

    for original, batch in zip(plan.searches, batches):
        assert batch.search.query == original.query
        assert batch.search.reason == original.reason


def test_execute_search_handles_empty_results():
    plan = make_plan()

    batches = execute_search_plan(
        plan,
        search_function=lambda query: [],
    )

    assert len(batches) == 3
    assert all(batch.results == [] for batch in batches)


def test_execute_search_propagates_search_errors():
    plan = make_plan()

    def failing_search(query):
        raise RuntimeError("Simulated search failure")

    with pytest.raises(RuntimeError, match="Simulated search failure"):
        execute_search_plan(
            plan,
            search_function=failing_search,
        )

