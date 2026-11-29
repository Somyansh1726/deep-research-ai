
import asyncio
import time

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
                reason="Understand risks and limitations.",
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

    async def fake_search(query):
        executed_queries.append(query)
        return [make_result(query)]

    batches = asyncio.run(
        execute_search_plan(plan, search_function=fake_search)
    )

    assert executed_queries == [
        item.query for item in plan.searches
    ]

    assert len(batches) == 3
    assert all(len(batch.results) == 1 for batch in batches)


def test_execute_search_preserves_query_reasons():
    plan = make_plan()

    async def fake_search(query):
        return []

    batches = asyncio.run(
        execute_search_plan(plan, search_function=fake_search)
    )

    for original, batch in zip(plan.searches, batches):
        assert batch.search.query == original.query
        assert batch.search.reason == original.reason


def test_execute_search_handles_empty_results():
    plan = make_plan()

    async def fake_search(query):
        return []

    batches = asyncio.run(
        execute_search_plan(plan, search_function=fake_search)
    )

    assert len(batches) == 3
    assert all(batch.results == [] for batch in batches)
    assert all(batch.error is None for batch in batches)


def test_execute_search_keeps_successes_when_one_search_fails():
    plan = make_plan()

    async def fake_search(query):
        if "productivity" in query:
            raise RuntimeError("Simulated search failure")

        return [make_result(query)]

    batches = asyncio.run(
        execute_search_plan(plan, search_function=fake_search)
    )

    assert len(batches) == 3

    successful_batches = [
        batch for batch in batches if batch.error is None
    ]

    failed_batches = [
        batch for batch in batches if batch.error is not None
    ]

    assert len(successful_batches) == 2
    assert len(failed_batches) == 1
    assert "Simulated search failure" in failed_batches[0].error


def test_searches_run_concurrently():
    plan = make_plan()

    active_searches = 0
    maximum_active_searches = 0

    async def fake_search(query):
        nonlocal active_searches, maximum_active_searches

        active_searches += 1
        maximum_active_searches = max(
            maximum_active_searches,
            active_searches,
        )

        await asyncio.sleep(0.05)

        active_searches -= 1

        return [make_result(query)]

    batches = asyncio.run(
        execute_search_plan(plan, search_function=fake_search)
    )

    assert len(batches) == 3
    assert maximum_active_searches == 3


def test_searches_preserve_original_plan_order():
    plan = make_plan()

    async def fake_search(query):
        # Make earlier searches slower than later ones.
        delay = 0.09 if "applications" in query else 0.01
        await asyncio.sleep(delay)
        return [make_result(query)]

    batches = asyncio.run(
        execute_search_plan(plan, search_function=fake_search)
    )

    assert [
        batch.search.query for batch in batches
    ] == [
        item.query for item in plan.searches
    ]
