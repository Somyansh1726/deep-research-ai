
import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from deep_research_ai.planner import (
    OLLAMA_URL,
    WebSearchItem,
    WebSearchPlan,
    create_research_plan,
)
from deep_research_ai.search import (
    SearchResult,
    create_async_tavily_client,
    close_async_tavily_client,
    search_web_async,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class SearchBatch(BaseModel):
    """Results belonging to one planned search."""

    search: WebSearchItem
    results: list[SearchResult]
    error: str | None = None


class ResearchRun(BaseModel):
    """Complete output from one research run."""

    original_query: str
    plan: WebSearchPlan
    search_batches: list[SearchBatch]
    elapsed_seconds: float


async def execute_search_plan(
    plan: WebSearchPlan,
    search_function=None,
    on_progress=None,
) -> list[SearchBatch]:
    """
    Execute planned searches concurrently.

    A failed search is recorded in its own batch without
    discarding successful results from other searches.
    """

    owns_client = search_function is None
    client = create_async_tavily_client() if owns_client else None

    if owns_client:

        async def active_search(query):
            return await search_web_async(
                query,
                client=client,
            )

    else:
        active_search = search_function

    async def run_one(index: int, item: WebSearchItem) -> SearchBatch:

        if on_progress:
            on_progress(
                f"Started search {index}/{len(plan.searches)}: "
                f"{item.query}"
            )

        try:
            results = await active_search(item.query)

            if on_progress:
                on_progress(
                    f"Completed search {index}: "
                    f"{len(results)} results"
                )

            return SearchBatch(
                search=item,
                results=results,
            )

        except Exception as error:
            if on_progress:
                on_progress(
                    f"Search {index} failed: "
                    f"{type(error).__name__}: {error}"
                )

            return SearchBatch(
                search=item,
                results=[],
                error=f"{type(error).__name__}: {error}",
            )

    try:
        tasks = [
            run_one(index, item)
            for index, item in enumerate(plan.searches, start=1)
        ]

        # Start all searches concurrently and preserve plan order.
        return await asyncio.gather(*tasks)

    finally:
        if client is not None:
            await close_async_tavily_client(client)


async def run_research(
    query: str,
    search_function=None,
    on_progress=None,
) -> ResearchRun:
    """Generate a plan and execute its searches concurrently."""

    query = query.strip()

    if not query:
        raise ValueError("Research question cannot be empty.")

    started_at = time.perf_counter()

    # The Planner uses the local Ollama model.
    with OpenAI(
        base_url=OLLAMA_URL,
        api_key="ollama",
    ) as client:

        plan = create_research_plan(query, client)

    if on_progress:
        on_progress(
            f"Planning complete. Starting {len(plan.searches)} "
            "concurrent searches."
        )

    batches = await execute_search_plan(
        plan,
        search_function=search_function,
        on_progress=on_progress,
    )

    elapsed = time.perf_counter() - started_at

    return ResearchRun(
        original_query=query,
        plan=plan,
        search_batches=batches,
        elapsed_seconds=elapsed,
    )


async def async_main():
    query = input("\nWhat would you like to research?\n> ").strip()

    try:
        research = await run_research(
            query,
            on_progress=print,
        )

        print("\n========== RESEARCH RESULTS ==========")

        total_results = 0

        for index, batch in enumerate(
            research.search_batches,
            start=1,
        ):
            print(f"\n{'=' * 65}")
            print(f"SEARCH {index}: {batch.search.query}")
            print(f"Reason: {batch.search.reason}")

            if batch.error:
                print(f"Search failed: {batch.error}")
                continue

            print(f"Results found: {len(batch.results)}")

            for result_index, result in enumerate(
                batch.results,
                start=1,
            ):
                total_results += 1

                print(f"\n  {result_index}. {result.title}")
                print(f"     URL: {result.url}")
                print(f"     Relevance: {result.score}")
                print(f"     Content: {result.content[:350]}...")

        failed_searches = sum(
            batch.error is not None
            for batch in research.search_batches
        )

        print(f"\nTotal webpages retrieved: {total_results}")
        print(f"Failed searches: {failed_searches}")
        print(f"Elapsed time: {research.elapsed_seconds:.2f} seconds")
        print("Research collection completed.")

    except Exception as error:
        print(
            f"\nResearch error: {type(error).__name__}: {error}"
        )


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
