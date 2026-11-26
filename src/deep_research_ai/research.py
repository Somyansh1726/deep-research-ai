
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from deep_research_ai.planner import (
    MODEL_NAME,
    OLLAMA_URL,
    WebSearchItem,
    WebSearchPlan,
    create_research_plan,
)
from deep_research_ai.search import SearchResult, search_web


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class SearchBatch(BaseModel):
    """Results belonging to one planned search."""

    search: WebSearchItem
    results: list[SearchResult]


class ResearchRun(BaseModel):
    """Complete output from one research run."""

    original_query: str
    plan: WebSearchPlan
    search_batches: list[SearchBatch]


def execute_search_plan(
    plan: WebSearchPlan,
    search_function=None,
    on_progress=None,
) -> list[SearchBatch]:
    """Execute each planned search and collect its results."""

    active_search = search_function or search_web
    batches = []

    for index, item in enumerate(plan.searches, start=1):
        if on_progress:
            on_progress(
                f"Searching {index}/{len(plan.searches)}: {item.query}"
            )

        results = active_search(item.query)

        batches.append(
            SearchBatch(
                search=item,
                results=results,
            )
        )

    return batches


def run_research(
    query: str,
    search_function=None,
    on_progress=None,
) -> ResearchRun:
    """Run the Planner and execute its web searches."""

    if not query.strip():
        raise ValueError("Research question cannot be empty.")

    # Generate the structured plan using the local model.
    with OpenAI(
        base_url=OLLAMA_URL,
        api_key="ollama",
    ) as client:

        plan = create_research_plan(query, client)

    if on_progress:
        on_progress(
            f"Planning complete. Executing {len(plan.searches)} searches."
        )

    # Retrieve actual web results for every planned query.
    batches = execute_search_plan(
        plan,
        search_function=search_function,
        on_progress=on_progress,
    )

    return ResearchRun(
        original_query=query,
        plan=plan,
        search_batches=batches,
    )


def main():
    query = input("\nWhat would you like to research?\n> ").strip()

    try:
        research = run_research(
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

        print(f"\nTotal webpages retrieved: {total_results}")
        print("Research collection completed successfully.")

    except Exception as error:
        print(
            f"\nResearch error: {type(error).__name__}: {error}"
        )


if __name__ == "__main__":
    main()
