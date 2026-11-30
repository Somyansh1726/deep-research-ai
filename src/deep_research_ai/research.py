
import asyncio
import re
import time
from datetime import datetime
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
from deep_research_ai.writer import (
    collect_sources,
    create_research_report,
    render_report_markdown,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
load_dotenv(PROJECT_ROOT / ".env")


def save_report_markdown(
    markdown_report: str,
    query: str,
    reports_dir: Path | None = None,
) -> Path:
    """Save a Markdown research report and return its path.

    Filenames use a timestamp plus a conservative slug derived from the
    research question. Exclusive file creation prevents accidental overwrite.
    ``reports_dir`` is injectable so the function can be tested with tmp_path.
    """

    if not isinstance(markdown_report, str) or not markdown_report.strip():
        raise ValueError("Markdown report cannot be empty.")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Research question cannot be empty.")

    output_dir = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = re.sub(r"[^a-z0-9]+", "-", query.casefold()).strip("-")
    slug = slug[:64].strip("-") or "research-report"
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    base_name = f"{timestamp}_{slug}"

    report_text = markdown_report.rstrip() + "\n"
    candidate = output_dir / f"{base_name}.md"
    suffix = 2

    while True:
        try:
            # mode='x' guarantees that an existing report is never overwritten.
            with candidate.open("x", encoding="utf-8", newline="\n") as file:
                file.write(report_text)
            return candidate
        except FileExistsError:
            candidate = output_dir / f"{base_name}_{suffix}.md"
            suffix += 1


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
    """Execute planned searches concurrently."""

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
                    f"Completed search {index}: {len(results)} results"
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

    # Generate the research plan using local Ollama.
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
        print(f"Search elapsed time: {research.elapsed_seconds:.2f} seconds")

        # Do not attempt report generation without usable sources.
        if total_results == 0:
            print("\nNo usable search results. Report generation skipped.")
            return

        # WRITER AGENT
        print("\nGenerating research report with the local Writer Agent...")

        with OpenAI(
            base_url=OLLAMA_URL,
            api_key="ollama",
        ) as writer_client:

            report = create_research_report(
                research.original_query,
                research.search_batches,
                writer_client,
            )

        sources = collect_sources(research.search_batches)

        markdown_report = render_report_markdown(
            report,
            sources,
        )

        report_path = save_report_markdown(
            markdown_report,
            research.original_query,
        )

        print("\n========== GENERATED RESEARCH REPORT ==========\n")
        print(markdown_report)
        print(f"\nReport saved to: {report_path.resolve()}")

    except Exception as error:
        print(
            f"\nResearch error: {type(error).__name__}: {error}"
        )


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
