
import inspect
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, HttpUrl
from tavily import AsyncTavilyClient, TavilyClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MAX_RESULTS = 5


class SearchResult(BaseModel):
    """A validated webpage returned by Tavily."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    title: str = Field(min_length=1)
    url: HttpUrl
    content: str = Field(min_length=1)
    score: float | None = Field(default=None, ge=0, le=1)


class TavilySearchError(RuntimeError):
    """Raised when a Tavily search cannot be completed."""


def _validate_search_input(query: str, max_results: int) -> str:
    """Validate common search arguments."""

    query = query.strip() if isinstance(query, str) else ""

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not isinstance(max_results, int) or not 1 <= max_results <= 20:
        raise ValueError("max_results must be an integer between 1 and 20.")

    return query


def _validate_search_response(response: dict) -> list[SearchResult]:
    """Convert a Tavily response into validated results."""

    if not isinstance(response, dict):
        raise TavilySearchError("Tavily returned an invalid response.")

    raw_results = response.get("results", [])

    if not isinstance(raw_results, list):
        raise TavilySearchError(
            "Tavily returned an invalid results collection."
        )

    validated_results = []

    for index, item in enumerate(raw_results, start=1):
        if not isinstance(item, dict):
            raise TavilySearchError(
                f"Search result {index} is not a valid object."
            )

        result_data = {
            "title": item.get("title"),
            "url": item.get("url"),
            "content": item.get("content"),
            "score": item.get("score"),
        }

        # Preserve Pydantic validation errors.
        validated_results.append(
            SearchResult.model_validate(result_data)
        )

    return validated_results


def create_tavily_client() -> TavilyClient:
    """Create an authenticated synchronous client."""

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise TavilySearchError(
            "TAVILY_API_KEY is missing. Check your .env file."
        )

    return TavilyClient(api_key=api_key)


def create_async_tavily_client() -> AsyncTavilyClient:
    """Create an authenticated asynchronous client."""

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise TavilySearchError(
            "TAVILY_API_KEY is missing. Check your .env file."
        )

    return AsyncTavilyClient(api_key=api_key)


def search_web(
    query: str,
    client: TavilyClient | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> list[SearchResult]:
    """Perform a synchronous Tavily search."""

    query = _validate_search_input(query, max_results)

    owns_client = client is None
    active_client = client or create_tavily_client()

    try:
        try:
            response = active_client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=False,
                include_raw_content=False,
            )
        except Exception as error:
            raise TavilySearchError(
                f"Tavily search failed ({type(error).__name__}). "
                "Check your API key, network connection and credits."
            ) from error

    finally:
        if owns_client:
            active_client.close()

    return _validate_search_response(response)


async def close_async_tavily_client(
    client: AsyncTavilyClient,
) -> None:
    """Close an asynchronous Tavily client safely."""

    close_result = client.close()

    if inspect.isawaitable(close_result):
        await close_result


async def search_web_async(
    query: str,
    client: AsyncTavilyClient | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> list[SearchResult]:
    """Perform an asynchronous Tavily search."""

    query = _validate_search_input(query, max_results)

    owns_client = client is None
    active_client = client or create_async_tavily_client()

    try:
        try:
            response = await active_client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=False,
                include_raw_content=False,
            )
        except Exception as error:
            raise TavilySearchError(
                f"Tavily async search failed ({type(error).__name__}). "
                "Check your API key, network connection and credits."
            ) from error

    finally:
        if owns_client:
            await close_async_tavily_client(active_client)

    return _validate_search_response(response)


def main():
    query = input("\nWhat would you like to search for?\n> ")

    try:
        results = search_web(query)

        print(f"\nFound {len(results)} results.")

        for index, result in enumerate(results, start=1):
            print(f"\n{index}. {result.title}")
            print(f"URL: {result.url}")
            print(f"Relevance: {result.score}")
            print(f"Content: {result.content[:500]}")

    except Exception as error:
        print(f"\nSearch error: {error}")


if __name__ == "__main__":
    main()
