
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, HttpUrl
from tavily import TavilyClient


# Project root: deep-research-ai/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load secrets from the project root.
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


def create_tavily_client() -> TavilyClient:
    """Create an authenticated Tavily client."""

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise TavilySearchError(
            "TAVILY_API_KEY is missing. Check your project .env file."
        )

    return TavilyClient(api_key=api_key)


def search_web(
    query: str,
    client: TavilyClient | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> list[SearchResult]:
    """
    Search the web and return validated results.

    An optional client is accepted so this function can be tested
    without making real API requests.
    """

    query = query.strip() if isinstance(query, str) else ""

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not 1 <= max_results <= 20:
        raise ValueError("max_results must be between 1 and 20.")

    owns_client = client is None
    active_client = client or create_tavily_client()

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
            "Check your API key, network connection and available credits."
        ) from error

    finally:
        if owns_client:
            active_client.close()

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

        # Keep only the fields our application needs.
        result_data = {
            "title": item.get("title"),
            "url": item.get("url"),
            "content": item.get("content"),
            "score": item.get("score"),
        }

        validated_results.append(
            SearchResult.model_validate(result_data)
        )

    return validated_results


def main():
    query = input("\nWhat would you like to search for?\n> ").strip()

    try:
        results = search_web(query)

        print(f"\nFound {len(results)} results.")

        for index, result in enumerate(results, start=1):
            print(f"\n{'=' * 60}")
            print(f"Result {index}: {result.title}")
            print(f"URL: {result.url}")
            print(f"Relevance: {result.score}")
            print(f"\nContent:\n{result.content[:500]}")

        print("\nSearch completed successfully.")

    except Exception as error:
        print(f"\nSearch error: {error}")


if __name__ == "__main__":
    main()
