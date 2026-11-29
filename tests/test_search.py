import asyncio
from unittest.mock import AsyncMock, Mock

from deep_research_ai.search import search_web_async

def test_async_search_returns_validated_results():
    client = Mock()
    client.search = AsyncMock(
        return_value={
            "results": [
                {
                    "title": "Async Research Result",
                    "url": "https://example.com/async",
                    "content": "An example asynchronous search result.",
                    "score": 0.91,
                }
            ]
        }
    )

    results = asyncio.run(
        search_web_async(
            "async AI research",
            client=client,
        )
    )

    assert len(results) == 1
    assert results[0].title == "Async Research Result"
    client.search.assert_awaited_once()


def test_async_search_rejects_empty_query():
    client = Mock()
    client.search = AsyncMock()

    with pytest.raises(ValueError):
        asyncio.run(
            search_web_async("", client=client)
        )

    client.search.assert_not_awaited()

from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from deep_research_ai.search import (
    SearchResult,
    search_web,
)


def create_mock_client(results):
    client = Mock()
    client.search.return_value = {"results": results}
    return client


def test_search_returns_validated_results():
    client = create_mock_client([
        {
            "title": "Official AI Research",
            "url": "https://example.com/research",
            "content": "Research about artificial intelligence.",
            "score": 0.95,
        }
    ])

    results = search_web(
        "artificial intelligence research",
        client=client,
    )

    assert len(results) == 1
    assert isinstance(results[0], SearchResult)
    assert results[0].title == "Official AI Research"

    client.search.assert_called_once_with(
        query="artificial intelligence research",
        search_depth="basic",
        max_results=5,
        include_answer=False,
        include_raw_content=False,
    )


def test_search_rejects_empty_query():
    client = create_mock_client([])

    with pytest.raises(ValueError):
        search_web("", client=client)

    client.search.assert_not_called()


def test_search_handles_no_results():
    client = create_mock_client([])

    results = search_web(
        "some obscure research topic",
        client=client,
    )

    assert results == []


def test_search_rejects_invalid_url():
    client = create_mock_client([
        {
            "title": "Invalid result",
            "url": "not-a-valid-url",
            "content": "Some content.",
            "score": 0.8,
        }
    ])

    with pytest.raises(ValidationError):
        search_web("test query", client=client)


def test_search_rejects_invalid_max_results():
    client = create_mock_client([])

    with pytest.raises(ValueError):
        search_web("test query", client=client, max_results=0)
