
# Deep Research AI

A local-first multi-agent research assistant built with Python,
Ollama, Qwen and Tavily.

## Current Features

- Local LLM integration through Ollama.
- Structured research planning with Pydantic.
- Three distinct research queries per research task.
- Tavily web search integration.
- Validated webpage search results.
- Research orchestration connecting planning and search.
- Automated tests using pytest.
- Asynchronous Tavily web searches using AsyncTavilyClient.
- Concurrent execution using asyncio.gather().
- Per-search error handling.
- Preservation of successful results when individual searches fail.
- Search result ordering preserved.
- Execution time measurement.
- Automated concurrency and failure-handling tests.

## Architecture

1. Planner Agent generates research queries.
2. Tavily retrieves relevant webpages.
3. Research Manager coordinates the workflow.
4. Search results are grouped for report generation.

## Technology Stack

- Python 3.12
- Ollama
- Qwen 2.5 1.5B
- OpenAI Python SDK
- Pydantic
- Tavily Python SDK
- pytest
- uv

## Setup

Install dependencies:

```powershell
uv sync
```

Install and run the local model:

```powershell
ollama pull qwen2.5:1.5b
ollama run qwen2.5:1.5b
```

Create a `.env` file in the project root:

```text
TAVILY_API_KEY=your_tavily_api_key
```

Keep `.env` private. Never commit API keys.

## Run the Application

Run the research workflow:

```powershell
uv run python -m deep_research_ai.research
```

Run automated tests:

```powershell
uv run pytest -v
```

## Development Roadmap

- Parallel search execution using asyncio.
- Writer Agent and structured reports.
- Research history and report export.
- Gradio interface.
- Improved error handling and automated testing.

## Project Status

Early development. The Planner-to-Search workflow is being
developed before implementing report generation.
