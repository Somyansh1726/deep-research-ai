
# Deep Research AI

An experimental agentic AI research assistant built with Python
and locally hosted language models.

## Current Progress

This repository currently contains an early tool-calling prototype.

The prototype demonstrates:

- Connecting Ollama through its OpenAI-compatible API.
- Running Qwen 2.5 1.5B locally.
- Defining Python functions as AI tools.
- Generating structured function-call requests.
- Executing Python tools based on model requests.
- Returning tool results to the model for a final response.

## Technology

- Python 3.12
- Ollama
- Qwen 2.5 1.5B
- OpenAI Python SDK
- uv

## Run Locally

Download the model:

```powershell
ollama pull qwen2.5:1.5b
```

Install dependencies:

```powershell
uv sync
```

Run the prototype:

```powershell
uv run python prototype/tool_call_demo.py
```

Make sure Ollama is running in another terminal.

## Planned Development

- Structured research planning.
- Web search integration.
- Parallel research agents.
- Report generation.
- Gradio interface.
- Automated testing.

## Project Status

Early development. This is not yet a complete
multi-agent research application.

