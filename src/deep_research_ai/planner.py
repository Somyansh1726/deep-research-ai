
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, model_validator


MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434/v1"


class WebSearchItem(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    reason: str = Field(
        min_length=10,
        description="Why this search is important.",
    )

    query: str = Field(
        min_length=5,
        description="The specific web search query.",
    )


class WebSearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    searches: list[WebSearchItem] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three distinct research searches.",
    )

    @model_validator(mode="after")
    def validate_unique_queries(self):
        queries = [
            item.query.casefold()
            for item in self.searches
        ]

        if len(set(queries)) != len(queries):
            raise ValueError("Research queries must be distinct.")

        return self


PLANNER_INSTRUCTIONS = """
You are an expert research planning assistant.

Convert the user's research question into exactly three
useful and distinct web searches.

Each search must investigate a different research dimension.

Consider these dimensions where relevant:

1. Current applications, adoption and real-world use cases.
2. Measurable impact, performance, business value and outcomes.
3. Limitations, risks, challenges and future developments.

Adapt these dimensions to the user's actual question.

For each search:
- Write a specific search query.
- Explain why that research is important.
- Focus on a different aspect of the question.
- Avoid repeating the same idea using different wording.

Do not answer the original research question.
Only produce the structured research plan.
"""


def create_research_plan(
    query: str,
    client: OpenAI,
) -> WebSearchPlan:

    query = query.strip()

    if not query:
        raise ValueError("Research question cannot be empty.")

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": PLANNER_INSTRUCTIONS,
            },
            {
                "role": "user",
                "content": f"Create a research plan for: {query}",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "research_plan",
                "description": "Three distinct research searches.",
                "schema": WebSearchPlan.model_json_schema(),
            },
        },
        temperature=0,
        max_tokens=900,
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("The model returned an empty response.")

    return WebSearchPlan.model_validate_json(content)


def main():

    query = input("\nWhat would you like to research?\n> ").strip()

    try:
        with OpenAI(
            base_url=OLLAMA_URL,
            api_key="ollama",
        ) as client:

            plan = create_research_plan(query, client)

        print("\n========== RESEARCH PLAN ==========")

        for index, item in enumerate(plan.searches, start=1):
            print(f"\nSearch {index}: {item.query}")
            print(f"Reason: {item.reason}")

        print("\nResearch plan successfully validated.")

    except Exception as error:
        print(f"\nPlanner error: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
