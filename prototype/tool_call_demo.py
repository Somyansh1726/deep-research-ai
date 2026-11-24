
import json
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen2.5:1.5b"


# Our actual Python tool.
def get_project_facts(question):
    print("\n[TOOL EXECUTED] get_project_facts()")

    return (
        "Verified information: The Deep Research project has "
        "four agents: Planner Agent, Search Agent, Writer Agent "
        "and Email Agent. ResearchManager coordinates them."
    )


# Tell the model which Python tool is available.
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_project_facts",
            "description": "Retrieve verified facts about the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The information being requested."
                    }
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    }
]

tool_functions = {
    "get_project_facts": get_project_facts
}

messages = [
    {
        "role": "system",
        "content": (
            "You are a research assistant. "
            "You MUST call get_project_facts to answer questions "
            "about this project's architecture. Do not guess."
        ),
    },
    {
        "role": "user",
        "content": (
            "Call get_project_facts and tell me the names "
            "of all four agents."
        ),
    },
]


def main():

    # STEP 1: Ask the model whether it wants to use a tool.
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        temperature=0,
    )

    assistant_message = response.choices[0].message

    if not assistant_message.tool_calls:
        print("FAILED: No tool call generated.")
        print(assistant_message.content)
        return

    # STEP 2: Save the model's tool request.
    messages.append(
        assistant_message.model_dump(exclude_none=True)
    )

    # STEP 3: Execute the requested Python function.
    for tool_call in assistant_message.tool_calls:

        name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        if name not in tool_functions:
            raise ValueError(f"Unknown tool: {name}")

        result = tool_functions[name](**arguments)

        # STEP 4: Return the Python result to the model.
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        })

    # STEP 5: Ask the model to produce its final answer.
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0,
    )

    print("\nFINAL ANSWER:")
    print(final_response.choices[0].message.content)


if __name__ == "__main__":
    try:
        main()
    finally:
        client.close()
