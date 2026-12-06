"""A small research agent that can search the web and calculate expressions."""

import ast
import json
import operator
import os
from typing import Any

from dotenv import load_dotenv
from groq import APIError, BadRequestError, Groq
from tavily import TavilyClient

load_dotenv()

MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a helpful AI research agent. Use web_search for current or
changing information, and use calculate for mathematical calculations. Call tools
as many times as needed to gather the required results. After receiving tool
results, provide a clear final answer. When you use web search, include useful
source URLs in your answer. If a tool reports an error, explain the limitation
clearly rather than inventing a result.

When calling web_search, provide exactly one argument named query with a string
value. When calling calculate, provide exactly one argument named expression
with a string value. Do not add any other arguments.

For a question that needs one fact and one calculation, search once for a
relevant estimate, choose the best usable result, then calculate from it. Do not
repeat searches for the same fact unless the first search returned no usable
information. State when a figure is an estimate and include its source URL."""


def get_groq_client() -> Groq:
    """Create a Groq client, with a clear message when its key is missing."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    return Groq(api_key=api_key)


def get_tavily_client() -> TavilyClient:
    """Create a Tavily client, with a clear message when its key is missing."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is missing. Add it to your .env file.")
    return TavilyClient(api_key=api_key)


def web_search(query: str) -> str:
    """Search Tavily and format up to three results for the language model."""
    try:
        response = get_tavily_client().search(
            query=query,
            max_results=3,
            search_depth="basic",
        )
        results = response.get("results", [])
        if not results:
            return f"No search results found for: {query}"

        formatted_results = []
        for result in results:
            formatted_results.append(
                "Title: {title}\nURL: {url}\nContent: {content}".format(
                    title=result.get("title", "Untitled"),
                    url=result.get("url", "No URL provided"),
                    content=result.get("content", "No content provided"),
                )
            )
        return "\n\n".join(formatted_results)
    except Exception as error:
        return f"Web search failed: {error}"


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_math_node(node: ast.AST) -> int | float:
    """Evaluate only numeric literals and basic arithmetic operator nodes."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_math_node(node.left)
        right = _evaluate_math_node(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_math_node(node.operand))
    raise ValueError("Use numbers and basic arithmetic operators only.")


def calculate(expression: str) -> str:
    """Calculate a basic arithmetic expression without Python built-ins."""
    try:
        parsed_expression = ast.parse(expression, mode="eval")
        result = _evaluate_math_node(parsed_expression.body)
        return str(result)
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        return f"Calculation failed: {error}"


AVAILABLE_TOOLS = {
    "web_search": web_search,
    "calculate": calculate,
}

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or changing information. Use this when the answer needs up-to-date facts or sources.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The topic or question to search for."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression using basic arithmetic. Use this for calculations instead of estimating mentally.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "A mathematical expression, such as (12 + 8) / 4."}},
                "required": ["expression"],
            },
        },
    },
]


def run_agent(question: str, max_iterations: int = 5) -> str:
    """Run the Groq tool-calling loop until a final answer is returned."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    client = get_groq_client()
    successful_search_completed = False
    web_sources: list[tuple[str, str]] = []

    for _ in range(max_iterations):
        tools_for_this_iteration = TOOL_DEFINITIONS
        if successful_search_completed:
            # One Tavily search returns up to three sources. Once it succeeds,
            # move on to calculation or synthesis instead of repeating it.
            tools_for_this_iteration = [
                tool
                for tool in TOOL_DEFINITIONS
                if tool["function"]["name"] != "web_search"
            ]
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tools_for_this_iteration,
                tool_choice="auto",
                temperature=0.2,
                parallel_tool_calls=False,
            )
        except BadRequestError as error:
            if "tool_use_failed" in str(error) or "Tool call validation failed" in str(error):
                return (
                    "Groq could not create a valid tool call for this question. "
                    "Please try again with a more specific request."
                )
            return f"Groq rejected the request: {error}"
        except APIError as error:
            return f"The Groq API request failed: {error}"
        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        if not tool_calls:
            answer = assistant_message.content or "The model returned an empty answer."
            missing_sources = [
                (title, url) for title, url in web_sources if url not in answer
            ]
            if missing_sources:
                answer += "\n\nSources:\n" + "\n".join(
                    f"- [{title}]({url})" for title, url in missing_sources
                )
            return answer

        # Preserve the assistant's tool-call IDs so each result can be matched.
        messages.append(assistant_message.model_dump(exclude_none=True))
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments)
                function = AVAILABLE_TOOLS.get(function_name)
                if function is None:
                    result = f"Unknown tool requested: {function_name}"
                else:
                    result = function(**arguments)
                    if function_name == "web_search" and not result.startswith(
                        ("No search results found", "Web search failed")
                    ):
                        successful_search_completed = True
                        current_title = "Web search result"
                        for line in result.splitlines():
                            if line.startswith("Title: "):
                                current_title = line.removeprefix("Title: ").strip()
                            elif line.startswith("URL: "):
                                url = line.removeprefix("URL: ").strip()
                                if url.startswith(("https://", "http://")):
                                    web_sources.append((current_title, url))
            except (json.JSONDecodeError, TypeError) as error:
                result = f"Invalid arguments for {function_name}: {error}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                }
            )

    return f"I could not finish the answer within {max_iterations} tool-calling iterations."


if __name__ == "__main__":
    print("=== AI Research Agent ===")
    user_question = input("What would you like to research or calculate? ").strip()
    if user_question:
        try:
            print(run_agent(user_question))
        except RuntimeError as error:
            print(error)
    else:
        print("Please enter a question.")
