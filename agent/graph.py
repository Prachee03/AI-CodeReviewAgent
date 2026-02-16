"""
LangGraph code review agent — uses Google Gemini for all LLM calls.
"""
import os
import re
import time
from pathlib import Path
from typing import Annotated, TypedDict

# Load .env so GEMINI_API_KEY / GOOGLE_API_KEY are available when agent is used directly
try:
    from dotenv import load_dotenv
    # Prefer .env in project root (parent of agent/)
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    load_dotenv()  # fallback: cwd
except ImportError:
    pass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


def _get_llm(
    model: str | None = None,
    max_output_tokens: int | None = None,
):
    """Build Gemini LLM. Uses GOOGLE_API_KEY or GEMINI_API_KEY."""
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Set GOOGLE_API_KEY or GEMINI_API_KEY in your environment or .env"
        )
    kwargs = {
        "model": model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
        "api_key": api_key,
        "temperature": 0.2,
    }
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    return ChatGoogleGenerativeAI(**kwargs)


def truncate_code(code: str, max_chars: int) -> tuple[str, bool]:
    """Return (code, was_truncated)."""
    if max_chars <= 0 or len(code) <= max_chars:
        return code, False
    return code[:max_chars] + "\n\n# ... [truncated for quota]\n", True


def _parse_retry_seconds(error_message: str) -> int:
    """Parse 'Please retry in 37.899755965s' or similar from 429 error. Default 40."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", error_message, re.IGNORECASE)
    if match:
        return max(1, int(float(match.group(1))) + 1)
    return 40


def _invoke_with_retry(llm, messages, max_retries: int = 3):
    """Call llm.invoke; on 429 RESOURCE_EXHAUSTED, wait and retry."""
    last_error = None
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            last_error = e
            msg = str(e)
            if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                raise
            if attempt == max_retries - 1:
                raise
            wait = _parse_retry_seconds(msg)
            time.sleep(wait)
    raise last_error


class CodeReviewState(TypedDict):
    """State for the code review pipeline."""

    code: str
    language: str
    messages: Annotated[list, add_messages]
    security_findings: str
    style_findings: str
    suggestions: str
    summary: str


def create_code_review_graph(
    model: str | None = None,
    max_output_tokens: int | None = None,
    delay_between_calls_seconds: int = 0,
):
    """Create and compile the code review LangGraph. Uses Gemini."""
    llm = _get_llm(model=model, max_output_tokens=max_output_tokens)

    def _review_node(
        system_prompt: str,
        result_key: str | None = None,
    ):
        def node(state: CodeReviewState):
            if delay_between_calls_seconds > 0:
                time.sleep(delay_between_calls_seconds)
            user_content = f"Language: {state['language']}\n\nCode:\n```\n{state['code']}\n```"
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_content),
            ]
            response = _invoke_with_retry(llm, messages)
            content = response.content if hasattr(response, "content") else str(response)
            out: dict = {"messages": [response]}
            if result_key:
                out[result_key] = content
            return out

        return node

    brevity = "Reply in at most 2-4 short bullet points. Keep each point one line."
    security_prompt = (
        "You are a security-focused code reviewer. For the given code snippet, "
        "list potential security issues (injection, secrets, XSS). " + brevity + " "
        "If none, say \"No security issues found.\""
    )
    style_prompt = (
        "You are a style and best-practices code reviewer. Comment on naming and structure. "
        + brevity + " If the code is fine, say \"No style issues.\""
    )
    suggestions_prompt = (
        "Suggest 1-2 concrete improvements only. One short sentence each. No code blocks."
    )
    summary_prompt = (
        "One sentence overall verdict only. No bullet list."
    )

    workflow = StateGraph(CodeReviewState)

    workflow.add_node(
        "security",
        _review_node(security_prompt, "security_findings"),
    )
    workflow.add_node(
        "style",
        _review_node(style_prompt, "style_findings"),
    )
    workflow.add_node(
        "suggestions",
        _review_node(suggestions_prompt, "suggestions"),
    )
    workflow.add_node(
        "summary",
        _review_node(summary_prompt, "summary"),
    )

    workflow.set_entry_point("security")
    workflow.add_edge("security", "style")
    workflow.add_edge("style", "suggestions")
    workflow.add_edge("suggestions", "summary")
    workflow.add_edge("summary", END)

    return workflow.compile()


def run_review(
    code: str,
    language: str = "python",
    model: str | None = None,
    max_code_chars: int | None = None,
    max_output_tokens: int | None = None,
    delay_between_calls_seconds: int = 0,
) -> dict:
    """Run the code review pipeline and return the final state."""
    code_to_use, truncated = truncate_code(code, max_code_chars or 0)
    graph = create_code_review_graph(
        model=model,
        max_output_tokens=max_output_tokens,
        delay_between_calls_seconds=delay_between_calls_seconds,
    )
    initial: CodeReviewState = {
        "code": code_to_use,
        "language": language,
        "messages": [],
        "security_findings": "",
        "style_findings": "",
        "suggestions": "",
        "summary": "",
    }
    final = graph.invoke(initial)
    if truncated:
        final["_truncated"] = True
    return final
