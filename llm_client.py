"""Call Nebius Token Factory (OpenAI-compatible) to produce structured JSON."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import APIError, OpenAI, RateLimitError

# OpenAI-compatible Nebius endpoint (see Token Factory docs)
DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
# Strong general-purpose instruct model with a large context window
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V3.2"

SYSTEM_PROMPT = """You are an expert software engineer. Given excerpts from a GitHub repository \
(tree, README, config, and source files), produce a concise analysis.

You MUST respond with a single JSON object only (no markdown fences, no extra text) with exactly these keys:
- "summary": string, markdown allowed (e.g. **bold** for project name). 2-6 sentences on what the project does.
- "technologies": array of strings: main languages, frameworks, and important libraries or runtimes.
- "structure": string describing layout (important directories, where core code lives, tests, docs).

Be accurate; if something is unclear from the excerpts, say so briefly instead of guessing."""


USER_TEMPLATE = """Repository analysis request.

{context}
"""


class LLMError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    # Strip optional markdown code fence
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)```\s*$", text)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"Model returned invalid JSON: {e}", status_code=502) from e
    if not isinstance(obj, dict):
        raise LLMError("Model JSON must be an object", status_code=502)
    return obj


def summarize_repo_with_llm(
    context_text: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    key = api_key or os.environ.get("NEBIUS_API_KEY")
    if not key:
        raise LLMError(
            "NEBIUS_API_KEY is not set. Export your Nebius Token Factory API key.",
            status_code=500,
        )

    client = OpenAI(
        base_url=base_url or os.environ.get("NEBIUS_BASE_URL") or DEFAULT_BASE_URL,
        api_key=key,
    )
    model_id = model or os.environ.get("NEBIUS_MODEL") or DEFAULT_MODEL

    user_content = USER_TEMPLATE.format(context=context_text)

    try:
        completion = client.chat.completions.create(
            model=model_id,
            temperature=0.2,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
        )
    except RateLimitError as e:
        raise LLMError(f"LLM rate limited: {e}", status_code=429) from e
    except APIError as e:
        raise LLMError(f"LLM API error: {e}", status_code=502) from e

    choice = completion.choices[0] if completion.choices else None
    raw = (choice.message.content if choice and choice.message else None) or ""
    data = _extract_json_object(raw)

    summary = data.get("summary")
    technologies = data.get("technologies")
    structure = data.get("structure")

    if not isinstance(summary, str) or not summary.strip():
        raise LLMError("Model output missing valid 'summary'", status_code=502)
    if not isinstance(technologies, list) or not all(isinstance(x, str) for x in technologies):
        raise LLMError("Model output missing valid 'technologies' array", status_code=502)
    if not isinstance(structure, str) or not structure.strip():
        raise LLMError("Model output missing valid 'structure'", status_code=502)

    return {
        "summary": summary.strip(),
        "technologies": [t.strip() for t in technologies if t and str(t).strip()],
        "structure": structure.strip(),
    }
