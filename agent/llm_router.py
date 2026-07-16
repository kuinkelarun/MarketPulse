"""
LLMRouter
─────────
Primary:  Anthropic Claude (claude-sonnet-4-6)
Fallback: OpenAI GPT-4o-mini (triggered on any Anthropic API error)

Every call returns a LLMResponse dataclass that includes the text content,
token counts, and which model was actually used — so the tracer can record it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import anthropic
from openai import OpenAI

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, OPENAI_API_KEY, OPENAI_MODEL


@dataclass
class LLMResponse:
    content: str
    model_used: str
    input_tokens: int
    output_tokens: int
    fallback_triggered: bool


class LLMRouter:
    """
    Drop-in LLM caller. Tries Claude first; falls back to OpenAI on failure.

    Usage
    ─────
    router = LLMRouter()
    resp = router.invoke(system="You are a financial analyst.", user="Analyse AAPL...")
    print(resp.content)
    print(resp.model_used)       # "claude-sonnet-4-6" or "gpt-4o-mini"
    print(resp.input_tokens)
    print(resp.fallback_triggered)
    """

    def __init__(self) -> None:
        self._anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._openai = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

    # ── Public method ──────────────────────────────────────

    def invoke(
        self,
        user: str,
        system: str = "You are a professional financial market intelligence analyst.",
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        try:
            return self._call_claude(
                system=system,
                user=user,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as claude_err:
            if self._openai is None:
                print(f"[LLMRouter] Claude failed ({claude_err}). No OpenAI key configured — cannot fall back.")
                raise
            print(f"[LLMRouter] Claude failed ({claude_err}). Falling back to OpenAI.")
            return self._call_openai(
                system=system,
                user=user,
                max_tokens=max_tokens,
                temperature=temperature,
            )

    # ── Private callers ────────────────────────────────────

    def _call_claude(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> LLMResponse:
        message = self._anthropic.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        content = message.content[0].text
        return LLMResponse(
            content=content,
            model_used=CLAUDE_MODEL,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            fallback_triggered=False,
        )

    def _call_openai(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> LLMResponse:
        completion = self._openai.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        choice  = completion.choices[0].message
        usage   = completion.usage
        return LLMResponse(
            content=choice.content or "",
            model_used=OPENAI_MODEL,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            fallback_triggered=True,
        )

    # ── Structured JSON output ─────────────────────────────

    def invoke_json(
        self,
        user: str,
        system: str = "You are a professional financial market intelligence analyst.",
        max_tokens: int = 1024,
    ) -> tuple[dict, LLMResponse]:
        """
        Like invoke(), but parses the response as JSON.
        Returns (parsed_dict, raw_LLMResponse).
        Raises ValueError if JSON cannot be parsed after stripping fences.
        """
        import json
        import re

        resp = self.invoke(user=user, system=system, max_tokens=max_tokens)

        text = resp.content.strip()
        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        parsed = json.loads(text)
        return parsed, resp
