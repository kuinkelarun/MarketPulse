"""
LLMRouter
─────────
Supports four LLM providers, selected via LLM_PROVIDER env var:
  anthropic   — Anthropic Claude (direct API key)
  openai      — OpenAI GPT (direct API key)
  bedrock     — Anthropic Claude via AWS Bedrock (IAM credentials)
  azure_openai — OpenAI model via Azure OpenAI deployment (Azure API key)

Every call returns an LLMResponse dataclass with content, token counts, and
the model that was actually used — so the tracer and cost calculator can record it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import anthropic
import boto3
from openai import AzureOpenAI, OpenAI

from config import (
    ANTHROPIC_API_KEY,
    AWS_REGION,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    BEDROCK_ANTHROPIC_VERSION,
    BEDROCK_MODEL_ID,
    CLAUDE_MODEL,
    ENABLE_FALLBACK,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)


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
        self._provider = LLM_PROVIDER
        self._enable_fallback = ENABLE_FALLBACK

        self._anthropic = None
        self._openai = None
        self._bedrock_runtime = None
        self._azure_openai = None

        if self._provider == "anthropic":
            self._anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            if self._enable_fallback and OPENAI_API_KEY:
                self._openai = OpenAI(api_key=OPENAI_API_KEY)
        elif self._provider == "openai":
            self._openai = OpenAI(api_key=OPENAI_API_KEY)
        elif self._provider == "bedrock":
            self._bedrock_runtime = boto3.client("bedrock-runtime", region_name=AWS_REGION)
            if self._enable_fallback and OPENAI_API_KEY:
                self._openai = OpenAI(api_key=OPENAI_API_KEY)
        elif self._provider == "azure_openai":
            self._azure_openai = AzureOpenAI(
                api_key=AZURE_OPENAI_API_KEY,
                azure_endpoint=AZURE_OPENAI_ENDPOINT,
                api_version=AZURE_OPENAI_API_VERSION,
            )
            # Initialise standard OpenAI client only when fallback is enabled
            if self._enable_fallback and OPENAI_API_KEY:
                self._openai = OpenAI(api_key=OPENAI_API_KEY)
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self._provider}'. "
                "Use one of: anthropic, openai, bedrock, azure_openai."
            )

    # ── Public method ──────────────────────────────────────

    def invoke(
        self,
        user: str,
        system: str = "You are a professional financial market intelligence analyst.",
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """
        Calls the configured provider and applies fallback when enabled.
        """
        if self._provider == "anthropic":
            try:
                return self._call_claude(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as primary_err:
                if not self._enable_fallback:
                    raise
                if self._openai is None:
                    raise RuntimeError(
                        "Anthropic failed and OpenAI fallback is not available. "
                        "Set OPENAI_API_KEY to enable fallback or disable ENABLE_FALLBACK."
                    ) from primary_err
                print(f"[LLMRouter] Anthropic failed ({primary_err}). Falling back to OpenAI.")
                resp = self._call_openai(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return LLMResponse(
                    content=resp.content,
                    model_used=resp.model_used,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    fallback_triggered=True,
                )

        if self._provider == "bedrock":
            try:
                return self._call_bedrock(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as primary_err:
                if not self._enable_fallback:
                    raise
                if self._openai is None:
                    raise RuntimeError(
                        "Bedrock failed and OpenAI fallback is not available. "
                        "Set OPENAI_API_KEY to enable fallback or disable ENABLE_FALLBACK."
                    ) from primary_err
                print(f"[LLMRouter] Bedrock failed ({primary_err}). Falling back to OpenAI.")
                resp = self._call_openai(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return LLMResponse(
                    content=resp.content,
                    model_used=resp.model_used,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    fallback_triggered=True,
                )

        if self._provider == "azure_openai":
            try:
                return self._call_azure_openai(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as primary_err:
                if not self._enable_fallback:
                    raise
                if self._openai is None:
                    raise RuntimeError(
                        "Azure OpenAI failed and OpenAI fallback is not available. "
                        "Set OPENAI_API_KEY to enable fallback."
                    ) from primary_err
                print(f"[LLMRouter] Azure OpenAI failed ({primary_err}). Falling back to OpenAI.")
                resp = self._call_openai(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return LLMResponse(
                    content=resp.content,
                    model_used=resp.model_used,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    fallback_triggered=True,
                )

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
        if self._anthropic is None:
            raise RuntimeError("Anthropic client is not initialized.")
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
        if self._openai is None:
            raise RuntimeError("OpenAI client is not initialized.")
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
            fallback_triggered=False,
        )

    def _call_azure_openai(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> LLMResponse:
        if self._azure_openai is None:
            raise RuntimeError("Azure OpenAI client is not initialized.")
        completion = self._azure_openai.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        choice = completion.choices[0].message
        usage  = completion.usage
        return LLMResponse(
            content=choice.content or "",
            model_used=f"azure_openai:{AZURE_OPENAI_DEPLOYMENT}",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            fallback_triggered=False,
        )

    def _call_bedrock(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> LLMResponse:
        if self._bedrock_runtime is None:
            raise RuntimeError("Bedrock runtime client is not initialized.")

        payload = {
            "anthropic_version": BEDROCK_ANTHROPIC_VERSION,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }

        response = self._bedrock_runtime.invoke_model(
            modelId=BEDROCK_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )
        raw = response.get("body")
        body = json.loads(raw.read()) if raw else {}

        text_parts: list[str] = []
        for item in body.get("content", []):
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        content = "\n".join(part for part in text_parts if part).strip()

        usage = body.get("usage", {}) or {}
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)

        return LLMResponse(
            content=content,
            model_used=BEDROCK_MODEL_ID,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            fallback_triggered=False,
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
        import re

        resp = self.invoke(user=user, system=system, max_tokens=max_tokens)

        text = resp.content.strip()
        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        parsed = json.loads(text)
        return parsed, resp
