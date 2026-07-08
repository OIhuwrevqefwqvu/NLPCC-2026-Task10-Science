"""DeepSeek / OpenAI-compatible LLM client."""

from __future__ import annotations

import json
import os
from typing import Optional

from openai import OpenAI

from .labels import DEFAULT_NEGATIVE
from .prompt import (
    SYSTEM_PROMPT_RECORD,
    SYSTEM_PROMPT_SENTENCE,
    extract_json_labels,
    parse_single_label,
)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-pro"


class LLMClassifier:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        dry_run: bool = False,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.dry_run = dry_run
        self._client: Optional[OpenAI] = None

        if not dry_run:
            key = (
                api_key
                or os.environ.get("DEEPSEEK_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )
            if not key:
                raise ValueError("DEEPSEEK_API_KEY not set")
            url = base_url or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
            self._client = OpenAI(api_key=key, base_url=url)
            print(f"[llm] ready base_url={url} model={model}")
        else:
            print("[llm] dry-run mode")

    def _chat(self, system: str, user: str, max_tokens: int | None = None) -> str:
        if self.dry_run:
            return "YES"

        assert self._client is not None
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            extra_body={"thinking": {"type": "disabled"}},
        )
        msg = resp.choices[0].message
        content = msg.content or getattr(msg, "reasoning_content", None) or ""
        print(f"[llm] raw={content[:120]!r}...")
        return content

    def chat(self, system: str, user: str, max_tokens: int = 32) -> str:
        """General chat for cascade yes/no and reflection."""
        return self._chat(system, user, max_tokens=max_tokens)

    def classify_record(self, user_prompt: str, num_sentences: int) -> list[str]:
        raw = self._chat(SYSTEM_PROMPT_RECORD, user_prompt)
        if self.dry_run:
            return ["Supported"] * num_sentences
        try:
            return extract_json_labels(raw, num_sentences)
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"[llm] JSON parse failed: {exc}; fallback all {DEFAULT_NEGATIVE}")
            return [DEFAULT_NEGATIVE] * num_sentences

    def classify_sentence(self, user_prompt: str) -> str:
        raw = self._chat(SYSTEM_PROMPT_SENTENCE, user_prompt, max_tokens=32)
        if self.dry_run:
            return "Supported"
        return parse_single_label(raw)
