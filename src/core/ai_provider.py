from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from config.settings import PROJECT_ROOT

# Load local .env if present (never committed / never hardcoded)
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class AIProviderConfig:
    model_name: str = "gemini-2.5-flash"
    api_key_env: str = "GEMINI_API_KEY"


class GeminiProvider:
    """Configurable Gemini API interface reading credentials from environment/secrets only."""

    def __init__(self, config: AIProviderConfig | None = None, api_key: str | None = None) -> None:
        self.config = config or AIProviderConfig()
        self._override_key = api_key

    def resolve_api_key(self) -> str | None:
        if self._override_key and self._override_key.strip():
            return self._override_key.strip()
        return (
            os.environ.get(self.config.api_key_env)
            or os.environ.get("GOOGLE_API_KEY")
            or None
        )

    def is_configured(self) -> bool:
        return bool(self.resolve_api_key())

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
        temperature: float = 0.2,
    ) -> str:
        """Call Gemini API using google-genai SDK."""
        api_key = self.resolve_api_key()
        if not api_key:
            raise RuntimeError(
                f"Gemini API key not configured. Set `{self.config.api_key_env}` in your "
                "environment or local `.env` file (or paste in session settings)."
            )

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        contents: list[Any] = [prompt]
        if image_bytes is not None:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        resp = client.models.generate_content(
            model=self.config.model_name,
            contents=contents,
            config=cfg,
        )
        return (resp.text or "").strip()
