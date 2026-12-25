"""LLM provider factory and abstractions."""

from __future__ import annotations

from faultline.config import Settings
from faultline.providers.base import LLMProvider
from faultline.providers.fixture_provider import FixtureProvider
from faultline.providers.gemini_provider import GeminiProvider


def build_provider(
    settings: Settings,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Instantiate the configured provider, refusing silent fallback if Gemini requested without key."""
    chosen = (provider_override or settings.provider).lower()
    if chosen == "fixture":
        return FixtureProvider()
    if chosen == "gemini":
        api_key = settings.effective_gemini_api_key
        if not api_key:
            raise RuntimeError(
                "Gemini provider selected, but neither GEMINI_API_KEY nor GOOGLE_API_KEY is set."
            )
        return GeminiProvider(
            api_key=api_key,
            model_id=model_override or settings.gemini_model,
            temperature=settings.gemini_temperature,
        )
    raise ValueError(f"Unknown provider {chosen!r}; expected 'fixture' or 'gemini'")
