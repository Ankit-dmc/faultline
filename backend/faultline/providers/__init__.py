"""LLM provider factory and abstractions."""

from __future__ import annotations

from faultline.config import Settings
from faultline.providers.base import LLMProvider
from faultline.providers.fixture_provider import FixtureProvider
from faultline.providers.ollama_provider import OllamaProvider


def build_provider(
    settings: Settings,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Instantiate the configured provider, without silent fallback."""
    chosen = (provider_override or settings.provider).lower()
    if chosen == "fixture":
        return FixtureProvider()
    if chosen == "ollama":
        return OllamaProvider(model_id=model_override or settings.ollama_model)
    raise ValueError(f"Unknown provider {chosen!r}; expected fixture or ollama")
