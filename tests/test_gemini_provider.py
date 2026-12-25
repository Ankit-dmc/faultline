"""Tests for GeminiProvider configuration guards, structured output, and token/cost accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from faultline.config import Settings
from faultline.providers import build_provider
from faultline.providers.gemini_provider import GeminiProvider
from faultline.schemas import BlindCaseSummary, PlannerOutput, WorkerDirective


def test_build_provider_refuses_silent_fallback_without_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = Settings(FAULTLINE_PROVIDER="gemini", GEMINI_API_KEY="", GOOGLE_API_KEY="")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        build_provider(settings)


async def test_gemini_provider_structured_output_and_usage(monkeypatch) -> None:
    summary = BlindCaseSummary(
        case_id="re2-ob-0001",
        dataset="re2-ob",
        system="Online Boutique",
        inject_time=1700000600,
        window_start=1700000000,
        window_end=1700001200,
        available_modalities=["metrics", "logs", "traces"],
        candidate_services=["frontend", "checkoutservice"],
        n_candidate_metrics=10,
    )
    fake_plan = PlannerOutput(
        incident_summary="Latency spike observed across Online Boutique window.",
        available_modalities=summary.available_modalities,
        metrics_plan=WorkerDirective(
            modality="metrics",
            enabled=True,
            focus_questions=["Inspect CPU and latency spikes"],
            suggested_tools=["rank_anomalies"],
        ),
        logs_plan=WorkerDirective(
            modality="logs",
            enabled=True,
            focus_questions=["Inspect post-inject error templates"],
            suggested_tools=["search_logs"],
        ),
        traces_plan=WorkerDirective(
            modality="traces",
            enabled=True,
            focus_questions=["Inspect upstream vs callee latencies"],
            suggested_tools=["trace_summary", "call_graph"],
        ),
    )

    class _FakeRunnable:
        async def ainvoke(self, messages):
            raw_msg = SimpleNamespace(
                usage_metadata={
                    "input_tokens": 400,
                    "output_tokens": 120,
                    "total_tokens": 520,
                }
            )
            return {"parsed": fake_plan, "parsing_error": None, "raw": raw_msg}

    class _FakeLLM:
        def with_structured_output(self, schema, method="json_schema", include_raw=True):
            return _FakeRunnable()

    prov = GeminiProvider(api_key="test-placeholder", model_id="gemini-2.5-flash")
    prov._llm = _FakeLLM()  # type: ignore[assignment]

    plan, usage = await prov.generate_planner(summary)
    assert plan.metrics_plan.enabled is True
    assert usage.is_fixture is False
    assert usage.input_tokens == 400
    assert usage.output_tokens == 120
    assert usage.estimated_cost_usd is not None and usage.estimated_cost_usd > 0
