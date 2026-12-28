"""Tests for OllamaProvider configuration guards, structured output, and token/cost accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from faultline.config import Settings
from faultline.providers import build_provider
from faultline.providers.ollama_provider import OllamaProvider
from faultline.schemas import BlindCaseSummary, PlannerOutput, WorkerDirective


def test_paid_provider_is_rejected():
    with pytest.raises(ValueError):
        build_provider(Settings(), provider_override="gemini")


async def test_ollama_provider_structured_output_and_usage(monkeypatch) -> None:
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

    import httpx
    async def fake_post(self, url, json):
        assert url == "http://127.0.0.1:11434/api/chat"
        assert json["keep_alive"] == 0
        assert json["options"]["num_thread"] == 2
        assert json["options"]["num_gpu"] == 0
        assert json["options"]["temperature"] > 0
        assert "seed" not in json["options"]
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "message": {"content": fake_plan.model_dump_json()},
            "prompt_eval_count": 400, "eval_count": 120,
        })
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    plan, usage = await OllamaProvider().generate_planner(summary)
    assert plan.metrics_plan.enabled
    assert usage.total_tokens == 520
    assert usage.estimated_cost_usd == 0


@pytest.mark.parametrize('model', ['qwen:cloud', 'model-cloud', 'vendor/model'])
def test_cloud_models_are_disabled(model):
    with pytest.raises(ValueError, match='Cloud'):
        OllamaProvider(model_id=model)


async def test_oversized_evidence_is_rejected_before_network():
    with pytest.raises(ValueError, match='input limit'):
        await OllamaProvider()._invoke_structured(PlannerOutput, '', 'x' * 12001)


def test_local_evidence_preserves_metric_comparisons_without_raw_series():
    from faultline.providers.ollama_provider import _local_evidence_payload
    from types import SimpleNamespace
    record = SimpleNamespace(evidence_id='ev-1', tool_name='get_metric', ok=True,
        numeric_facts={'ratio_mean': 0.99}, result={'name': 'redis_diskio',
        'series': [[1, 999]] * 10000, 'before_inject': {'mean': 100}, 'after_inject': {'mean': 99}})
    row = _local_evidence_payload([record])[0]
    assert row['evidence_id'] == 'ev-1'
    assert row['observation']['before_inject'] == {'mean': 100}
    assert row['observation']['after_inject'] == {'mean': 99}
    assert row['observation']['ratio_mean'] == 0.99
    assert 'series' not in row['observation']


def test_local_evidence_keeps_trace_pairs_and_empty_modality():
    from faultline.providers.ollama_provider import _local_evidence_payload
    from types import SimpleNamespace
    rows = [{'service': 'checkout', 'operation': 'PlaceOrder', 'before': {'p90_ms': 5}, 'after': {'p90_ms': 50}}]
    records = [SimpleNamespace(evidence_id='trace', tool_name='trace_summary', ok=True,
        result={'rows': rows, 'n_operations': 1}),
        SimpleNamespace(evidence_id='errors', tool_name='rank_anomalies', ok=True,
        result={'modality': 'trace_errors', 'ranked': [], 'n_series': 0})]
    payload = _local_evidence_payload(records)
    assert payload[0]['observation']['rows'] == rows
    assert payload[1]['observation'] == {'modality': 'trace_errors', 'ranked': [], 'n_series': 0}


async def test_local_output_without_citations_abstains(synthetic_blind_env):
    from faultline.agents.baseline import run_single_agent_baseline
    from faultline.providers.fixture_provider import FixtureProvider
    from faultline.schemas import JudgeLLMOutput, UsageStats
    class UncitedLocal(FixtureProvider):
        provider_name = 'ollama'
        async def generate_baseline(self, summary, evidence_records):
            return JudgeLLMOutput(decision='accept', ranked_services=[summary.candidate_services[0]], rationale='A possible cause'), UsageStats()
    provider = UncitedLocal()
    provider.provider_name = 'ollama'
    result = await run_single_agent_baseline(synthetic_blind_env['case_dir'], provider, synthetic_blind_env['settings'])
    assert result.status == 'abstained'
    assert result.verdict.ranked_services == []


def test_comparison_text_preserves_direction_and_citation():
    from faultline.providers.ollama_provider import _local_evidence_text
    from types import SimpleNamespace
    rec = SimpleNamespace(evidence_id='ev-trace', tool_name='trace_summary', ok=True,
        result={'rows': [{'service': 'caller', 'operation': 'callee/Convert',
                         'before': {'p90_ms': 10, 'requests': 100, 'errors': 0},
                         'after': {'p90_ms': 25, 'requests': 90, 'errors': 0}}]})
    text = _local_evidence_text([rec])
    assert '[ev-trace]' in text
    assert 'p90 before=10 ms, after=25 ms, ratio=2.5' in text
    assert 'errors before=0/100 requests, after=0/90 requests' in text


@pytest.mark.parametrize('bad_citation', [False, True])
async def test_abstention_preserves_only_cited_local_leads(synthetic_blind_env, bad_citation):
    from faultline.agents.baseline import run_single_agent_baseline
    from faultline.providers.fixture_provider import FixtureProvider
    from faultline.schemas import JudgeLLMOutput, UsageStats
    class LocalAbstention(FixtureProvider):
        async def generate_baseline(self, summary, evidence_records):
            rec = next(e for e in evidence_records if e.tool_name == 'trace_summary' and e.ok)
            return JudgeLLMOutput(decision='abstain', ranked_services=['checkoutservice', 'invented-service'],
                cited_evidence_ids=['missing'] if bad_citation else [rec.evidence_id],
                rationale='Checkout latency increased, but causality remains unresolved.',
                abstention_reason='Cannot distinguish caller delay from a dependency fault.',
                next_check='Compare checkout client spans with corresponding dependency server spans.'), UsageStats()
    provider = LocalAbstention()
    provider.provider_name = 'ollama'
    result = await run_single_agent_baseline(synthetic_blind_env['case_dir'], provider, synthetic_blind_env['settings'])
    assert result.status == 'abstained'
    assert result.verdict.ranked_services == []
    assert result.verdict.provisional_services == ([] if bad_citation else ['checkoutservice'])
    assert result.verdict.abstention_reason
    assert result.verdict.next_check


@pytest.mark.parametrize('before,after,expected', [
    (10, 25, 'INCREASED (slower; +150.0%)'),
    (25, 10, 'DECREASED (faster; -60.0%)'),
    (0.2, 0.2, 'UNCHANGED'),
    (0, 10, 'INCREASED (slower; percentage unavailable)'),
    (None, 10, 'comparison unavailable'),
    (float('nan'), 10, 'comparison unavailable'),
])
def test_latency_direction_is_computed_not_guessed(before, after, expected):
    from faultline.providers.ollama_provider import _comparison_label
    assert _comparison_label(before, after, latency=True) == expected


def test_measurements_precede_screening_and_scores_are_not_latency():
    from faultline.providers.ollama_provider import _local_evidence_text
    records = [SimpleNamespace(evidence_id='screen', tool_name='rank_anomalies', ok=True,
        result={'modality': 'metrics', 'ranked': [{'name': 'redis_diskio', 'score': 25859.402}]}),
        SimpleNamespace(evidence_id='measurement', tool_name='get_metric', ok=True,
        numeric_facts={'ratio_mean': 2.2264}, result={'name': 'checkoutservice_latency',
        'before_inject': {'mean': 0.2186}, 'after_inject': {'mean': 0.4867}})]
    text = _local_evidence_text(records)
    assert text.index('[measurement]') < text.index('[screen]')
    assert 'INCREASED (slower; +122.6%)' in text
    assert '25859.402' not in text
    assert 'screening order' in text
    assert 'not measurements of latency' in text


def test_observation_report_uses_source_measurements_and_rejects_unknown_ids():
    from faultline.providers.ollama_provider import LocalDiagnosis, _observation_catalog, _render_diagnosis
    rec = SimpleNamespace(evidence_id='ev-1', tool_name='get_metric', ok=True,
        numeric_facts={}, referenced_services=['checkoutservice'],
        result={'name': 'checkoutservice_latency', 'before_inject': {'mean': 10}, 'after_inject': {'mean': 25}})
    catalog = _observation_catalog([rec])
    choice = LocalDiagnosis(supporting_observations=['obs-1'], counter_observations=[],
        ranked_services=['checkoutservice'], mechanism='undetermined', decision='abstain',
        limitation='impact_not_origin', next_check='compare_client_server_spans')
    result = _render_diagnosis(choice, catalog)
    assert 'mean before=10, after=25' in result.rationale
    assert 'INCREASED (slower; +150.0%)' in result.rationale
    assert result.cited_evidence_ids == ['ev-1']
    assert result.decision == 'abstain'
    assert result.next_check
    choice.supporting_observations = ['invented']
    with pytest.raises(ValueError, match='Unknown observation'):
        _render_diagnosis(choice, catalog)


def test_diagnosis_contract_cannot_write_measurements_or_freeform_explanation():
    from faultline.providers.ollama_provider import LocalDiagnosis
    fields = LocalDiagnosis.model_json_schema()['properties']
    assert 'rationale' not in fields
    assert 'supporting_observations' in fields
    assert 'mechanism' in fields


def test_counterevidence_renders_both_sources_and_rejects_arbitrary_observation():
    from faultline.providers.ollama_provider import LocalDiagnosis, _render_diagnosis
    catalog = {
        'obs-1': {'evidence_id': 'ev-1', 'statement': '[ev-1] latency INCREASED',
                  'service': 'checkoutservice', 'operation': 'shop.CurrencyService/Convert', 'before_ms': 10, 'after_ms': 30},
        'obs-2': {'evidence_id': 'ev-2', 'statement': '[ev-2] server latency UNCHANGED',
                  'service': 'currencyservice', 'operation': 'grpc.shop.CurrencyService/Convert', 'before_ms': 0.2, 'after_ms': 0.2}}
    choice = LocalDiagnosis(supporting_observations=['obs-1'], counter_observations=['contrast-1'],
        ranked_services=[], mechanism='call_path_delay', decision='abstain',
        limitation='impact_not_origin', next_check='compare_client_server_spans')
    result = _render_diagnosis(choice, catalog)
    assert 'Challenges increased execution time in currencyservice' in result.rationale
    assert '[ev-2] server latency UNCHANGED' in result.rationale
    assert result.cited_evidence_ids == ['ev-1', 'ev-2']
    assert result.ranked_services == []
    choice.counter_observations = ['obs-1']
    with pytest.raises(ValueError, match='Unknown counterevidence'):
        _render_diagnosis(choice, catalog)


async def test_baseline_constrains_observation_ids_and_renders_selected_source(monkeypatch):
    from faultline.schemas import UsageStats
    from pydantic import ValidationError
    summary = SimpleNamespace(candidate_services=['checkoutservice'])
    record = SimpleNamespace(evidence_id='ev-1', tool_name='get_metric', ok=True,
        numeric_facts={}, result={'name': 'checkoutservice_latency',
        'before_inject': {'mean': 10}, 'after_inject': {'mean': 25}})
    async def invoke(self, schema, system, prompt):
        values = dict(supporting_observations=['obs-1'], counter_observations=[],
            ranked_services=['checkoutservice'], mechanism='call_path_delay',
            limitation='none', next_check='compare_client_server_spans', decision='abstain')
        assert 'obs-1:' in prompt
        assert 'INCREASED (slower; +150.0%)' in prompt
        with pytest.raises(ValidationError):
            schema.model_validate({**values, 'supporting_observations': ['invented']})
        with pytest.raises(ValidationError):
            schema.model_validate({**values, 'ranked_services': ['invented-service']})
        with pytest.raises(ValidationError):
            schema.model_validate({**values, 'counter_observations': ['obs-1']})
        return schema.model_validate(values), UsageStats(llm_calls=1)
    monkeypatch.setattr(OllamaProvider, '_invoke_structured', invoke)
    result, usage = await OllamaProvider().generate_baseline(summary, [record])
    assert result.decision == 'abstain'
    assert result.cited_evidence_ids == ['ev-1']
    assert 'mean before=10, after=25' in result.rationale
    assert usage.llm_calls == 1


async def test_no_observations_abstains_without_model_call(monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail('Empty evidence must not start inference')
    monkeypatch.setattr(OllamaProvider, '_invoke_structured', forbidden)
    result, usage = await OllamaProvider().generate_baseline(SimpleNamespace(candidate_services=[]), [])
    assert result.decision == 'abstain'
    assert usage.llm_calls == 0


def _trace_observations(owner_after=0.2, owner_operation='grpc.shop.CurrencyService/Convert', owner_before=0.2):
    from faultline.providers.ollama_provider import _observation_catalog
    rows = [
        {'service': 'checkoutservice', 'operation': 'shop.CurrencyService/Convert',
         'before': {'p90_ms': 10}, 'after': {'p90_ms': 30}},
        {'service': 'currencyservice', 'operation': owner_operation,
         'before': {'p90_ms': owner_before}, 'after': {'p90_ms': owner_after}},
    ]
    return _observation_catalog([SimpleNamespace(evidence_id='trace', tool_name='trace_summary', ok=True,
                                                result={'rows': rows})])


def test_counterevidence_targets_operation_owner_execution_not_affected_caller():
    from faultline.providers.ollama_provider import _counterevidence_catalog
    contrasts = _counterevidence_catalog(_trace_observations())
    assert len(contrasts) == 1
    item = contrasts['contrast-1']
    assert item['target_service'] == 'currencyservice'
    assert item['mechanism'] == 'service_execution_delay'
    assert item['observation_ids'] == ['obs-1', 'obs-2']
    assert 'not paired requests' in item['statement']


@pytest.mark.parametrize('changes', [
    {'owner_after': 0.4},
    {'owner_operation': 'grpc.shop.CurrencyService/GetSupportedCurrencies'},
    {'owner_before': None},
    {'owner_after': float('nan')},
])
def test_no_counterevidence_from_worsening_unrelated_or_missing_measurements(changes):
    from faultline.providers.ollama_provider import _counterevidence_catalog
    assert not _counterevidence_catalog(_trace_observations(**changes))


def test_unsupported_counterevidence_and_self_contradictory_acceptance():
    from faultline.providers.ollama_provider import LocalDiagnosis, _render_diagnosis
    catalog = _trace_observations()
    choice = LocalDiagnosis(supporting_observations=['obs-1'], counter_observations=['obs-1'],
        ranked_services=['currencyservice'], mechanism='service_execution_delay', decision='accept',
        limitation='none', next_check='compare_client_server_spans')
    with pytest.raises(ValueError, match='Unknown counterevidence'):
        _render_diagnosis(choice, catalog)
    choice.counter_observations = ['contrast-1']
    result = _render_diagnosis(choice, catalog)
    assert result.decision == 'abstain'
    assert 'Selected counterevidence challenges' in result.abstention_reason
    assert 'Affected services' in result.rationale
    assert 'checkoutservice' in result.rationale
    assert result.cited_evidence_ids == ['trace']
