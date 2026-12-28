"""Browser-free UI checks. No model inference or local HTTP requests."""
from pathlib import Path
import httpx
import pytest
from faultline.ui.presentation import pipeline_html


def test_pipeline_escapes_status_and_uses_single_node():
    html = pipeline_html({'architecture': 'single_agent', 'status': '<script>bad</script>'})
    assert html.count('<li>') == 1
    assert '<script>' not in html
    assert 'Local investigator' in html


@pytest.fixture
def fake_api(monkeypatch):
    calls = []
    run = {'run_id': 'run-local', 'case_id': 're2-ob-0009', 'status': 'abstained',
           'architecture': 'single_agent', 'provider': 'ollama', 'model_id': 'qwen2.5:1.5b',
           'is_fixture': False, 'wall_time_ms': 1000, 'node_statuses': {'baseline': 'succeeded'},
           'verdict': {'ranked_services': [], 'provisional_services': ['checkoutservice'],
                       'abstention_reason': 'Causal attribution is unresolved.', 'next_check': 'Compare dependency spans.', 'rationale': 'Latency increased.',
                       'verified_evidence_ids': ['ev-1'], 'uncertainties': []},
           'evidence': [{'evidence_id': 'ev-1', 'tool_name': 'get_metric', 'result': {'before': 1, 'after': 3}}],
           'usage': {'llm_calls': 1}, 'events': []}
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, path):
            data = {'/api/health': {'ollama_configured': True, 'ollama_model': 'qwen2.5:1.5b'},
                    '/api/cases': {'cases': [{'case_id': 're2-ob-0009'}]},
                    '/api/runs?limit=40': {'runs': [run]}}[path]
            return httpx.Response(200, json=data)
        def post(self, path, json):
            calls.append((path, json))
            return httpx.Response(200, json=run)
    monkeypatch.setattr(httpx, 'Client', Client)
    return calls


def test_form_runs_once_and_displays_citations(fake_api):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'streamlit_app.py')).run()
    assert not app.exception
    assert not fake_api
    next(b for b in app.button if b.label == 'Investigate with local AI').click().run()
    assert not app.exception
    assert len(fake_api) == 1
    assert fake_api[0][1]['provider'] == 'ollama'
    assert fake_api[0][1]['architecture'] == 'single_agent'
    assert any(e.label == 'ev-1 · get_metric' for e in app.expander)
    app.run()
    assert len(fake_api) == 1


def test_history_and_demo_navigation_do_not_infer(fake_api):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'streamlit_app.py')).run()
    app.radio[0].set_value('Run history').run()
    assert not app.exception
    assert any(x.label == 'Inspect a saved run' for x in app.selectbox)
    app.radio[0].set_value('Recovery lab').run()
    assert not app.exception
    assert any(b.label == 'Run recovery demo' for b in app.button)
    assert not fake_api


def test_history_shows_unconfirmed_leads_without_inference(fake_api):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'streamlit_app.py')).run()
    app.radio[0].set_value('Run history').run()
    assert not app.exception
    assert any(h.value == 'Unconfirmed leads' for h in app.subheader)
    assert any('Causal attribution is unresolved.' in w.value for w in app.warning)
    assert any('Compare dependency spans.' in m.value for m in app.markdown)
    assert not fake_api
