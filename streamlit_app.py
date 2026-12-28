"""FaultLine's local incident workspace. Run with streamlit run streamlit_app.py."""
from html import escape
from pathlib import Path

import json

import httpx
import streamlit as st
import streamlit.components.v1 as components

from faultline.ui.investigation_graph import investigation_graph_html

from faultline.ui.presentation import history_rows, pipeline_html

ROOT = Path(__file__).resolve().parent
API = 'http://127.0.0.1:8000'
st.set_page_config(page_title='FaultLine | Incident workspace', page_icon='⌁', layout='wide')
st.markdown('<style>' + (ROOT / 'streamlit_assets/style.css').read_text() + '</style>', unsafe_allow_html=True)


def request(path, *, payload=None):
    with httpx.Client(base_url=API, timeout=110 if payload is not None else 10, trust_env=False) as client:
        response = client.get(path) if payload is None else client.post(path, json=payload)
        if response.is_error:
            try:
                detail = response.json().get('detail', response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(str(detail))
        return response.json()


def run_action(path, payload):
    try:
        with st.spinner('Reading telemetry and preparing the result. You can leave this tab open.'):
            st.session_state.result = request(path, payload=payload)
    except httpx.TimeoutException:
        st.warning('The response timed out. The run may still finish. Check run history before starting another.')
    except (httpx.HTTPError, RuntimeError) as exc:
        st.error(f'Investigation could not complete. {exc}')


def render_result(run):
    verdict = run.get('verdict') or {}
    label = 'Fixture demonstration' if run.get('is_fixture') else 'Local AI investigation'
    st.markdown(f'<div class="result-heading"><h2>{escape(label)}</h2><span class="status-pill">{escape(run["status"])}</span></div>', unsafe_allow_html=True)
    st.caption(f'{run["case_id"]} · {run["run_id"]} · {run.get("model_id", "")}')
    stats = st.columns(3)
    stats[0].metric('Elapsed', f'{run.get("wall_time_ms", 0) / 1000:.1f} s')
    stats[1].metric('Evidence records', len(run.get('evidence', [])))
    stats[2].metric('Model calls', run.get('usage', {}).get('llm_calls', 0))
    st.markdown(pipeline_html(run), unsafe_allow_html=True)
    graph, diagnosis, evidence, timeline = st.tabs(['Investigation graph', 'Diagnosis', 'Evidence', 'Execution'])
    with graph:
        components.html(investigation_graph_html(run), height=740, scrolling=True, tab_index=0)
    with diagnosis:
        if run.get('is_fixture'):
            st.info('This is a deterministic pipeline demonstration. It does not measure AI accuracy.')
        ranked = verdict.get('ranked_services', [])
        for i, service in enumerate(ranked):
            st.markdown(f'<div class="hypothesis"><small>Hypothesis {i+1}</small><strong>{escape(service)}</strong></div>', unsafe_allow_html=True)
        if not ranked:
            st.info('No conclusive service ranking. Review the explanation and evidence below.')
        if verdict.get('provisional_services'):
            st.subheader('Unconfirmed leads')
            st.write(', '.join(verdict['provisional_services']))
            st.caption('Model-proposed leads mentioned in cited records. These are not accepted root causes.')
        if verdict.get('abstention_reason'):
            st.warning('Why it abstained: ' + verdict['abstention_reason'])
        if verdict.get('next_check'):
            st.subheader('Suggested next check')
            st.write(verdict['next_check'])
            st.caption('Suggestion only; no additional tools or model calls have been run.')
        st.subheader('Explanation')
        if not run.get('is_fixture'):
            st.caption('Compare this saved report with the cited records. Matching citation IDs does not establish a causal explanation.')
        st.write(verdict.get('rationale') or 'No explanation was returned.')
        if run.get('error_details'):
            st.error(run['error_details'])
        citations = verdict.get('verified_evidence_ids', [])
        if citations:
            st.subheader('Cited records')
            st.caption('IDs match recorded tool outputs. This does not establish that every model claim is correct.')
            by_id = {e['evidence_id']: e for e in run.get('evidence', [])}
            for eid in dict.fromkeys(citations):
                if eid in by_id:
                    rec = by_id[eid]
                    with st.expander(f'{eid} · {rec["tool_name"]}'):
                        st.json(rec.get('result', {}))
        for uncertainty in verdict.get('uncertainties', []):
            st.warning(uncertainty)
        if run.get('reused_nodes'):
            st.success('Reused checkpoint steps — ' + ', '.join(run['reused_nodes']))
        if run.get('status') == 'interrupted' and run.get('checkpoint_available'):
            if st.button('Resume saved checkpoint', key='resume'):
                run_action(f'/api/runs/{run["run_id"]}/resume?wait=true', {})
                st.rerun()
    with evidence:
        st.caption('Full records remain available here. Local AI receives bounded summaries to limit memory and CPU use.')
        for rec in run.get('evidence', []):
            with st.expander(f'{rec["evidence_id"]} · {rec["tool_name"]}'):
                st.json({'arguments': rec.get('args', {}), 'result': rec.get('result'), 'numeric_facts': rec.get('numeric_facts')})
    with timeline:
        rows = [{'Event': e['seq'], 'Step': e['node'], 'Status': e.get('status'),
                 'Message': e['message']} for e in run.get('events', [])]
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button('Download run JSON', data=json.dumps(run, indent=2),
                           file_name=f'{run["run_id"]}.json', mime='application/json')


with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark"></span>FaultLine</div>', unsafe_allow_html=True)
    st.caption('Microservice incident investigation')
    st.divider()
    page = st.radio('Workspace', ['Investigate', 'Run history', 'Recovery lab'], label_visibility='collapsed')
    st.divider()
    st.markdown('**Runs on your machine**')
    st.caption('One local model call at a time. Two CPU threads. No GPU. Model unloaded after use.')
    st.caption('No paid API. Local inference still uses electricity and can warm your computer.')
    st.button('Refresh connection')

try:
    health = request('/api/health')
except (httpx.HTTPError, RuntimeError) as exc:
    st.title('Connect your incident workspace')
    st.error('The local FaultLine API is unavailable.')
    st.code('.venv/bin/uvicorn faultline.api.app:app --app-dir backend --host 127.0.0.1 --port 8000')
    st.caption(str(exc))
    st.stop()

if page == 'Run history':
    st.markdown('<div class="page-head"><h1>Run history</h1><p>Revisit diagnoses, inspect evidence, and compare outcomes.</p></div>', unsafe_allow_html=True)
    try:
        runs = request('/api/runs?limit=40')['runs']
    except (httpx.HTTPError, RuntimeError) as exc:
        st.error(str(exc)); st.stop()
    if not runs:
        st.info('No investigations yet. Start one from Investigate.')
    else:
        st.dataframe(history_rows(runs), hide_index=True, width="stretch")
        ids = [r['run_id'] for r in runs]
        selected = st.selectbox('Inspect a saved run', ids)
        comparison = st.multiselect('Compare up to two runs', ids, max_selections=2)
        if len(comparison) == 2:
            picked = [r for r in runs if r['run_id'] in comparison]
            if len({(r['case_id'], r['provider'], r['model_id']) for r in picked}) > 1:
                st.warning('These runs differ in case or model. Their outcomes are not a controlled comparison.')
            st.dataframe(history_rows(picked), hide_index=True, width="stretch")
        render_result(next(r for r in runs if r['run_id'] == selected))
else:
    demo = page == 'Recovery lab'
    title = 'Recovery lab' if demo else 'Incident workspace'
    subtitle = 'Explore retries and saved checkpoints with a lightweight fixture.' if demo else 'Investigate one incident. Follow every claim back to its evidence.'
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)
    if demo:
        st.info('Fixture mode simulates agent responses. No local model is loaded.')
    elif not health.get('ollama_configured'):
        st.warning('The configured local model is unavailable. Start Ollama and install the model before running.')
    try:
        cases = request('/api/cases')['cases']
    except (httpx.HTTPError, RuntimeError) as exc:
        st.error(str(exc)); st.stop()
    if not cases:
        st.info('Export the blind dataset before starting an investigation.'); st.stop()
    with st.form('investigation', clear_on_submit=False):
        left, right = st.columns([2, 1])
        ids = [c['case_id'] for c in cases]
        case_id = left.selectbox('Incident case', ids, index=ids.index('re2-ob-0009') if 're2-ob-0009' in ids else 0)
        right.markdown('**Mode**')
        right.write('Offline recovery demo' if demo else health.get('ollama_model', 'Local AI'))
        if demo:
            mode = st.selectbox('Failure injection', ['none', 'transient_error', 'permanent_failure', 'invalid_output', 'interruption'])
            target = st.selectbox('Target worker', ['metrics', 'logs', 'traces'])
            recovery = st.checkbox('Enable recovery', value=True)
            pause = st.checkbox('Pause before judge')
        else:
            st.caption('Single investigator · sampled generation · bounded evidence summaries. Results may vary and may abstain.')
        submitted = st.form_submit_button('Run recovery demo' if demo else 'Investigate with local AI',
                                         type='primary', disabled=not demo and not health.get('ollama_configured'))
    if submitted:
        st.session_state.pop('result', None)
        payload = {'case_id': case_id, 'provider': 'fixture' if demo else 'ollama',
                   'architecture': 'multi_agent' if demo else 'single_agent'}
        if demo:
            payload.update(failure_injection={'mode': mode, 'target_node': target if mode != 'none' else None,
                                              'recovery_enabled': recovery, 'max_attempts': 2},
                           interrupt_before=['judge'] if pause else [])
        run_action('/api/runs?wait=true', payload)
    result = st.session_state.get('result')
    if result and bool(result.get('is_fixture')) == demo:
        render_result(result)
    else:
        st.markdown('<div class="empty-state"><h3>Your evidence trail starts here</h3><p>Select a case and run an investigation. The result will include the model’s explanation, cited telemetry records, and execution history.</p></div>', unsafe_allow_html=True)
