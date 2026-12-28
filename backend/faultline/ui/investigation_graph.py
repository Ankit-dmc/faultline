"""Recorded evidence flow. Rendering and node selection never invoke a model."""
import json
from pathlib import Path


def _preview(value, depth=0):
    """Bound the inspector; the existing Evidence tab retains complete outputs."""
    if depth > 5:
        return '(open Evidence tab for deeper fields)'
    if isinstance(value, dict):
        return {k: _preview(v, depth + 1) for k, v in list(value.items())[:30]}
    if isinstance(value, list):
        return [_preview(v, depth + 1) for v in value[:8]]
    if isinstance(value, str) and len(value) > 1200:
        return value[:1200] + '…'
    return value


def investigation_graph_data(run: dict) -> dict:
    verdict = run.get('verdict') or {}
    records = run.get('evidence') or []
    ids = {r['evidence_id'] for r in records}
    cited = set(verdict.get('cited_evidence_ids') or [])
    verified = set(verdict.get('verified_evidence_ids') or []) & ids
    unmatched = cited - verified
    groups = {k: [] for k in ('metrics', 'logs', 'traces', 'context')}
    for rec in records:
        tool = rec.get('tool_name', '')
        modality = (rec.get('args') or {}).get('modality', '')
        if tool in ('get_metric', 'list_metrics') or modality == 'metrics':
            group = 'metrics'
        elif tool == 'search_logs' or modality == 'logs':
            group = 'logs'
        elif tool in ('trace_summary', 'call_graph') or modality.startswith('trace'):
            group = 'traces'
        else:
            group = 'context'
        eid = rec['evidence_id']
        groups[group].append({
            'id': eid, 'tool': tool, 'ok': rec.get('ok', True),
            'citation': 'Citation ID matched' if eid in verified else 'Cited, not verified' if eid in cited else 'Not cited',
            'preview': _preview({'arguments': rec.get('args', {}), 'result': rec.get('result'),
                                 'numeric_facts': rec.get('numeric_facts', {}), 'error': rec.get('error')})})
    nodes = [{'id': 'incident', 'title': 'Incident', 'status': run.get('case_id', 'Saved run'),
              'tone': 'neutral', 'body': f"{run.get('case_id', 'Saved run')}\n{run.get('run_id', '')}\n"
              + ('Fixture demonstration. Responses are simulated.' if run.get('is_fixture') else 'Local AI investigation. Explore the saved observations and assessment.'),
              'records': [], 'x': 20, 'y': 140}]
    edges = []
    for i, (key, grouped) in enumerate(groups.items()):
        matched = sum(r['id'] in verified for r in grouped)
        failed = sum(not r['ok'] for r in grouped)
        nodes.append({'id': key, 'title': key.title(), 'status': f'{len(grouped)} records · {matched} cited' if grouped else 'No records',
                      'tone': 'error' if failed else 'cited' if matched else 'neutral',
                      'body': (f'{len(grouped)} collected records. {failed} failed. {matched} citation IDs matched.\n'
                               'Previews may omit rows or long fields. Open the Evidence tab for complete outputs.') if grouped else 'No evidence of this type was recorded. This does not prove the absence of a fault.',
                      'records': grouped, 'x': 220, 'y': 20 + i * 80})
        if grouped:
            edges.append({'source': 'incident', 'target': key, 'cited': False})
            if verdict:
                edges.append({'source': key, 'target': 'assessment', 'cited': bool(matched)})
    status = run.get('status', 'unknown')
    nodes.extend([
        {'id': 'assessment', 'title': 'Model assessment', 'status': 'Recorded explanation' if verdict.get('rationale') else 'Not recorded',
         'tone': 'neutral', 'body': (verdict.get('rationale') or 'No model explanation was recorded.') +
         '\n\nThis is the returned explanation, not the model’s internal reasoning. Local AI receives bounded evidence summaries; the graph shows collected records.',
         'records': [], 'x': 430, 'y': 140},
        {'id': 'checks', 'title': 'Citation checks', 'status': f'{len(verified)} matched · {len(unmatched)} unmatched' if verdict else 'Not recorded',
         'tone': 'error' if unmatched else 'cited' if verified else 'neutral',
         'body': f"Matched IDs: {', '.join(sorted(verified)) or 'none'}\nUnmatched or unverified IDs: {', '.join(sorted(unmatched)) or 'none'}\n\n"
         'A matched ID points to a recorded tool output. It does not verify the accuracy of the explanation or establish causality.',
         'records': [r for group in groups.values() for r in group if r['id'] in verified], 'x': 630, 'y': 140},
        {'id': 'outcome', 'title': 'Outcome', 'status': status,
         'tone': 'error' if status == 'failed' else 'uncertain' if status in ('abstained', 'degraded', 'interrupted') else 'neutral',
         'body': f"Run status: {status}\nDecision: {verdict.get('decision', 'not recorded')}\n"
         f"Ranked services: {', '.join(verdict.get('ranked_services') or []) or 'none'}\n"
         f"Unconfirmed leads: {', '.join(verdict.get('provisional_services') or []) or 'none'}\n"
         f"Why abstained: {verdict.get('abstention_reason') or 'not recorded'}\n"
         f"Suggested next check (not executed): {verdict.get('next_check') or 'none recorded'}\n\n" +
         '\n'.join(verdict.get('uncertainties') or []) + ('\n' + str(run['error_details']) if run.get('error_details') else ''),
         'records': [], 'x': 830, 'y': 140}])
    if verdict:
        edges.extend([{'source': 'assessment', 'target': 'checks', 'cited': False},
                      {'source': 'checks', 'target': 'outcome', 'cited': False}])
    return {'nodes': nodes, 'edges': edges}


def investigation_graph_html(run: dict) -> str:
    payload = json.dumps(investigation_graph_data(run), ensure_ascii=True)
    payload = payload.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return Path(__file__).with_name('investigation_graph.html').read_text().replace('__GRAPH_DATA__', payload)
