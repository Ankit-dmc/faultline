import json

from faultline.ui.investigation_graph import investigation_graph_data, investigation_graph_html


def test_groups_and_citations_do_not_invent_support():
    run = {'status': 'abstained', 'usage': {'llm_calls': 1}, 'evidence': [
        {'evidence_id': 'e1', 'tool_name': 'get_metric', 'ok': True, 'result': {'after_inject': {'mean': 3}}},
        {'evidence_id': 'e2', 'tool_name': 'trace_summary', 'ok': False, 'error': 'timeout'}],
        'verdict': {'cited_evidence_ids': ['e1', 'ghost', 'e1'], 'verified_evidence_ids': ['e1'], 'rationale': 'Uncertain'}}
    data = investigation_graph_data(run)
    nodes = {n['id']: n for n in data['nodes']}
    assert nodes['metrics']['records'][0]['citation'] == 'Citation ID matched'
    assert nodes['logs']['status'] == 'No records'
    assert nodes['traces']['tone'] == 'error'
    assert nodes['checks']['tone'] == 'error'
    assert 'ghost' in nodes['checks']['body']
    assert nodes['outcome']['status'] == 'abstained'
    assert not any(e['source'] == 'logs' for e in data['edges'])


def test_interrupted_has_no_invented_judgment():
    nodes = {n['id']: n for n in investigation_graph_data({'status': 'interrupted'})['nodes']}
    assert nodes['assessment']['status'] == 'Not recorded'
    assert nodes['checks']['status'] == 'Not recorded'
    assert nodes['outcome']['status'] == 'interrupted'


def test_html_embeds_telemetry_as_safe_data():
    hostile = '</script><script>alert(1)</script>'
    html = investigation_graph_html({'case_id': hostile, 'verdict': {'rationale': hostile}})
    assert hostile not in html
    payload = html.split('<script type="application/json" id="graph-data">')[1].split('</script>')[0]
    assert json.loads(payload)['nodes'][0]['body'].startswith(hostile)
    assert 'fetch(' not in html
    assert 'setInterval(' not in html


def test_outcome_distinguishes_leads_from_accepted_ranking():
    graph = investigation_graph_data({'status': 'abstained', 'verdict': {
        'decision': 'abstain', 'ranked_services': [], 'provisional_services': ['checkoutservice'],
        'abstention_reason': 'Origin unresolved', 'next_check': 'Compare server spans'}})
    outcome = next(n for n in graph['nodes'] if n['id'] == 'outcome')
    assert 'Ranked services: none' in outcome['body']
    assert 'Unconfirmed leads: checkoutservice' in outcome['body']
    assert 'Why abstained: Origin unresolved' in outcome['body']
    assert 'Suggested next check (not executed): Compare server spans' in outcome['body']
