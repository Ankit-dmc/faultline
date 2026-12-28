"""Pure presentation helpers shared by the UI and its tests."""
from html import escape


def pipeline_html(run: dict) -> str:
    statuses = run.get('node_statuses', {})
    steps = [('baseline', 'Local investigator')] if run.get('architecture') == 'single_agent' else [
        ('planner', 'Planner'), ('metrics_worker', 'Metrics'), ('logs_worker', 'Logs'),
        ('traces_worker', 'Traces'), ('aggregate', 'Evidence checks'), ('judge', 'Judge')]
    items = []
    for key, label in steps:
        status = statuses.get(key, statuses.get(key.replace('_worker', ''), 'queued'))
        if key == 'baseline':
            status = run.get('status', status)
        items.append(f'<li><strong>{escape(label)}</strong><span>{escape(str(status))}</span></li>')
    return '<ol class="pipeline" aria-label="Execution steps">' + ''.join(items) + '</ol>'


def history_rows(runs: list[dict]) -> list[dict]:
    return [{'Run': r['run_id'], 'Case': r['case_id'],
             'Mode': 'Demo' if r.get('is_fixture') else 'Local AI',
             'Status': r['status'], 'Seconds': round(r.get('wall_time_ms', 0) / 1000, 1),
             'First hypothesis': next(iter((r.get('verdict') or {}).get('ranked_services', [])), '—')}
            for r in runs]
