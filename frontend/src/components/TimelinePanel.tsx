import type { RunEvent } from '../types';
import { StatusBadge } from './StatusBadge';

export function TimelinePanel({ events }: { events: RunEvent[] }) {
  return (
    <section className="panel" aria-label="Execution event timeline">
      <div className="panel-header">
        <h2 className="panel-title">Execution Timeline</h2>
        <span className="pill mono">{events.length} events</span>
      </div>
      <div className="panel-body scrollable-region">
        {events.length === 0 ? (
          <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '0.82rem' }}>
            Start an investigation to stream LangGraph execution events, retries, and tool calls.
          </p>
        ) : (
          <ol className="timeline-list">
            {events.map((ev) => (
              <li key={`${ev.run_id}-${ev.seq}`} className="timeline-item">
                <div className="timeline-meta">
                  <span className="mono">#{ev.seq}</span>
                  <span className="mono">+{ev.monotonic_ms.toFixed(0)}ms</span>
                  <span className="pill mono">{ev.node}</span>
                  <span className="mono">
                    r{ev.round_num}·a{ev.attempt}
                  </span>
                  {ev.status && <StatusBadge status={ev.status} />}
                </div>
                <div>{ev.message}</div>
              </li>
            ))}
          </ol>
        )}
      </div>
    </section>
  );
}
