import { expect, test, vi } from 'vitest';
import { subscribeRunEvents } from './api';

test('resume requests only events after the checkpoint cursor', () => {
  let url = '';
  const listeners: Record<string, (event: MessageEvent) => void> = {};
  const close = vi.fn();
  class FakeSource {
    onerror = null;
    close = close;
    constructor(value: string) { url = value; }
    addEventListener(name: string, callback: (event: MessageEvent) => void) { listeners[name] = callback; }
  }
  vi.stubGlobal('EventSource', FakeSource);
  try {
    const end = vi.fn();
    subscribeRunEvents('run-1', vi.fn(), end, vi.fn(), 42);
    expect(url).toBe('/api/runs/run-1/events?after=42');
    listeners.run_completed(new MessageEvent('run_completed', {data: JSON.stringify({event_type: 'run_completed'})}));
    expect(close).toHaveBeenCalledOnce();
    expect(end).toHaveBeenCalledOnce();
  } finally { vi.unstubAllGlobals(); }
});
