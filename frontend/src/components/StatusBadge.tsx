import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Clock,
  PauseCircle,
  RefreshCw,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import type { NodeStatus } from '../types';

const LABEL_MAP: Record<NodeStatus, string> = {
  queued: 'Queued',
  running: 'Running',
  retrying: 'Retrying',
  succeeded: 'Succeeded',
  failed: 'Failed',
  degraded: 'Degraded',
  interrupted: 'Interrupted',
  abstained: 'Abstained',
  rejected: 'Rejected',
};

export function StatusBadge({ status }: { status: NodeStatus }) {
  const Icon = (() => {
    switch (status) {
      case 'running':
        return RefreshCw;
      case 'retrying':
        return AlertTriangle;
      case 'succeeded':
        return CheckCircle2;
      case 'failed':
        return XCircle;
      case 'degraded':
        return ShieldAlert;
      case 'interrupted':
        return PauseCircle;
      case 'abstained':
        return Ban;
      case 'rejected':
        return ShieldAlert;
      default:
        return Clock;
    }
  })();

  return (
    <span className={`status-badge status-${status}`}>
      <Icon size={12} aria-hidden="true" />
      <span>{LABEL_MAP[status] ?? status}</span>
    </span>
  );
}
