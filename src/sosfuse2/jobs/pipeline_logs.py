"""Read the state and service logs of a queue: the last error code of a process and its cache and split events."""

import json
import math
import os
import re
import sys
from pathlib import Path

from ..foundation.host_limits import ksplit_fallback_warning


def log_code(log):
    """The last E_ code in the final 32 KiB of a log, or None."""
    try:
        with log.open('rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 32768))
            codes = re.findall(r'\bE_[A-Z][A-Z0-9_]*\b', f.read().decode('utf-8', errors='replace'))
        if codes:
            return codes[-1]
    except OSError:
        pass
    return None


def failure_reason(log, code):
    return log_code(log) or ('E_CHILD_SIGNAL' if code < 0 else 'E_CHILD_EXIT')


_PROFILE_CONTEXT = frozenset(('event', 'id', 'phase', 'utc', 'timestamp_ns', 'monotonic_ns', 'pid'))


def _finite_float(text):
    """The queue summary is strict JSON. Reject non-finite numbers, including overflow such as 1e999."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('non-finite log value')
    return value


def _log_events(path):
    """Read a mixed text and JSON log. Keep usable events on either side of a damaged line."""
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            try:
                event = json.loads(line, parse_constant=_finite_float, parse_float=_finite_float)
            except (ValueError, RecursionError):
                continue
            if isinstance(event, dict) and isinstance(event.get('id'), str):
                yield event


def _record_event(row, event):
    phase = event.get('phase')
    if phase in ('column_cache', 'attach_cache'):
        result = event.get('result')
        if isinstance(result, str) and result in row[phase]:
            row[phase][result] += 1
    elif phase == 'profile':
        row['profile'].append({k: v for k, v in event.items() if k not in _PROFILE_CONTEXT})
    elif phase == 'ksplit':
        row['ksplit'] = event.get('decision')
    elif phase == 'KSPLIT_FALLBACK':
        row.setdefault('ksplit_fallback', []).append(event)
        print(ksplit_fallback_warning(event, row['id']), file=sys.stderr, flush=True)


def record_events(a, rows, logs):
    """Collect state and service events in log order. Return the attach-cache and column-cache totals."""
    by_id = {row['id']: row for row in rows}
    attach = ('hit', 'miss', 'unused', 'disabled')
    column = ('hit', 'miss', 'invalid', 'disabled')
    for row in rows:
        row.update(
            column_cache=dict.fromkeys(column, 0), attach_cache=dict.fromkeys(attach, 0), profile=[], ksplit=None
        )
        row.pop('ksplit_fallback', None)
    paths = [Path(row['log']) for row in rows]
    if a.persistent:
        paths.append(logs / 'GPU_SERVICE.log')
    for path in paths:
        if path.is_file():
            for event in _log_events(path):
                row = by_id.get(event['id'])
                if row is not None:
                    _record_event(row, event)
    return (
        {k: sum(row['attach_cache'][k] for row in rows) for k in attach},
        {k: sum(row['column_cache'][k] for row in rows) for k in column},
    )
