"""Operational metrics for the risk subsystem (plan Task 12).

Stdlib-only structured events: one JSON line per event on the
``medreport.risk_metrics`` logger, plus an in-process counter store tests and
the rollback drill can assert on. No metrics server is assumed; log shipping
(Prometheus/OTEL) consumes the same lines. ponytail: in-process counters reset
on restart — acceptable because the durable source is the audit log + DB.
"""
from __future__ import annotations

import json
import logging
import threading
from collections import Counter

logger = logging.getLogger("medreport.risk_metrics")

_lock = threading.Lock()
_counters: Counter = Counter()
_latencies: list[float] = []


def record(event: str, **fields) -> dict:
    payload = {"metric": event, **fields}
    with _lock:
        _counters[event] += 1
        for k, v in fields.items():
            if isinstance(v, (list, tuple)):
                for item in v:
                    _counters[f"{event}:{k}={item}"] += 1
            elif isinstance(v, (str, bool)) or v is None:
                _counters[f"{event}:{k}={v}"] += 1
        if isinstance(fields.get("latency_ms"), (int, float)):
            _latencies.append(float(fields["latency_ms"]))
    logger.info(json.dumps(payload, default=str))
    return payload


def snapshot() -> dict:
    with _lock:
        lat = sorted(_latencies)
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None
        return {"counters": dict(_counters), "latency_p95_ms": p95,
                "latency_n": len(lat)}


def reset() -> None:
    with _lock:
        _counters.clear(); _latencies.clear()
