"""Privacy-preserving in-process monitoring: stats only, never user images."""
from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

_HISTORY=deque(maxlen=100)


def record_prediction(latency_ms: float, mean_brightness: float, mean_chroma: float) -> dict:
    """Append per-request technical metrics and optional rolling brightness drift flag."""
    _HISTORY.append(float(mean_brightness))
    window = list(_HISTORY)[-50:]
    drift = None
    baseline=Path(os.getenv('REFERENCE_STATS_PATH','reports/data/train_reference_stats.json'))
    if len(window)>=50 and baseline.is_file():
        try:
            ref=json.loads(baseline.read_text(encoding='utf-8'))
            mu, sigma=float(ref['mean_brightness']),float(ref['std_image_means'])
            # Standard error approximation, heuristic threshold (documented limitation).
            drift = abs(sum(window)/len(window)-mu)>3.0*max(sigma,0.01)/(len(window)**0.5)
        except (OSError,ValueError,KeyError,TypeError):
            drift=None
    event={'timestamp_utc':datetime.now(timezone.utc).isoformat(),
           'latency_ms':round(float(latency_ms),3),
           'brightness_mean':round(float(mean_brightness),4),
           'chroma_mean':round(float(mean_chroma),4),
           'rolling_brightness_drift_alert':drift}
    output=Path(os.getenv('MONITOR_LOG','reports/monitoring/predictions.jsonl'))
    try:
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('a',encoding='utf-8') as f:
            f.write(json.dumps(event)+'\n')
    except OSError:
        # Monitoring failure must never break customer inference.
        pass
    return event
