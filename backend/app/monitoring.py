"""Privacy-preserving in-process monitoring: stats only, never user images.

Two outputs share the same per-request statistics:
- a JSONL audit log (``MONITOR_LOG``), kept for offline analysis;
- Prometheus metrics, scraped from ``GET /metrics`` and shown in Grafana.
"""
from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

_HISTORY = deque(maxlen=100)

# Module-level metrics: registered once per process in the default registry.
HTTP_REQUESTS = Counter(
    'colorizer_http_requests_total', 'HTTP requests handled by the API',
    ['method', 'route', 'status'])
HTTP_DURATION = Histogram(
    'colorizer_http_request_duration_seconds', 'End-to-end HTTP handling time',
    ['route'], buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
PREDICTIONS = Counter(
    'colorizer_predictions_total', 'Successful colorizations', ['model_version', 'latent'])
INFERENCE_LATENCY = Histogram(
    'colorizer_inference_latency_ms', 'ONNX Runtime call only, in milliseconds',
    buckets=(1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000))
MODEL_READY = Gauge('colorizer_model_ready', '1 when the primary ONNX model is loaded')
LATENT_READY = Gauge('colorizer_latent_model_ready', '1 when the optional CVAE is loaded')
INPUT_BRIGHTNESS = Gauge(
    'colorizer_input_brightness_mean', 'Mean normalized lightness of the last input, in [0, 1]')
OUTPUT_CHROMA = Gauge(
    'colorizer_output_chroma_mean', 'Mean predicted ab magnitude of the last output')
ROLLING_BRIGHTNESS = Gauge(
    'colorizer_rolling_brightness_mean', 'Mean input lightness over the last 50 requests')
DRIFT_ALERT = Gauge(
    'colorizer_brightness_drift_alert',
    '1 = drift, 0 = no drift, -1 = unknown (fewer than 50 requests or no reference stats)')
DRIFT_ALERT.set(-1)


def record_prediction(latency_ms: float, mean_brightness: float, mean_chroma: float) -> dict:
    """Append per-request technical metrics and optional rolling brightness drift flag."""
    _HISTORY.append(float(mean_brightness))
    window = list(_HISTORY)[-50:]
    drift = None
    baseline = Path(os.getenv('REFERENCE_STATS_PATH', 'reports/data/train_reference_stats.json'))
    if len(window) >= 50 and baseline.is_file():
        try:
            ref = json.loads(baseline.read_text(encoding='utf-8'))
            mu, sigma = float(ref['mean_brightness']), float(ref['std_image_means'])
            # Standard error approximation, heuristic threshold (documented limitation).
            drift = abs(sum(window) / len(window) - mu) > 3.0 * max(sigma, 0.01) / (len(window) ** 0.5)
        except (OSError, ValueError, KeyError, TypeError):
            drift = None
    INFERENCE_LATENCY.observe(float(latency_ms))
    INPUT_BRIGHTNESS.set(float(mean_brightness))
    OUTPUT_CHROMA.set(float(mean_chroma))
    ROLLING_BRIGHTNESS.set(sum(window) / len(window))
    DRIFT_ALERT.set(-1 if drift is None else int(drift))
    event = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
             'latency_ms': round(float(latency_ms), 3),
             'brightness_mean': round(float(mean_brightness), 4),
             'chroma_mean': round(float(mean_chroma), 4),
             'rolling_brightness_drift_alert': drift}
    output = Path(os.getenv('MONITOR_LOG', 'reports/monitoring/predictions.jsonl'))
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('a', encoding='utf-8') as f:
            f.write(json.dumps(event) + '\n')
    except OSError:
        # Monitoring failure must never break customer inference.
        pass
    return event
