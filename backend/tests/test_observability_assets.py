import json
import re
from pathlib import Path

from prometheus_client import generate_latest

from app.observability.metrics import REGISTRY
from router.main import Metrics


REPO_ROOT = Path(__file__).parents[2]


def test_prometheus_config_scrapes_backend_and_vllm() -> None:
    config = (REPO_ROOT / "infra/prometheus/prometheus.yml").read_text()

    assert "job_name: illiniguideserve-backend" in config
    assert "job_name: vllm" in config
    assert "metrics_path: /metrics" in config
    assert "host.docker.internal:8001" in config
    assert "host.docker.internal:8000" in config


def test_grafana_dashboard_contains_application_and_vllm_panels() -> None:
    dashboard_path = REPO_ROOT / "infra/grafana/dashboards/illiniguideserve.json"
    dashboard = json.loads(dashboard_path.read_text())
    titles = {panel["title"] for panel in dashboard["panels"]}

    assert dashboard["uid"] == "illiniguideserve-serving"
    assert "HTTP request rate" in titles
    assert "HTTP p95 latency" in titles
    assert "Streaming TTFT p95" in titles
    assert "vLLM waiting requests" in titles
    assert "vLLM KV-cache usage" in titles


# Names in vLLM 0.19.1 (vllm/v1/metrics/loggers.py).
VLLM_METRICS = {
    "vllm:num_requests_waiting", "vllm:num_requests_running", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
    "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
    *(f"vllm:request_{part}_time_seconds_{kind}" for part in ("queue", "prefill", "decode") for kind in ("sum", "count")),
}
OLD_VLLM_METRICS = {"vllm:gpu_cache_usage_perc"}  # kept in an `or` for older servers


def test_every_metric_on_the_dashboard_exists() -> None:
    dashboard = json.loads((REPO_ROOT / "infra/grafana/dashboards/illiniguideserve.json").read_text())
    used = {name for panel in dashboard["panels"] for target in panel["targets"]
            for name in re.findall(r"\b(?:vllm:|router_|illiniguideserve_)\w+", target["expr"])}
    ours = (generate_latest(REGISTRY) + generate_latest(Metrics().registry)).decode()
    # Labelled metrics have no samples yet, but always a TYPE line.
    names = {base + suffix for base in re.findall(r"^# TYPE (\w+)", ours, re.M) for suffix in ("", "_bucket", "_sum", "_count")}
    assert used - names - VLLM_METRICS - OLD_VLLM_METRICS == set()


def test_ratios_from_vllm_are_shown_as_percent_of_one() -> None:
    dashboard = json.loads((REPO_ROOT / "infra/grafana/dashboards/illiniguideserve.json").read_text())
    kv = next(p for p in dashboard["panels"] if p["title"] == "vLLM KV-cache usage")
    assert kv["fieldConfig"]["defaults"]["unit"] == "percentunit"
