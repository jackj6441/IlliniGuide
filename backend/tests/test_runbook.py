"""An alert without a page in the runbook is noise, and so is a page for no alert."""
import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
RULES = [ROOT / "infra/k8s-vllm/base/alerts.yml", ROOT / "infra/prometheus/slo.yml"]


def test_every_alert_links_to_its_own_section() -> None:
    text = "\n".join(p.read_text() for p in RULES)
    alerts = re.findall(r"- alert: (\w+)", text)
    links = re.findall(r'runbook: "docs/runbook\.md#(\w+)"', text)
    sections = re.findall(r"^## (\w+)$", (ROOT / "docs/runbook.md").read_text(), re.M)
    assert len(alerts) >= 7
    assert links == [a.lower() for a in alerts]
    assert sorted(sections) == sorted(alerts)


def test_the_objective_is_a_bucket_of_the_histogram() -> None:
    from app.observability.metrics import LLM_BUCKETS, observe_agent_turn, render_metrics

    observe_agent_turn(calls=2, outcome="accepted", duration_s=3)
    assert 15 in LLM_BUCKETS
    used = set(re.findall(r'le="([\d.]+)"', RULES[1].read_text()))
    assert used == {"15.0"}
    assert re.search(r'agent_turn_seconds_bucket\{le="15\.0",outcome="accepted"\}', render_metrics().decode())
