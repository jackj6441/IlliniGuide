#!/usr/bin/env bash
# Rollouts of a new version through infra/k8s-vllm/canary in kind, with SIMULATED
# engines: a good one passes, bad ones are stopped, one that never starts is reported.
#
#   KUBECONFIG=... bash scripts/k8s_canary_test.sh OUT_DIR
#
# Same cluster and images as scripts/k8s_vllm_test.sh. Half of the requests go to the
# new version, not 5%, or every scenario would take ten times as long. About 10 minutes.
set -euo pipefail
OUT=$1; mkdir -p "$OUT"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RATE="${RATE:-4}"
case "$(kubectl config current-context)" in kind-*) ;; *) echo "refusing: not a kind cluster" >&2; exit 3 ;; esac
k() { kubectl -n vllm "$@"; }
proxy() { k get --raw "/api/v1/namespaces/vllm/services/$1/proxy/$2"; }

kubectl apply -k "$REPO/infra/k8s-vllm/canary-sim" > /dev/null
k patch scaledobject vllm --type=merge -p '{"spec":{"minReplicaCount":2,"maxReplicaCount":2}}' > /dev/null
k set env deploy/vllm-router ROUTER_CANARY_SHARE=0.5 > /dev/null
k wait --for=condition=available deploy/vllm-router deploy/prometheus --timeout=180s > /dev/null
k wait --for=jsonpath='{.status.readyReplicas}'=2 deploy/vllm --timeout=180s > /dev/null

rollout() {  # name, seconds of load, then the settings of the new version
  local name=$1 seconds=$2; shift 2
  # The pod of the last scenario must be gone, and forgotten by DNS, which caches
  # its address for 30 s: otherwise this scenario tests the old pod.
  k scale deploy/vllm-canary --replicas=0 > /dev/null
  k delete pod -l app=vllm-canary --grace-period=0 --force > /dev/null 2>&1 || true
  sleep 35
  k set env deploy/vllm-canary SIM_STARTUP_S=2 SIM_FAIL_RATE=0 SIM_STREAM_ERROR_RATE=0 SIM_CRASH_S=0 > /dev/null
  # A second call: of a name that is given twice, kubectl keeps the first value.
  [ $# -eq 0 ] || k set env deploy/vllm-canary "$@" > /dev/null
  k scale deploy/vllm-canary --replicas=1 > /dev/null
  [ "$name" = never_ready ] || k rollout status deploy/vllm-canary --timeout=120s > /dev/null
  # The router remembers a rollback until it restarts.
  k rollout restart deploy/vllm-router > /dev/null
  k rollout status deploy/vllm-router --timeout=180s > /dev/null
  sleep 5  # the first health check of the new version
  k delete job load --ignore-not-found > /dev/null
  k create job load --image=illiniguide-router:local --dry-run=client -o yaml -- \
    python -m scripts.vllm_bench --base-url http://vllm-router:9000 --label "$name" --request-rate "$RATE" \
    --duration "$seconds" --ramp 0 --shared-prefix-words 500 --input-words 100 --output-tokens 20 \
    --timeout 30 --output-dir /tmp/out | k apply -f - > /dev/null
  # The generator exits with 1 when a request failed, and the job then starts a new pod.
  k wait --for=jsonpath='{.status.ready}'=1 job/load --timeout=60s > /dev/null
  local pod; pod=$(k get pod -l job-name=load -o jsonpath='{.items[0].metadata.name}')
  for _ in $(seq $((seconds / 3 + 40))); do
    case "$(k get pod "$pod" -o jsonpath='{.status.phase}')" in Succeeded|Failed) break ;; esac
    sleep 3
  done
  k logs "$pod" > "$OUT/$name.load.log"
  proxy vllm-router:9000 metrics | grep -E "^router_(canary|requests|retries)" > "$OUT/$name.metrics.txt"
  proxy prometheus:9090 api/v1/alerts > "$OUT/$name.alerts.json"
  # Long enough for a rollback in the first second, too short for the last scenario.
  k logs -l app=vllm-router --tail=-1 --since="$((seconds + 45))s" | grep '"canary"' > "$OUT/$name.reason.txt" || true
  k get deploy vllm-canary -o jsonpath='{.spec.template.spec.containers[0].env}' > "$OUT/$name.env.json"
  echo "$name: $(grep -hoE 'ok=[0-9]+ err=[0-9]+' "$OUT/$name.load.log" | tail -1) $(cat "$OUT/$name.reason.txt")"
}

rollout good 180
rollout fails 45 SIM_FAIL_RATE=0.3
rollout stream_errors 45 SIM_STREAM_ERROR_RATE=0.3
rollout crashes 60 SIM_CRASH_S=20
rollout never_ready 45 SIM_STARTUP_S=100000

python3 - "$OUT" <<'PY'
import json, re, sys
from pathlib import Path

out, bad = Path(sys.argv[1]), False


def check(name: str, ok: bool) -> None:
    global bad
    bad |= not ok
    print("ok   " if ok else "FAIL ", name)


def read(name: str) -> tuple[dict[str, float], int, int, set[str]]:
    values = {m[1]: float(m[2]) for m in re.finditer(r"^router_canary_(\w+) (\S+)$", (out / f"{name}.metrics.txt").read_text(), re.M)}
    ok, failed = map(int, re.findall(r"ok=(\d+) err=(\d+)", (out / f"{name}.load.log").read_text())[-1])
    alerts = json.loads((out / f"{name}.alerts.json").read_text())["data"]["alerts"]
    return values, ok, failed, {a["labels"]["alertname"] for a in alerts}


v, ok, failed, _ = read("good")
check(f"a good version passes, {failed} of {ok + failed} requests failed", v["passed"] == 1 and v["active"] == 1 and failed == 0 and ok > 0)
for name in ("fails", "stream_errors"):
    v, ok, failed, _ = read(name)
    # The reason too: a rollback for slowness once hid that these versions did not fail.
    why = (out / f"{name}.reason.txt").read_text()
    check(f"{name}: stopped, {failed} of {ok + failed} requests failed", "attempts failed" in why and v["rollbacks_total"] == 1 and v["active"] == 0 and v["passed"] == 0 and failed <= 12)
v, ok, failed, _ = read("crashes")
check(f"crashes: does not pass, {failed} of {ok + failed} requests failed, {v['missed_total']:g} answered by the old version",
      v["passed"] == 0 and (v["rollbacks_total"] == 1 or v["missed_total"] > 0) and failed <= 12)
v, ok, failed, alerts = read("never_ready")
check(f"never_ready: does not pass, {failed} of {ok + failed} requests failed, {v['missed_total']:g} answered by the old version, alert {'CanaryNotServing' in alerts}",
      v["passed"] == 0 and v["missed_total"] > 0 and failed == 0 and "CanaryNotServing" in alerts)
sys.exit(bad)
PY
