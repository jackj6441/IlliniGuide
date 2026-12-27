#!/usr/bin/env bash
# Scaling and recovery of infra/k8s-vllm in kind, with SIMULATED engines.
#
#   KUBECONFIG=... bash scripts/k8s_vllm_test.sh OUT_DIR
#
# Needs a cluster with KEDA and the images illiniguide-router:local and
# prom/prometheus. Phases: load that needs about three replicas, one replica
# killed without warning half way, then no load until the scale-down.
# METRIC_OUTAGE=1 runs a shorter test instead: Prometheus disappears while three
# replicas run, and the autoscaler must not take any away.
set -euo pipefail
OUT=$1; mkdir -p "$OUT"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RATE="${RATE:-2}"; DURATION="${DURATION:-130}"; KILL_AT="${KILL_AT:-85}"
case "$(kubectl config current-context)" in kind-*) ;; *) echo "refusing: not a kind cluster" >&2; exit 3 ;; esac
k() { kubectl -n vllm "$@"; }

kubectl apply -k "$REPO/infra/k8s-vllm/sim" > /dev/null
k wait --for=condition=available deploy/vllm-router deploy/prometheus deploy/vllm --timeout=180s
k delete job load --ignore-not-found > /dev/null
# Start from one replica, or the scale-down of an earlier run mixes with this one.
for _ in $(seq 60); do
  [ "$(k get deploy vllm -o jsonpath='{.spec.replicas} {.status.replicas}')" = "1 1" ] && break
  sleep 3
done
if [ "${METRIC_OUTAGE:-0}" = 1 ]; then
  # KEDA must lose the metric while it wants more than the fallback's 2.
  k scale deploy/prometheus --replicas=0 > /dev/null
  k patch scaledobject vllm --type=merge -p '{"spec":{"minReplicaCount":3}}' > /dev/null
  k wait --for=jsonpath='{.status.readyReplicas}'=3 deploy/vllm --timeout=120s > /dev/null
  k patch scaledobject vllm --type=merge -p '{"spec":{"minReplicaCount":1}}' > /dev/null
  echo "seconds,ready,desired,fallback" > "$OUT/metric_outage.csv"
  for t in $(seq 0 10 90); do
    echo "$t,$(k get deploy vllm -o jsonpath='{.status.readyReplicas},{.spec.replicas}'),$(k get scaledobject vllm -o jsonpath='{.status.conditions[?(@.type=="Fallback")].status}')" | tee -a "$OUT/metric_outage.csv"
    sleep 10
  done
  k scale deploy/prometheus --replicas=1 > /dev/null
  exit 0
fi

k create job load --image=illiniguide-router:local --dry-run=client -o yaml -- \
  python -m scripts.vllm_bench --base-url http://vllm-router:9000 --label k8s-sim --request-rate "$RATE" \
  --duration "$DURATION" --ramp 0 --shared-prefix-words 1500 --input-words 300 --output-tokens 100 \
  --slo-ttft-ms 2000 --output-dir /tmp/out > "$OUT/job.yaml"
k apply -f "$OUT/job.yaml" > /dev/null

start=$SECONDS; killed=""
echo "seconds,ready,desired,inflight" > "$OUT/timeline.csv"
while :; do
  t=$((SECONDS - start))
  read -r ready desired <<< "$(k get deploy vllm -o jsonpath='{.status.readyReplicas} {.spec.replicas}')"
  inflight=$(k get --raw "/api/v1/namespaces/vllm/services/prometheus:9090/proxy/api/v1/query?query=sum(router_inflight)" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin)["data"]["result"]; print(r[0]["value"][1] if r else "")')
  echo "$t,${ready:-0},${desired:-0},$inflight" | tee -a "$OUT/timeline.csv"
  if [ "$(k get scaledobject vllm -o jsonpath='{.status.conditions[?(@.type=="Fallback")].status}')" = True ]; then
    echo "KEDA can't read its metric and uses the fallback" >&2; exit 1
  fi
  # One of several: killing the only one is an outage, which no router can hide.
  if [ -z "$killed" ] && [ "$t" -ge "$KILL_AT" ] && [ "${ready:-0}" -ge 2 ]; then
    killed=$(k get pod -l app=vllm --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
    k delete pod "$killed" --grace-period=0 --force > /dev/null 2>&1; echo "# $t s: killed $killed" | tee -a "$OUT/timeline.csv"
  fi
  [ "$t" -ge $((DURATION + 20)) ] && [ "${desired:-0}" = 1 ] && break
  [ "$t" -ge $((DURATION + 150)) ] && { echo "no scale-down" >&2; break; }
  sleep 5
done
k wait --for=condition=complete job/load --timeout=60s > /dev/null || true
k logs job/load > "$OUT/load.log"
k get --raw "/api/v1/namespaces/vllm/services/vllm-router:9000/proxy/metrics" | grep -E "^router_[a-z_]+total" > "$OUT/router_metrics.txt"
k get --raw "/api/v1/namespaces/vllm/services/prometheus:9090/proxy/api/v1/rules" | python3 -c '
import json,sys
for g in json.load(sys.stdin)["data"]["groups"]:
    for r in g["rules"]: print(r["name"], r["health"], r["state"])' > "$OUT/alerts.txt"
cat "$OUT/load.log" "$OUT/router_metrics.txt" "$OUT/alerts.txt"

# The claims this test exists for.
python3 - "$OUT" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])
lines = (out / "timeline.csv").read_text().splitlines()[1:]
rows = [[int(x) for x in line.split(",")[:3]] for line in lines if not line.startswith("#")]
killed_at = next((int(line.split()[1]) for line in lines if line.startswith("#")), None)
ok, failed = map(int, re.findall(r"ok=(\d+) err=(\d+)", (out / "load.log").read_text())[-1])
rules = (out / "alerts.txt").read_text().splitlines()
broken = [line for line in rules if " ok " not in line]
back = next((t - killed_at for t, ready, desired in rows if killed_at is not None and t > killed_at + 5 and ready >= 2), None)
checks = {
    f"scaled up to 2 or more ({max(r[1] for r in rows)})": max(r[1] for r in rows) >= 2,
    f"2 replicas again within 60 s of the kill ({back} s)": back is not None and back <= 60,
    f"scaled back to 1 ({rows[-1][2]})": rows[-1][2] == 1,
    f"only what the killed pod was streaming failed ({failed} of {ok + failed})": ok > 0 and failed <= 12,
    f"every alert rule can be evaluated ({broken or len(rules)})": bool(rules) and not broken,
}
for name, passed in checks.items():
    print("ok   " if passed else "FAIL ", name)
sys.exit(not all(checks.values()))
PY
