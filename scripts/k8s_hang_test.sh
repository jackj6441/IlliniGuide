#!/usr/bin/env bash
# A hung engine whose /health still says 200, in kind, with SIMULATED engines:
# does the router take it out, does the alert fire, and does the pod restart?
#
#   KUBECONFIG=... bash scripts/k8s_hang_test.sh OUT_DIR
#
# Same cluster and images as scripts/k8s_vllm_test.sh. The client gives up after
# 30 s, like the application. One line per 3 seconds goes to OUT_DIR/timeline.csv.
set -euo pipefail
OUT=$1; mkdir -p "$OUT"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RATE="${RATE:-1}"; HANG_AT="${HANG_AT:-20}"; DURATION="${DURATION:-240}"
case "$(kubectl config current-context)" in kind-*) ;; *) echo "refusing: not a kind cluster" >&2; exit 3 ;; esac
k() { kubectl -n vllm "$@"; }
proxy() { k get --raw "/api/v1/namespaces/vllm/services/$1/proxy/$2"; }

kubectl apply -k "$REPO/infra/k8s-vllm/sim" > /dev/null
k patch scaledobject vllm --type=merge -p '{"spec":{"minReplicaCount":2,"maxReplicaCount":2}}' > /dev/null
k wait --for=condition=available deploy/vllm-router deploy/prometheus --timeout=180s > /dev/null
k wait --for=jsonpath='{.status.readyReplicas}'=2 deploy/vllm --timeout=180s > /dev/null
k delete job load --ignore-not-found > /dev/null
k create job load --image=illiniguide-router:local --dry-run=client -o yaml -- \
  python -m scripts.vllm_bench --base-url http://vllm-router:9000 --label k8s-hang --request-rate "$RATE" \
  --duration "$DURATION" --ramp 0 --shared-prefix-words 1500 --input-words 300 --output-tokens 100 \
  --timeout 30 --output-dir /tmp/out > "$OUT/job.yaml"
k apply -f "$OUT/job.yaml" > /dev/null
start=$SECONDS; hung=""
echo "seconds,up,ready_pods,restarts_of_the_hung_pod,alert" > "$OUT/timeline.csv"
while [ $((SECONDS - start)) -lt $((DURATION + 10)) ]; do
  t=$((SECONDS - start))
  if [ -z "$hung" ] && [ "$t" -ge "$HANG_AT" ]; then
    hung=$(k get pod -l app=vllm -o jsonpath='{.items[0].metadata.name}')
    k exec "$hung" -- python3 -c 'import urllib.request as r; r.urlopen("http://localhost:8000/sim/hang", b"")'
    echo "# $t s: $hung hangs" | tee -a "$OUT/timeline.csv"
  fi
  up=$(proxy vllm-router:9000 health | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["up"]))' || echo "?")
  alert=$(proxy prometheus:9090 api/v1/alerts | python3 -c 'import json,sys; print(" ".join(sorted({a["labels"]["alertname"]+":"+a["state"] for a in json.load(sys.stdin)["data"]["alerts"]})))' || echo "?")
  echo "$t,$up,$(k get deploy vllm -o jsonpath='{.status.readyReplicas}'),$([ -n "$hung" ] && k get pod "$hung" -o jsonpath='{.status.containerStatuses[0].restartCount}'),$alert" | tee -a "$OUT/timeline.csv"
  sleep 3
done
k wait --for=condition=complete job/load --timeout=90s > /dev/null || true
k logs job/load > "$OUT/load.log"
proxy vllm-router:9000 metrics | grep -E "^router_[a-z_]+total" > "$OUT/router_metrics.txt"
k describe pod "$hung" | sed -n '/^Events:/,$p' > "$OUT/pod_events.txt"
cat "$OUT/load.log" "$OUT/router_metrics.txt" "$OUT/pod_events.txt"

# The claims this test exists for. The alert is not one of them: the pod of an
# earlier run may keep it firing for 10 minutes.
python3 - "$OUT" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])
rows, hung_at = [], None
for line in (out / "timeline.csv").read_text().splitlines()[1:]:
    if line.startswith("#"):
        hung_at = int(line.split()[1])
    else:
        t, up, _, restarts, _ = line.split(",", 4)
        rows.append((int(t), up, restarts))
load = re.search(r"ok=(\d+) err=(\d+)", (out / "load.log").read_text())
after = [r for r in rows if hung_at is not None and r[0] > hung_at]
removed = next((t - hung_at for t, up, _ in after if up == "1"), None)
restarted = next((t - hung_at for t, _, n in after if n.isdigit() and int(n) > 0), None)
early = [t for t, up, n in after if removed is not None and t - hung_at > removed and up == "2" and n == "0"]
checks = {
    f"the router stopped using it within 40 s ({removed} s)": removed is not None and removed <= 40,
    f"the pod was restarted within 200 s ({restarted} s)": restarted is not None and restarted <= 200,
    f"it got no traffic back while it still hung ({early or None})": not early,
    "both replicas are used again at the end": bool(after) and after[-1][1] == "2",
    f"at most 5 requests failed ({load and load[2]} of {load and int(load[1]) + int(load[2])})": bool(load) and int(load[1]) > 0 and int(load[2]) <= 5,
}
for name, ok in checks.items():
    print("ok   " if ok else "FAIL ", name)
sys.exit(not all(checks.values()))
PY
