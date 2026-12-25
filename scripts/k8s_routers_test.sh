#!/usr/bin/env bash
# Two router pods in kind, with SIMULATED engines and the app's real LLM client:
# how many calls fail when one router is killed, and during a rolling update?
#
#   KUBECONFIG=... bash scripts/k8s_routers_test.sh OUT_DIR
#
# Same cluster and images as scripts/k8s_vllm_test.sh. Takes about 5 minutes.
set -euo pipefail
OUT=$1; mkdir -p "$OUT"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SECONDS_OF_LOAD="${SECONDS_OF_LOAD:-150}"; KILL_AT="${KILL_AT:-30}"; UPDATE_AT="${UPDATE_AT:-75}"
case "$(kubectl config current-context)" in kind-*) ;; *) echo "refusing: not a kind cluster" >&2; exit 3 ;; esac
k() { kubectl -n vllm "$@"; }

kubectl apply -k "$REPO/infra/k8s-vllm/two-routers-sim" > /dev/null
k patch scaledobject vllm --type=merge -p '{"spec":{"minReplicaCount":2,"maxReplicaCount":2}}' > /dev/null
k wait --for=jsonpath='{.status.readyReplicas}'=2 deploy/vllm --timeout=180s > /dev/null
k wait --for=jsonpath='{.status.readyReplicas}'=2 deploy/vllm-router --timeout=180s > /dev/null
k delete pod load --ignore-not-found > /dev/null
k run load --image=illiniguide-router:local --restart=Never --command -- \
  python -m scripts.router_entry_drill --routers vllm-router-pods:9000 --seconds "$SECONDS_OF_LOAD" --rate 4 > /dev/null
k wait --for=condition=ready pod/load --timeout=60s > /dev/null

requests() {  # answered requests and requests in flight, one line per router pod
  for pod in $(k get pod -l app=vllm-router --field-selector=status.phase=Running -o jsonpath='{.items[*].metadata.name}'); do
    echo "$pod $(k get --raw "/api/v1/namespaces/vllm/pods/$pod:9000/proxy/metrics" | awk '/^router_requests_total\{/ {n += $2} /^router_inflight\{/ {i += $2} END {print n + 0, i + 0}')"
  done
}
sleep "$KILL_AT"
requests | tee "$OUT/before.txt"
victim=$(head -1 "$OUT/before.txt" | cut -d' ' -f1)
# SIGKILL from the node. Deleting the pod is no crash, even with --force: the router
# still gets a SIGTERM and a moment to finish its requests.
node=$(k get pod "$victim" -o jsonpath='{.spec.nodeName}')
container=$(docker exec "$node" crictl ps -q --name router --label "io.kubernetes.pod.name=$victim")
pid=$(docker exec "$node" crictl inspect -o go-template --template '{{.info.pid}}' "$container")
echo "$KILL_AT s: kill -9 $victim (answered, in flight: $(requests | grep "$victim" | cut -d' ' -f2-))" | tee "$OUT/events.txt"
docker exec "$node" kill -9 "$pid"
sleep $((UPDATE_AT - KILL_AT))
restarts=$(k get pod "$victim" -o jsonpath='{.status.containerStatuses[0].restartCount}')
echo "restarts of the killed router: $restarts" | tee -a "$OUT/events.txt"
echo "$UPDATE_AT s: rolling update" | tee -a "$OUT/events.txt"
start=$SECONDS
k rollout restart deploy/vllm-router > /dev/null
k rollout status deploy/vllm-router --timeout=180s > /dev/null
echo "the update took $((SECONDS - start)) s" | tee -a "$OUT/events.txt"
for _ in $(seq 100); do
  case "$(k get pod load -o jsonpath='{.status.phase}')" in Succeeded|Failed) break ;; esac
  sleep 3
done
requests | tee "$OUT/after.txt"
k logs load | tee "$OUT/load.csv"

python3 - "$OUT" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])
calls, failed = map(int, re.search(r"calls=(\d+) failed=(\d+)", (out / "load.csv").read_text()).groups())
before, after = ([int(line.split()[1]) for line in (out / name).read_text().splitlines()] for name in ("before.txt", "after.txt"))
checks = {
    "the router was killed": "killed router: 1" in (out / "events.txt").read_text(),
    f"no call failed ({failed} of {calls})": calls > 0 and failed == 0,
    f"both routers were used before ({before})": len(before) == 2 and min(before) > 0,
    f"both new routers are used after the update ({after})": len(after) >= 2 and min(after) > 0,
}
for name, ok in checks.items():
    print("ok   " if ok else "FAIL ", name)
sys.exit(not all(checks.values()))
PY
