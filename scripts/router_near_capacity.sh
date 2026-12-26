#!/usr/bin/env bash
# The measurement announced in artifacts/router/two_replicas_prediction.md.
#
#   bash scripts/router_near_capacity.sh TRACE OUT_DIR
set -uo pipefail
TRACE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); cd "$(dirname "$0")" || exit 1
for seed in 0 1 2 3; do
  order="least_loaded prefix"; [ $((seed % 2)) = 0 ] || order="prefix least_loaded"
  # shellcheck disable=SC2086
  REPLAY_ARGS="--session-rate 0.55 --duration 240 --ramp 40 --repeats 2 --seed $seed" bash router_matrix.sh "$TRACE" "$OUT/seed$seed" $order
done
echo "near capacity finished"
