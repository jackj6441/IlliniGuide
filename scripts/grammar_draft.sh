#!/usr/bin/env bash
# Is it faster when the grammar drafts the tokens that it has already decided?
#
#   VENV=... bash scripts/grammar_draft.sh OUT_DIR NAME=FILE [NAME=FILE ...]
#
#   async       vLLM's default: asynchronous scheduling, n-gram drafts
#   sync        without asynchronous scheduling, which the plugin needs
#   grammar     sync, and the plugin kernels/ig_grammar_draft
#   sync_fixed, grammar_fixed   the same two, and JSON without free whitespace: after
#               a value the grammar then knows the next characters, too
# K=N sets the length of a draft, LIMIT the requests of a group. ROUNDS repeats everything with new servers.
set -uo pipefail
mkdir -p "$1"; OUT=$(realpath "$1"); shift
VENV="${VENV:?a virtualenv with vLLM 0.35}" MODEL="${MODEL:-Qwen/Qwen3-14B-AWQ}" K="${K:-8}"
cd "$(dirname "$0")/.." || exit 1
curl -sf localhost:8000/health > /dev/null && { echo "port 8000 is in use" >&2; exit 3; }
"$VENV/bin/pip" install -q --no-deps --no-build-isolation ./kernels || exit 1
groups=(); for item in "$@"; do groups+=(--group "$item"); done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True IG_FUSED_OPS=0
server=""
stop() { [ -n "$server" ] && kill -- "-$server" 2>/dev/null; for _ in $(seq 40); do kill -0 -- "-$server" 2>/dev/null || break; sleep 1; done; server=""; }
trap stop EXIT
for round in ${ROUNDS:-1 2}; do for variant in ${VARIANTS:-async sync grammar sync_fixed grammar_fixed}; do
  flags=() draft=0
  [ "$variant" = async ] || flags+=(--no-async-scheduling)
  case $variant in grammar*) draft=1 ;; esac
  case $variant in *_fixed) flags+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}') ;; esac
  log="$OUT/server_${variant}_$round.log"
  IG_GRAMMAR_DRAFT=$draft setsid "$VENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 12288 --max-num-seqs 32 \
    --kv-cache-memory 5304287232 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
    --speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":$K,\"prompt_lookup_min\":2,\"prompt_lookup_max\":5}" "${flags[@]}" > "$log" 2>&1 < /dev/null &
  server=$!
  for _ in $(seq 300); do curl -sf localhost:8000/health > /dev/null && break; kill -0 $server 2>/dev/null || break; sleep 2; done
  echo "== $variant $round"; grep -o "ig_grammar_draft: .*" "$log" | sort | uniq -c
  if curl -sf localhost:8000/health > /dev/null; then
    "$VENV/bin/python" kernels/bench_grammar_draft.py http://localhost:8000 "$OUT/${variant}_$round.json" "${groups[@]}" --limit "${LIMIT:-40}" --repeats "${REPEATS:-1}" || grep -E "Error|error" "$log" | tail -n 5
  else grep -E "Error" "$log" | tail -n 5; fi
  stop
done; done
echo "grammar draft finished"
