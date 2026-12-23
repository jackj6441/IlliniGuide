#!/usr/bin/env bash
# Check a single-process deployment through its public URL.
#
#   bash scripts/smoke_serverless.sh https://<id>.lambda-url.<region>.on.aws
#
# A crashed function behind a streaming URL still returns HTTP 200 with an
# error as the body, so every check looks at the content.
set -uo pipefail
BASE="${1:?usage: $0 <base url>}"; BASE="${BASE%/}"
failed=0
check() {  # name expected-text curl-arguments...
    local name=$1 expected=$2; shift 2
    local body; body=$(curl -s --max-time 30 "$@")
    if [[ "$body" == *"$expected"* ]]; then echo "ok    $name"
    else echo "FAIL  $name: ${body:0:200}"; failed=1; fi
}
ask() { check "$1" "$2" -X POST "$BASE/api/chat/stream" -H 'content-type: application/json' -d "{\"message\": \"$3\"}"; }

check "page" '<div id="root">' "$BASE/"
check "deep link" '<div id="root">' "$BASE/compare"
check "readiness" '"status":"ready"' "$BASE/ready"
check "security headers" "frame-ancestors 'none'" -D - -o /dev/null "$BASE/"
check "metrics are not public" '<div id="root">' "$BASE/metrics"
check "metadata" '"course_count":366' "$BASE/api/meta"
ask "prerequisites" "**ECE 391**" "I took ECE 220. Can I take ECE 391?"
ask "stream ends properly" "[DONE]" "Which is harder, ECE 391 or CS 341?"
ask "semantic search" "CS 426" "classes about compilers"
ask "no invented answers" "I can't answer that" "What is the capital of France?"
exit $failed
