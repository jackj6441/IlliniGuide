#!/usr/bin/env bash
# Check a running deployment through its public URL. Exits non-zero on failure.
#
#   ./scripts/smoke_test.sh http://127.0.0.1:8080
#
# Works with any LLM backend: it checks facts, citations and stream framing,
# not wording.
set -euo pipefail

BASE_URL="${1:?usage: smoke_test.sh BASE_URL}"
failures=0

check() { # name, expected substring, actual
  if [[ "$3" == *"$2"* ]]; then
    echo "ok    $1"
  else
    echo "FAIL  $1: expected '$2' in: ${3:0:300}"
    failures=$((failures + 1))
  fi
}

post() { # path, json
  curl -sS --max-time 60 -H 'Content-Type: application/json' -d "$2" "$BASE_URL$1"
}

check "page loads" '<div id="root">' "$(curl -sS --max-time 10 "$BASE_URL/")"
check "corpus loaded" '"catalog_term":"' "$(curl -sS --max-time 10 "$BASE_URL/api/meta")"

stream=$(post /api/chat/stream '{"message":"Can I take ECE 391?","completed_courses":["ECE 220"]}')
check "stream has content" '"type": "content"' "$stream"
check "stream cites the course" '"course_id": "ECE 391"' "$stream"
check "stream is complete" 'data: [DONE]' "$stream"
check "unknown course is refused" "find ECE 999" "$(post /api/chat '{"message":"What is ECE 999?"}' | tr -d '*')"
check "compare works" '"average_gpa"' "$(post /api/compare '{"course_ids":["ECE 408","CS 433"]}')"
check "recommend works" '"course_id":"' "$(post /api/recommend '{"target_direction":"security"}')"
check "metrics are not public" '<div id="root">' "$(curl -sS --max-time 10 "$BASE_URL/metrics")"
check "security headers" 'ontent-' "$(curl -sSI --max-time 10 "$BASE_URL/" | grep -i '^content-security-policy')"

echo
[[ $failures -eq 0 ]] && echo "All checks passed." || { echo "$failures check(s) failed."; exit 1; }
