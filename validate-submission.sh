#!/bin/bash
# Location: aldr/validate-submission.sh

set -e

BASE_URL="${ENV_BASE_URL:-http://localhost:8000}"
PASS=0
FAIL=0

echo "================================================"
echo "  ALDR OpenEnv Submission Validator"
echo "  Target: $BASE_URL"
echo "================================================"
echo ""

check() {
  local name="$1"
  local method="$2"
  local endpoint="$3"
  local body="$4"
  local expected_status="${5:-200}"

  if [ "$method" = "POST" ]; then
    status=$(curl -s -o /dev/null -w "%{http_code}" \
      -X POST "$BASE_URL$endpoint" \
      -H "Content-Type: application/json" \
      -d "$body")
  else
    status=$(curl -s -o /dev/null -w "%{http_code}" "$BASE_URL$endpoint")
  fi

  if [ "$status" = "$expected_status" ]; then
    echo "  ✅ PASS  [$status] $name"
    PASS=$((PASS + 1))
  else
    echo "  ❌ FAIL  [$status] $name (expected $expected_status)"
    FAIL=$((FAIL + 1))
  fi
}

echo "--- Core Endpoints ---"
check "Health check (GET /health)" GET /health "" 200
check "Root (GET /)" GET / "" 200
check "List tasks (GET /tasks)" GET /tasks "" 200

echo ""
echo "--- Task: date-compliance (Easy) ---"
check "Reset - date-compliance" POST /reset '{"task_id":"date-compliance"}' 200
check "Step - Scroll forward" POST /step '{"action_type":"Scroll","direction":"forward"}' 200
check "Step - FlagRisk" POST /step '{"action_type":"FlagRisk","clause_id":2,"reason":"Retention period of 5 years exceeds 24-month policy limit","rule_id":"RET-001"}' 200
check "State snapshot" GET /state "" 200
check "Step - SubmitAudit" POST /step '{"action_type":"SubmitAudit","summary":"Review complete"}' 200
check "Grade result" GET /grade "" 200

echo ""
echo "--- Task: liability-audit (Medium) ---"
check "Reset - liability-audit" POST /reset '{"task_id":"liability-audit"}' 200
check "State after reset" GET /state "" 200

echo ""
echo "--- Task: ghost-clause-detection (Hard) ---"
check "Reset - ghost-clause-detection" POST /reset '{"task_id":"ghost-clause-detection"}' 200
check "Step - FlagMissing DPA" POST /step '{"action_type":"FlagMissing","clause_type":"DPA","reason":"Contract involves personal data processing but has no Data Processing Addendum"}' 200
check "Step - SubmitAudit" POST /step '{"action_type":"SubmitAudit","summary":"DPA missing"}' 200

echo ""
echo "--- Error Handling ---"
check "Invalid task returns 400" POST /reset '{"task_id":"nonexistent-task"}' 400
check "Invalid action returns 400" POST /step '{"action_type":"Unknown"}' 400

echo ""
echo "================================================"
echo "  Results: $PASS passed, $FAIL failed"
echo "================================================"

if [ "$FAIL" -gt 0 ]; then
  exit 1
fi
echo "  ✅ All checks passed. Submission is valid."
exit 0