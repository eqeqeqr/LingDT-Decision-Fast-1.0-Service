#!/usr/bin/env bash
set -Eeuo pipefail

: "${MODEL_DIR:=/opt/model}"
: "${MAX_INPUT_TOKENS:=16384}"
: "${SGLANG_PORT:=30000}"
: "${SGLANG_MEM_FRACTION_STATIC:=0.85}"
: "${SGLANG_ATTENTION_BACKEND:=torch_native}"
: "${SYSTEMONE_HOST:=0.0.0.0}"
: "${SYSTEMONE_PORT:=8011}"
: "${SGLANG_STARTUP_TIMEOUT:=900}"
: "${SGLANG_WARMUP_TIMEOUT:=1800}"

backend_pid=""
api_pid=""
cleaned_up=0

cleanup() {
  if [[ "${cleaned_up}" -eq 1 ]]; then
    return
  fi
  cleaned_up=1
  if [[ -n "${api_pid}" ]] && kill -0 "${api_pid}" 2>/dev/null; then
    kill -TERM "${api_pid}" 2>/dev/null || true
  fi
  if [[ -n "${backend_pid}" ]] && kill -0 "${backend_pid}" 2>/dev/null; then
    kill -TERM "${backend_pid}" 2>/dev/null || true
  fi
  [[ -z "${api_pid}" ]] || wait "${api_pid}" 2>/dev/null || true
  [[ -z "${backend_pid}" ]] || wait "${backend_pid}" 2>/dev/null || true
}

trap cleanup EXIT INT TERM

echo "Starting private SGLang backend on 127.0.0.1:${SGLANG_PORT}" >&2
/opt/venv/bin/python "${MODEL_DIR}/sglang_decision.py" \
  --host 127.0.0.1 \
  --port "${SGLANG_PORT}" \
  --attention-backend "${SGLANG_ATTENTION_BACKEND}" \
  --context-length "${MAX_INPUT_TOKENS}" \
  --max-prefill-tokens "${MAX_INPUT_TOKENS}" \
  --mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}" &
backend_pid=$!

/opt/venv/bin/python -m service.wait_for_backend \
  --url "http://127.0.0.1:${SGLANG_PORT}/health" \
  --pid "${backend_pid}" \
  --timeout "${SGLANG_STARTUP_TIMEOUT}"

echo "Warming up the real SystemOne inference path (HF/FLA kernels)" >&2
SGLANG_URL="http://127.0.0.1:${SGLANG_PORT}" \
SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT}" \
  /opt/venv/bin/python -m service.warmup_backend

echo "Starting SystemOne adapter on ${SYSTEMONE_HOST}:${SYSTEMONE_PORT}" >&2
/opt/venv/bin/python -m uvicorn service.app:app \
  --host "${SYSTEMONE_HOST}" \
  --port "${SYSTEMONE_PORT}" \
  --workers 1 \
  --no-access-log &
api_pid=$!

set +e
wait -n "${backend_pid}" "${api_pid}"
status=$?
set -e

echo "A service process exited with status ${status}; stopping container" >&2
exit "${status}"
