#!/usr/bin/env bash
# Run a vLLM OpenAI-compatible server that saves the KV cache of every request.
#
#   scripts/serve_kv_dump.sh --model Qwen/Qwen3-0.6B
#   scripts/serve_kv_dump.sh --model Qwen/Qwen3-8B --port 8001 \
#       -- --max-model-len 32768 --gpu-memory-utilization 0.85
#   scripts/serve_kv_dump.sh --model Qwen/Qwen3-0.6B --smoke-test
#
# The server is a normal `vllm serve`; agents and benchmarks use its OpenAI API
# on --host:--port. Every KV chunk it computes is written to --kv-dir by
# kv_compress/vllm_kv_dump.py, which documents the file format.
#
# Options:
#   --model MODEL            HF model id or local path (required)
#   --kv-dir DIR             output directory (default: <repo>/kv_cache,
#                            <repo>/kv_cache_smoke_test with --smoke-test)
#   --chunk-size N           tokens per saved chunk (default: 4096)
#   --host HOST              default: 0.0.0.0
#   --port PORT              default: 8000
#   -tp, --tensor-parallel-size N   default: 1
#   --no-save-decode         save only prompt tokens, not generated ones
#   --no-prompt-tail         do not save the incomplete last chunk of a prompt
#   --batch-invariant        VLLM_BATCH_INVARIANT=1: identical prefixes give
#                            bit-identical KV whatever the batch (slower)
#   --enforce-eager          no CUDA graphs (default: vLLM's piecewise graphs)
#   --smoke-test             start, send 2 requests sharing a prefix, check the
#                            dump, stop
#   --smoke-timeout SEC      server start timeout for --smoke-test (default: 900)
#   --dry-run                print the vllm command and exit
#   -h, --help               show this help
# Unknown options and everything after `--` are passed to `vllm serve`.
# Environment: PYTHON selects the interpreter with vLLM installed (default: python3).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TESTED_VLLM_SERIES="0.35."

die() { echo "error: $*" >&2; exit 2; }
usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }

# JSON string literal of $1.
json_str() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\t'/\\t}"
  printf '"%s"' "$s"
}

json_array() {
  local item sep=""
  printf '['
  for item in "$@"; do
    printf '%s' "$sep"
    json_str "$item"
    sep=","
  done
  printf ']'
}

# --- arguments ---------------------------------------------------------------

MODEL=""
KV_DIR=""
CHUNK_SIZE=4096
HOST="0.0.0.0"
PORT=8000
TP=1
SAVE_DECODE=true
SAVE_TAIL=true
BATCH_INVARIANT=0
ENFORCE_EAGER=0
SMOKE=0
SMOKE_TIMEOUT=900
DRY_RUN=0
EXTRA=()

while (($#)); do
  opt="$1"
  has_value=0
  if [[ "$opt" == --*=* ]]; then
    value="${opt#*=}"
    opt="${opt%%=*}"
    has_value=1
  fi
  case "$opt" in
    --model | --kv-dir | --chunk-size | --host | --port | -tp | \
      --tensor-parallel-size | --smoke-timeout)
      if ((!has_value)); then
        (($# >= 2)) || die "$opt needs a value"
        value="$2"
        shift
      fi
      shift
      case "$opt" in
        --model) MODEL="$value" ;;
        --kv-dir) KV_DIR="$value" ;;
        --chunk-size) CHUNK_SIZE="$value" ;;
        --host) HOST="$value" ;;
        --port) PORT="$value" ;;
        -tp | --tensor-parallel-size) TP="$value" ;;
        --smoke-timeout) SMOKE_TIMEOUT="$value" ;;
      esac
      ;;
    --no-save-decode) SAVE_DECODE=false; shift ;;
    --no-prompt-tail) SAVE_TAIL=false; shift ;;
    --batch-invariant) BATCH_INVARIANT=1; shift ;;
    --enforce-eager) ENFORCE_EAGER=1; shift ;;
    --smoke-test) SMOKE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h | --help) usage; exit 0 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

[[ -n "$MODEL" ]] || die "--model is required (see --help)"
[[ "$CHUNK_SIZE" =~ ^[1-9][0-9]*$ ]] || die "--chunk-size must be a positive integer"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port must be an integer"
[[ "$TP" =~ ^[1-9][0-9]*$ ]] || die "--tensor-parallel-size must be a positive integer"
if [[ -z "$KV_DIR" ]]; then
  if ((SMOKE)); then KV_DIR="$REPO_ROOT/kv_cache_smoke_test"; else KV_DIR="$REPO_ROOT/kv_cache"; fi
fi
[[ "$KV_DIR" == /* ]] || KV_DIR="$PWD/$KV_DIR"

# --- command ------------------------------------------------------------------

KV_CONFIG="{\"kv_connector\":\"KVDumpConnector\",\"kv_connector_module_path\":\"kv_compress.vllm_kv_dump\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"output_dir\":$(json_str "$KV_DIR"),\"chunk_size\":$CHUNK_SIZE,\"save_decode\":$SAVE_DECODE,\"save_prompt_tail\":$SAVE_TAIL}}"

CMD=("$PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL"
  --host "$HOST" --port "$PORT" --tensor-parallel-size "$TP"
  --enable-prefix-caching --kv-transfer-config "$KV_CONFIG")
if ((ENFORCE_EAGER)); then CMD+=(--enforce-eager); fi
CMD+=(${EXTRA[@]+"${EXTRA[@]}"})

# vLLM imports the connector in its API server, engine and worker processes.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if ((BATCH_INVARIANT)); then export VLLM_BATCH_INVARIANT=1; fi

if ((DRY_RUN)); then
  printf 'PYTHONPATH=%q' "$PYTHONPATH"
  if ((BATCH_INVARIANT)); then printf ' VLLM_BATCH_INVARIANT=1'; fi
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

VLLM_VERSION="$("$PYTHON" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)" ||
  die "vllm is not installed for $PYTHON (set PYTHON=/path/to/python)"
if [[ "$VLLM_VERSION" != "$TESTED_VLLM_SERIES"* ]]; then
  echo "warning: written for vllm ${TESTED_VLLM_SERIES}x, found $VLLM_VERSION;" \
    "the KV connector API changes between releases" >&2
fi

# --- run record -----------------------------------------------------------------

mkdir -p "$KV_DIR/runs"
RUN_RECORD="$KV_DIR/runs/$(date +%Y%m%d-%H%M%S)-pid$$.json"
{
  printf '{\n'
  printf '  "started": %s,\n' "$(json_str "$(date +%Y-%m-%dT%H:%M:%S%z)")"
  printf '  "host": %s,\n' "$(json_str "${HOSTNAME:-}")"
  printf '  "model": %s,\n' "$(json_str "$MODEL")"
  printf '  "vllm_version": %s,\n' "$(json_str "$VLLM_VERSION")"
  printf '  "vllm_command": %s,\n' "$(json_array "${CMD[@]}")"
  printf '  "kv_transfer_config": %s,\n' "$KV_CONFIG"
  printf '  "env": {"CUDA_VISIBLE_DEVICES": %s, "VLLM_BATCH_INVARIANT": %s}\n' \
    "$(json_str "${CUDA_VISIBLE_DEVICES:-}")" "$(json_str "${VLLM_BATCH_INVARIANT:-}")"
  printf '}\n'
} >"$RUN_RECORD"
echo "KV cache dir: $KV_DIR (run record: $(basename "$RUN_RECORD"))"

if ((!SMOKE)); then
  exec "${CMD[@]}"
fi

# --- smoke test -----------------------------------------------------------------

command -v curl >/dev/null || die "--smoke-test needs curl"
case "$HOST" in 0.0.0.0 | :: | "") CLIENT_HOST=127.0.0.1 ;; *) CLIENT_HOST="$HOST" ;; esac
BASE_URL="http://$CLIENT_HOST:$PORT"
MARKER="$KV_DIR/.smoke-start-$$"
touch "$MARKER"

SERVER_PID=""
USE_GROUP=0
stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  local sig waited target="$SERVER_PID"
  if ((USE_GROUP)); then target="-$SERVER_PID"; fi
  for sig in INT TERM KILL; do
    kill -s "$sig" -- "$target" 2>/dev/null || break
    for ((waited = 0; waited < 60; waited++)); do
      kill -0 "$SERVER_PID" 2>/dev/null || break 2
      sleep 1
    done
  done
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap 'stop_server; rm -f "$MARKER"' EXIT
trap 'exit 130' INT TERM

echo "[smoke] starting server: ${CMD[*]}"
if command -v setsid >/dev/null; then
  setsid "${CMD[@]}" &
  USE_GROUP=1
else
  "${CMD[@]}" &
fi
SERVER_PID=$!

deadline=$((SECONDS + ${SMOKE_TIMEOUT%.*}))
until curl -fsS -o /dev/null "$BASE_URL/health" 2>/dev/null; do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[smoke] FAILED: vllm serve exited" >&2; exit 1; }
  ((SECONDS < deadline)) || { echo "[smoke] FAILED: server not ready after ${SMOKE_TIMEOUT}s" >&2; exit 1; }
  sleep 2
done

MODEL_ID="$(curl -fsS "$BASE_URL/v1/models" | grep -o '"id": *"[^"]*"' | head -n 1 | sed 's/.*"\([^"]*\)"$/\1/')"
[[ -n "$MODEL_ID" ]] || { echo "[smoke] FAILED: cannot read the model id" >&2; exit 1; }

# Agent-like log lines; the second prompt extends the first, like the next step.
test_prompt() {
  local i out=""
  for ((i = 0; i < $1; i++)); do
    out+="Step $i: the agent opened src/module_$i.py, ran pytest -k test_$i and read $((i * 7 % 113)) lines of the failure log.\\n"
  done
  printf '%s' "$out"
}
json_int() { grep -o "\"$1\": *[0-9]*" | head -n 1 | grep -o '[0-9]*$'; }
# Prints "<prompt tokens> <max model length>" for the prompt $1.
tokenize() {
  local response
  response="$(curl -fsS -H 'Content-Type: application/json' \
    -d "{\"model\":$(json_str "$MODEL_ID"),\"prompt\":\"$1\"}" "$BASE_URL/tokenize")" || return 1
  printf '%s %s\n' "$(json_int count <<<"$response")" "$(json_int max_model_len <<<"$response")"
}
# Request 1 must fill at least one chunk (~1.1 chunks); request 2 is ~10% longer.
if ! read -r sample_tokens max_len < <(tokenize "$(test_prompt 100)") || ((sample_tokens <= 0)); then
  echo "[smoke] FAILED: /tokenize did not answer" >&2
  exit 1
fi
lines1=$((CHUNK_SIZE * 110 / sample_tokens + 1)) # 100 sample lines, 1.1 chunks
lines2=$((lines1 + lines1 / 10 + 1))
read -r tokens2 _ < <(tokenize "$(test_prompt "$lines2")") ||
  { echo "[smoke] FAILED: /tokenize did not answer" >&2; exit 1; }
if ((tokens2 + 16 > max_len)); then
  echo "[smoke] FAILED: --chunk-size $CHUNK_SIZE needs a ~$tokens2-token prompt, but the" \
    "max model length is $max_len; use a smaller --chunk-size or larger --max-model-len" >&2
  exit 1
fi
for request in "1 $lines1 1" "2 $lines2 16"; do
  read -r number lines max_tokens <<<"$request"
  payload="{\"model\":$(json_str "$MODEL_ID"),\"prompt\":\"$(test_prompt "$lines")\",\"max_tokens\":$max_tokens,\"temperature\":0}"
  response="$(curl -fsS -H 'Content-Type: application/json' -d "$payload" "$BASE_URL/v1/completions")" ||
    { echo "[smoke] FAILED: request $number" >&2; exit 1; }
  tokens="$(grep -o '"prompt_tokens": *[0-9]*' <<<"$response" | head -n 1 | grep -o '[0-9]*$')"
  echo "[smoke] request $number: prompt_tokens=${tokens:-?}"
done

# Chunks are written by a background thread; wait until their number settles
# and no file is half-written.
previous=-1
for ((i = 0; i < 40; i++)); do
  count="$(find "$KV_DIR/chunks" -name '*.safetensors' -newer "$MARKER" 2>/dev/null | wc -l)"
  writing="$(find "$KV_DIR/chunks" -name '*.tmp-*' 2>/dev/null | wc -l)"
  if ((count > 0 && count == previous && writing == 0)); then break; fi
  previous=$count
  sleep 3
done
stop_server

echo "[smoke] dump report:"
"$PYTHON" -m kv_compress.dump_report "$KV_DIR" --newer "$MARKER" --expect-reuse
