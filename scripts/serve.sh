#!/usr/bin/env bash
# Start the KV-dumping vLLM server for agents (tool calling on).
#
#   scripts/serve.sh Qwen/Qwen3-8B
#   scripts/serve.sh Qwen/Qwen3-0.6B --port 8001 -- --max-model-len 16384
#
# Runs scripts/serve_kv_dump.sh --model MODEL --no-prompt-tail with the vLLM
# flags --enable-auto-tool-choice --tool-call-parser P, where P follows the
# model name: Qwen3-Coder, Qwen3.5 and later qwen3_coder, other Qwen hermes,
# Llama 4 llama4_pythonic, Llama llama3_json, Mistral/Devstral mistral, gpt-oss
# openai, anything else hermes. Qwen3 thinking models (Qwen3.5 included) also
# get --reasoning-parser qwen3.
#
# Options before `--` go to serve_kv_dump.sh (--port, --kv-dir, -tp,
# --chunk-size, --dry-run, ...), the rest to `vllm serve`. Both come after the
# flags above, so they win: `-- --tool-call-parser qwen3_xml` replaces P.
#
# --no-prompt-tail: an agent re-sends its whole history at every step, so the
# incomplete last chunk of the prompt would be saved again at every step.
# Complete chunks are saved once.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }

MODEL="${1:-}"
case "$MODEL" in
  -h | --help) usage; exit 0 ;;
  "" | -*) usage >&2; exit 2 ;;
esac
shift

name="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
case "$name" in
  *qwen3-coder* | *qwen3_coder* | *qwen3.[5-9]*) tool_parser=qwen3_coder ;;
  *qwen*) tool_parser=hermes ;;
  *llama-4* | *llama4*) tool_parser=llama4_pythonic ;;
  *llama*) tool_parser=llama3_json ;;
  *mistral* | *devstral* | *magistral*) tool_parser=mistral ;;
  *gpt-oss*) tool_parser=openai ;;
  *)
    tool_parser=hermes
    echo "warning: unknown model family, using --tool-call-parser hermes;" \
      "pass -- --tool-call-parser NAME if tool calls come back as plain text" >&2
    ;;
esac
AGENT_FLAGS=(--enable-auto-tool-choice --tool-call-parser "$tool_parser")
case "$name" in
  *coder* | *instruct*) ;; # no thinking
  *qwen3*) AGENT_FLAGS+=(--reasoning-parser qwen3) ;;
esac

# serve_kv_dump.sh passes options it does not know to `vllm serve` in order,
# so AGENT_FLAGS end up before the caller's vLLM options.
exec "$REPO_ROOT/scripts/serve_kv_dump.sh" --model "$MODEL" --no-prompt-tail \
  "${AGENT_FLAGS[@]}" "$@"
