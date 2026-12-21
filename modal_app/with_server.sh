#!/usr/bin/env bash
# Start a judge on this GPU, run the given commands, stop it. Same files, build and flags as the Kaggle runs of D18.
# Usage: modal_app/with_server.sh teacher|judge20 "command 1" "command 2" ...     teacher: port 8001, judge20: port 8002
set -euo pipefail
B=/tmp/llama; mkdir -p $B
for f in /vol/judge/llama-b13548-bin-ubuntu-cuda-12.8-x64.tar.gz /vol/judge/cudart-llama-b13548-bin-ubuntu-cuda-12.8-x64.tar.gz; do tar xzf $f -C $B; done
BIN=$(find $B -name llama-server -type f | head -1)
export LD_LIBRARY_PATH=$(find $B -name '*.so*' -printf '%h\n' | sort -u | paste -sd:):${LD_LIBRARY_PATH:-}
if [ "$1" = teacher ]; then PORT=8001; ARGS=(-m /vol/judge/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf -np 14 -c 8192 -kvu -ub 128 -b 512 -ctk q8_0 -ctv q8_0 --cache-ram 0 --chat-template-kwargs '{"enable_thinking":false}')
else PORT=8002; ARGS=(-m /vol/judge/gpt-oss-20b-MXFP4.gguf -np 4 -c 32768); fi
$BIN "${ARGS[@]}" --port $PORT -ngl 99 -fa on --jinja --no-webui > /tmp/server.log 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 150); do
  curl -sf http://127.0.0.1:$PORT/health > /dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 /tmp/server.log; exit 1; }
  sleep 2
done
curl -sf http://127.0.0.1:$PORT/health > /dev/null || { echo "server not ready"; tail -20 /tmp/server.log; exit 1; }
echo "server ready ($1)"; shift
for c in "$@"; do echo "\$ $c"; bash -o pipefail -c "$c"; done
