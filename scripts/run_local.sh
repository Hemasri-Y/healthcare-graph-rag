#!/usr/bin/env bash
# Local deployment: one uvicorn process in the project virtualenv, bound to 127.0.0.1.
#   scripts/run_local.sh start|stop|status|restart|logs
# One worker on purpose: the semantic cache, SRE state and telemetry buffer are in-process, so more
# workers would each keep their own (a shared Redis/Cosmos is the scale-out path, not implemented).
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-8000}; HOST=${HOST:-127.0.0.1}; PY=${PY:-.venv/bin/python}; RUN=${RUN_DIR:-.run}
mkdir -p "$RUN"
health() { curl -fsS --max-time 3 "http://$HOST:$PORT/health" 2>/dev/null; }
alive() { [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; }
case "${1:-status}" in
  start)
    alive && { echo "already running (pid $(cat $RUN/pid))"; exit 0; }
    PYTHONPATH=src HGR_STATE_DIR="$RUN/state" HGR_EMBEDDER="${HGR_EMBEDDER:-auto}" HF_HUB_OFFLINE=1 \
      nohup "$PY" -m uvicorn hgrag.api:app_factory --factory --host "$HOST" --port "$PORT" --workers 1 \
      --log-level info > "$RUN/server.log" 2>&1 &
    echo $! > "$RUN/pid"
    for _ in $(seq 1 240); do
      health >/dev/null && { echo "up: http://$HOST:$PORT  (pid $(cat $RUN/pid), log $RUN/server.log)"; exit 0; }
      alive || { echo "server died on startup:"; tail -20 "$RUN/server.log"; exit 1; }
      sleep 0.5
    done
    echo "timed out waiting for /health"; exit 1 ;;
  stop)
    if alive; then kill "$(cat $RUN/pid)"; for _ in $(seq 1 40); do alive || break; sleep 0.25; done; alive && kill -9 "$(cat $RUN/pid)"; fi
    rm -f "$RUN/pid"; echo stopped ;;
  restart) "$0" stop; "$0" start ;;
  status) if alive; then echo "running pid $(cat $RUN/pid)"; health || echo "(no /health response)"; else echo "not running"; exit 1; fi ;;
  logs) tail -n "${2:-50}" "$RUN/server.log" ;;
  *) echo "usage: $0 start|stop|status|restart|logs"; exit 2 ;;
esac
