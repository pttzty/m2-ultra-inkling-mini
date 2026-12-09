#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="/tmp/inkling_server.pid"
LOG_FILE="/tmp/inkling_server.log"
HOST="${INKLING_HOST:-127.0.0.1}"
PORT="${INKLING_PORT:-8080}"
EFFORT="${INKLING_EFFORT:-low}"
TEMP="${INKLING_TEMP:-0.7}"
TOP_P="${INKLING_TOP_P:-0.95}"

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

cmd="${1:-status}"
case "$cmd" in
  start)
    if is_running; then
      echo "Inkling server already running (PID $(cat "$PID_FILE")) on http://${HOST}:${PORT}"
      exit 0
    fi
    cd "$REPO_DIR"
    nohup "$REPO_DIR/.venv/bin/python" -u "$REPO_DIR/server.py" \
      --host "$HOST" --port "$PORT" --effort "$EFFORT" \
      --default-temp "$TEMP" --default-top-p "$TOP_P" \
      >"$LOG_FILE" 2>&1 </dev/null &
    echo $! >"$PID_FILE"
    for _ in $(seq 1 40); do
      if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
        echo "Inkling server ready (PID $(cat "$PID_FILE")) on http://${HOST}:${PORT}"
        curl -s "http://${HOST}:${PORT}/health"; echo
        exit 0
      fi
      sleep 0.5
    done
    echo "Timed out waiting for server. Check $LOG_FILE:"
    tail -n 20 "$LOG_FILE"
    exit 1
    ;;
  stop)
    if is_running; then
      pid="$(cat "$PID_FILE")"
      kill "$pid" 2>/dev/null || true
      rm -f "$PID_FILE"
      echo "Stopped Inkling server (PID $pid)."
    else
      rm -f "$PID_FILE"
      echo "Inkling server is not running."
    fi
    ;;
  restart)
    "$0" stop
    sleep 0.5
    "$0" start
    ;;
  status)
    if is_running; then
      echo "RUNNING (PID $(cat "$PID_FILE")) on http://${HOST}:${PORT}"
      curl -s "http://${HOST}:${PORT}/health" 2>/dev/null || true; echo
    else
      echo "STOPPED"
    fi
    ;;
  logs)
    tail -n "${2:-40}" "$LOG_FILE"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs [N]}"
    exit 1
    ;;
esac
