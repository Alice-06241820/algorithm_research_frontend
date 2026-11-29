#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./launch.sh [action] [options]

Starts the Algorithm Research Frontend and the SpeechShield/ASR adapter service.

Actions (choose at most one; options without an action run in the foreground):
  --start             Start the services in the background and keep them running
                      after this script exits. Use this to make the web service
                      reachable by external users.
  --stop              Stop the background services started by --start.
  --restart           Stop the background services, then start them again.

Options:
  --web-host HOST     Frontend listen address. Default: 0.0.0.0 with --start /
                      --restart (external users can open the web page), 127.0.0.1
                      in foreground mode.
  --web-port PORT     Frontend port. Default: 5173
  --checkpoint PATH   SpeechShield NER checkpoint. Default: ckpt/ner.pt
  --model-dir DIR     Whisper checkpoint cache directory. Default: /tmp/whisper-models
  --host HOST         Backend adapter listen address. Default: 127.0.0.1
  --speech-port PORT  SpeechShield adapter port. Default: 8010
  --no-speechshield   Start only the frontend.
  -h, --help          Show this help (also shown when no arguments are given).

Environment:
  PYTHON               Python executable to use. Default: the project virtualenv
                       (speechshield/.venv, .venv or venv) if present, else python3
  WEB_HOST / WEB_PORT  Same as --web-host / --web-port; command-line options win.
EOF
}

if [[ $# -eq 0 ]]; then
  usage
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
else
  PYTHON_BIN="python3"
  for candidate in \
    "$ROOT_DIR/speechshield/.venv/bin/python" \
    "$ROOT_DIR/.venv/bin/python" \
    "$ROOT_DIR/venv/bin/python"; do
    if [[ -x "$candidate" ]]; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
fi
CHECKPOINT_PATH="ckpt/ner.pt"
MODEL_DIR="${SPEECHSHIELD_WHISPER_MODEL_DIR:-/tmp/whisper-models}"
HOST="127.0.0.1"
SPEECH_PORT="8010"
WEB_HOST="${WEB_HOST:-}"
WEB_PORT="${WEB_PORT:-5173}"
START_SPEECHSHIELD="1"
ACTION=""
DAEMON="0"
SPEECH_PID=""
FRONTEND_PID=""
PID_FILE="$ROOT_DIR/.launch.pid"
WEB_LOG="$ROOT_DIR/.launch_web.log"
SERVICE_LOG="$ROOT_DIR/.launch_service.log"
VITE_BIN="$ROOT_DIR/node_modules/.bin/vite"

abs_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$ROOT_DIR" "$1" ;;
  esac
}

set_action() {
  if [[ -n "$ACTION" ]]; then
    echo "Choose only one action per run." >&2
    usage >&2
    exit 2
  fi
  ACTION="$1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --start)
      set_action "start"
      shift
      ;;
    --stop)
      set_action "stop"
      shift
      ;;
    --restart)
      set_action "restart"
      shift
      ;;
    --web-host)
      WEB_HOST="${2:-}"
      shift 2
      ;;
    --web-port)
      WEB_PORT="${2:-}"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT_PATH="${2:-}"
      shift 2
      ;;
    --model-dir)
      MODEL_DIR="${2:-}"
      shift 2
      ;;
    --host)
      HOST="${2:-}"
      shift 2
      ;;
    --speech-port)
      SPEECH_PORT="${2:-}"
      shift 2
      ;;
    --no-speechshield)
      START_SPEECHSHIELD="0"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$ACTION" == "start" || "$ACTION" == "restart" ]]; then
  DAEMON="1"
fi
if [[ -z "$WEB_HOST" ]]; then
  if [[ "$DAEMON" == "1" ]]; then WEB_HOST="0.0.0.0"; else WEB_HOST="127.0.0.1"; fi
fi
if [[ ! "$WEB_PORT" =~ ^[0-9]+$ ]]; then
  echo "Web port must be a number: $WEB_PORT" >&2
  exit 2
fi

cd "$ROOT_DIR"

CHECKPOINT_ABS="$(abs_path "$CHECKPOINT_PATH")"

read_pids() {
  SPEECH_PID=""
  FRONTEND_PID=""
  if [[ -f "$PID_FILE" ]]; then
    local saved_speech saved_web
    saved_speech="$(sed -n '1p' "$PID_FILE")"
    saved_web="$(sed -n '2p' "$PID_FILE")"
    [[ "$saved_speech" =~ ^[0-9]+$ ]] && SPEECH_PID="$saved_speech"
    [[ "$saved_web" =~ ^[0-9]+$ ]] && FRONTEND_PID="$saved_web"
  fi
}

is_alive() {
  [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null
}

stop_services() {
  read_pids
  if [[ -z "$SPEECH_PID" && -z "$FRONTEND_PID" ]]; then
    echo "No background services are recorded in $PID_FILE; nothing to stop."
    return 0
  fi
  local pid stopped=0
  for pid in "$FRONTEND_PID" "$SPEECH_PID"; do
    if is_alive "$pid"; then
      kill "$pid" 2>/dev/null || true
      stopped=1
    fi
  done
  if [[ "$stopped" == "1" ]]; then
    for _ in {1..20}; do
      if ! is_alive "$FRONTEND_PID" && ! is_alive "$SPEECH_PID"; then break; fi
      sleep 0.25
    done
    for pid in "$FRONTEND_PID" "$SPEECH_PID"; do
      if is_alive "$pid"; then kill -9 "$pid" 2>/dev/null || true; fi
    done
  fi
  rm -f "$PID_FILE"
  echo "Stopped the Algorithm Research Frontend services."
}

if [[ "$ACTION" == "stop" ]]; then
  stop_services
  exit 0
fi
if [[ "$ACTION" == "restart" ]]; then
  stop_services
fi
if [[ "$ACTION" == "start" || "$ACTION" == "restart" ]]; then
  read_pids
  if is_alive "$FRONTEND_PID" || is_alive "$SPEECH_PID"; then
    echo "Services are already running (frontend: ${FRONTEND_PID:-none}, adapter: ${SPEECH_PID:-none})." >&2
    echo "Use ./launch.sh --restart to restart them." >&2
    exit 1
  fi
fi

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$SPEECH_PID" ]] && kill -0 "$SPEECH_PID" 2>/dev/null; then
    kill "$SPEECH_PID" 2>/dev/null || true
  fi
  if [[ -n "$FRONTEND_PID" ]]; then
    wait "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$SPEECH_PID" ]]; then
    wait "$SPEECH_PID" 2>/dev/null || true
  fi
  exit "$status"
}

require_file() {
  local path="$1"
  local message="$2"
  if [[ ! -f "$path" ]]; then
    echo "$message" >&2
    exit 1
  fi
}

check_python_runtime_deps() {
  if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import fastapi
import torch
import uvicorn
import whisper
PY
  then
    cat >&2 <<EOF
Missing Python runtime dependencies for SpeechShield.

Python interpreter: $PYTHON_BIN

Install them with:
  $PYTHON_BIN -m pip install -r speechshield/requirements.txt
EOF
    exit 1
  fi
}

find_model_checkpoint() {
  local model="$1"
  for candidate in \
    "$MODEL_DIR/$model.pt" \
    "$MODEL_DIR/whisper/$model.pt" \
    "$ROOT_DIR/models/$model.pt" \
    "$ROOT_DIR/models/whisper/$model.pt" \
    "$ROOT_DIR/whisper_models/$model.pt" \
    "$ROOT_DIR/whisper_models/whisper/$model.pt" \
    "$ROOT_DIR/whisper-models/$model.pt" \
    "$ROOT_DIR/whisper-models/whisper/$model.pt" \
    "$ROOT_DIR/$model.pt"; do
    if [[ -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

if [[ ! -d node_modules ]]; then
  echo "Missing node_modules. Run npm install first." >&2
  exit 1
fi
require_file "$VITE_BIN" "Missing Vite executable: $VITE_BIN. Run npm install first."

if [[ "$START_SPEECHSHIELD" == "1" ]]; then
  check_python_runtime_deps
  if [[ ! -f "$CHECKPOINT_ABS" ]]; then
    echo "Warning: SpeechShield checkpoint is missing: $CHECKPOINT_ABS. The SpeechShield method will be unavailable, but ASR still works. Train it with ./ss.sh --train." >&2
  fi
  if ! find_model_checkpoint tiny >/dev/null 2>&1 && ! find_model_checkpoint large-v3 >/dev/null 2>&1; then
    echo "Missing Whisper models. Run ./ss.sh --download-models before launching." >&2
    exit 1
  fi
  require_file "public/methods/speechshield.json" "Missing front-end plugin manifest: public/methods/speechshield.json."
  require_file "public/methods/asr.json" "Missing front-end plugin manifest: public/methods/asr.json."
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Missing dependency: ffmpeg. Install ffmpeg before launching the audio services." >&2
    exit 1
  fi
fi

launch_backend() {
  [[ "$START_SPEECHSHIELD" == "1" ]] || return 0
  export PYTHON="$PYTHON_BIN"
  export SPEECHSHIELD_NER_CHECKPOINT="$CHECKPOINT_ABS"
  export SPEECHSHIELD_WHISPER_MODEL_DIR="$MODEL_DIR"
  if curl -sS "http://$HOST:$SPEECH_PORT/health" >/dev/null 2>&1; then
    echo "SpeechShield/ASR adapter already running at http://$HOST:$SPEECH_PORT/; reusing it."
    return 0
  fi
  echo "Starting SpeechShield/ASR adapter:"
  echo "  Python: $PYTHON_BIN"
  echo "  SPEECHSHIELD_NER_CHECKPOINT=\"$SPEECHSHIELD_NER_CHECKPOINT\""
  echo "  SPEECHSHIELD_WHISPER_MODEL_DIR=\"$SPEECHSHIELD_WHISPER_MODEL_DIR\""
  echo "  $PYTHON_BIN -m uvicorn speechshield.server:app --host $HOST --port $SPEECH_PORT"
  if [[ "$DAEMON" == "1" ]]; then
    nohup "$PYTHON_BIN" -m uvicorn speechshield.server:app --host "$HOST" --port "$SPEECH_PORT" \
      >>"$SERVICE_LOG" 2>&1 </dev/null &
  else
    "$PYTHON_BIN" -m uvicorn speechshield.server:app --host "$HOST" --port "$SPEECH_PORT" &
  fi
  SPEECH_PID=$!
  local ready=0
  for _ in {1..30}; do
    if curl -sS "http://$HOST:$SPEECH_PORT/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$SPEECH_PID" 2>/dev/null; then
      echo "SpeechShield/ASR adapter exited during startup. Check $SERVICE_LOG." >&2
      exit 1
    fi
    sleep 0.5
  done
  if [[ "$ready" != "1" ]]; then
    echo "SpeechShield/ASR adapter did not become healthy at http://$HOST:$SPEECH_PORT/health within 15 seconds." >&2
    exit 1
  fi
}

launch_frontend() {
  echo "Starting Algorithm Research Frontend with SpeechShield and ASR plugins..."
  local -a command=("$VITE_BIN" --host "$WEB_HOST" --port "$WEB_PORT" --strictPort --configLoader native)
  if [[ "$DAEMON" == "1" ]]; then
    nohup "${command[@]}" >>"$WEB_LOG" 2>&1 </dev/null &
  else
    "${command[@]}" &
  fi
  FRONTEND_PID=$!
}

wait_for_web() {
  local ready=0
  for _ in {1..30}; do
    if is_alive "$FRONTEND_PID" && curl -sf "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! is_alive "$FRONTEND_PID"; then break; fi
    sleep 0.5
  done
  if [[ "$ready" != "1" ]]; then
    echo "Frontend did not become healthy on port $WEB_PORT within 15 seconds. Check $WEB_LOG." >&2
    return 1
  fi
}

if [[ "$DAEMON" == "0" ]]; then
  trap cleanup EXIT INT TERM
fi

launch_backend
launch_frontend

if [[ "$DAEMON" == "1" ]]; then
  if ! wait_for_web; then
    for pid in "$FRONTEND_PID" "$SPEECH_PID"; do
      if is_alive "$pid"; then kill "$pid" 2>/dev/null || true; fi
    done
    rm -f "$PID_FILE"
    exit 1
  fi
  printf '%s\n%s\n' "$SPEECH_PID" "$FRONTEND_PID" >"$PID_FILE"
  echo
  echo "Services are running in the background."
  echo "Web:          http://$WEB_HOST:$WEB_PORT/"
  echo "Web log:      $WEB_LOG"
  if [[ "$START_SPEECHSHIELD" == "1" ]]; then
    echo "SpeechShield: http://$HOST:$SPEECH_PORT/process"
    echo "ASR:          http://$HOST:$SPEECH_PORT/asr/process"
    echo "Adapter log:  $SERVICE_LOG"
  fi
  echo "Stop with:    ./launch.sh --stop"
  echo
  exit 0
fi

echo
echo "Services are starting."
echo "Frontend:     http://$WEB_HOST:$WEB_PORT/"
if [[ "$START_SPEECHSHIELD" == "1" ]]; then
  echo "SpeechShield: http://$HOST:$SPEECH_PORT/process"
  echo "ASR:          http://$HOST:$SPEECH_PORT/asr/process"
fi
echo "Press Ctrl-C to stop all services."
echo

wait "$FRONTEND_PID"
