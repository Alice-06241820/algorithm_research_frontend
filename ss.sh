#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./ss.sh --download-models [--model-dir DIR]
  ./ss.sh --download-audio [--audio-dir DIR]
  ./ss.sh --train [--model-dir DIR] [--audio-dir DIR]
  ./ss.sh --speechshield --audio AUDIOFILE [--model-dir DIR] [--checkpoint PATH] [METHOD OPTIONS]
  ./ss.sh --asr --audio AUDIOFILE [--model MODELFILE] [--output TEXTFILE]

Options:
  --download-models    Download or reuse Whisper tiny.pt and large-v3.pt.
  --download-audio     Download sample training audio and one test audio file.
  --train              Generate pseudo labels and train SpeechShield NER.
  --speechshield       Compare local ASR, cloud ASR, and SpeechShield output.
  --asr                Transcribe speech in an audio file to text.
  --model-dir DIR      Whisper model directory. Default: ./whisper_models
  --audio-dir DIR      Audio directory. Default: ./audio
  --audio PATH         Audio file for --speechshield or --asr.
  --model PATH         Whisper .pt model file for --asr. Default: local large-v3.pt
  --output PATH        Text output path for --asr. Default: stdout
  --checkpoint PATH    NER checkpoint. Default: ckpt/ner.pt
  --labels PATH        Label JSONL for training. Default: data/train.jsonl
  --epochs N           NER epochs for --train. Default: 10
  --batch N            NER batch size for --train. Default: 4
  --lr VALUE           NER learning rate for --train. Default: 1e-3

SpeechShield method parameters (same names as the web console):
  --edge-threshold VALUE   Local confidence threshold, 0-1. Default: 0.8
                           (paper range 0.8-0.9; higher values force the cloud pass)
  --ner-threshold VALUE    Entity classifier threshold, 0-1. Default: 0.5
  --mask-buffer-ms N       Mask padding around entities, 0-1000. Default: 100
  --noise-rms-factor VALUE White noise RMS factor, 0.1-3. Default: 1
  --beam-size N            Decoding beam; 1 is greedy and fast, 5 is the paper setting.
                           Default: 1
  --with-baseline          Kept for backward compatibility; --speechshield always
                           transcribes the raw audio with Whisper-Large-v3 and
                           reports that cloud baseline, with or without this flag.

Environment:
  PYTHON                   Python executable to use. Default: the project virtualenv
                           (speechshield/.venv, .venv or venv) if present, else python3
  SPEECHSHIELD_NUM_THREADS CPU threads for inference. Default: min(4, cores)
  SPEECHSHIELD_QUANTIZE  CPU int8 quantization: auto (Large only), 1, or 0.
                          Default: auto. 0 uses fp32 (~6 GB and much slower).
EOF
}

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
MODEL_DIR="./whisper_models"
AUDIO_DIR="./audio"
CHECKPOINT_PATH="ckpt/ner.pt"
LABELS_PATH="data/train.jsonl"
TEST_AUDIO=""
OUTPUT_PATH=""
ASR_MODEL_PATH=""
EPOCHS="10"
BATCH="4"
LR="1e-3"
EDGE_THRESHOLD="0.8"
NER_THRESHOLD="0.5"
MASK_BUFFER_MS="100"
NOISE_RMS_FACTOR="1"
BEAM_SIZE="1"
WITH_BASELINE="0"  # compatibility flag; --speechshield always runs the raw Large-v3 baseline
ACTION=""

TINY_URL="https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt"
LARGE_V3_URL="https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt"
TEST_AUDIO_URL="https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"

set_action() {
  if [[ -n "$ACTION" ]]; then
    echo "Choose only one action per run." >&2
    usage >&2
    exit 2
  fi
  ACTION="$1"
}

abs_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$ROOT_DIR" "$1" ;;
  esac
}

model_url() {
  case "$1" in
    tiny) printf '%s\n' "$TINY_URL" ;;
    large-v3) printf '%s\n' "$LARGE_V3_URL" ;;
    *)
      echo "No built-in download URL for model: $1" >&2
      return 1
      ;;
  esac
}

target_model_path() {
  local model="$1"
  printf '%s/%s.pt\n' "$(abs_path "$MODEL_DIR")" "$model"
}

find_model_checkpoint() {
  local model="$1"
  local model_dir_abs
  model_dir_abs="$(abs_path "$MODEL_DIR")"
  for candidate in \
    "$model_dir_abs/$model.pt" \
    "$model_dir_abs/whisper/$model.pt" \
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

download_file() {
  local url="$1"
  local target="$2"
  mkdir -p "$(dirname "$target")"
  curl --fail --location --http1.1 --retry 5 --retry-delay 3 \
    --retry-all-errors --connect-timeout 30 --continue-at - \
    -o "$target" "$url"
}

ensure_model() {
  local model="$1"
  local target
  local found
  target="$(target_model_path "$model")"
  if [[ -f "$target" ]]; then
    echo "Whisper $model checkpoint already exists: $target"
    return 0
  fi
  if found="$(find_model_checkpoint "$model")"; then
    mkdir -p "$(dirname "$target")"
    cp "$found" "$target"
    echo "Copied local Whisper $model checkpoint: $found -> $target"
    return 0
  fi
  echo "Downloading Whisper $model checkpoint -> $target"
  download_file "$(model_url "$model")" "$target"
}

require_model() {
  local model="$1"
  local found
  if found="$(find_model_checkpoint "$model")"; then
    echo "Using Whisper $model checkpoint: $found" >&2
    return 0
  fi
  cat >&2 <<EOF
Missing Whisper $model checkpoint.

Run:
  ./ss.sh --download-models --model-dir "$MODEL_DIR"
EOF
  exit 1
}

require_file() {
  local path="$1"
  local message="$2"
  if [[ ! -f "$path" ]]; then
    echo "$message" >&2
    exit 1
  fi
}

require_ffmpeg() {
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Missing dependency: ffmpeg. Install ffmpeg before using SpeechShield audio commands." >&2
    exit 1
  fi
}

check_python_runtime_deps() {
  if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import torch
import whisper
import whisper_timestamped
PY
  then
    cat >&2 <<EOF
Missing Python runtime dependencies.

Install them with:
  $PYTHON_BIN -m pip install -r speechshield/requirements.txt
EOF
    exit 1
  fi
}

check_python_asr_deps() {
  if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import whisper
PY
  then
    cat >&2 <<EOF
Missing Python ASR dependency.

Install it with:
  $PYTHON_BIN -m pip install -r speechshield/requirements.txt
EOF
    exit 1
  fi
}

check_python_training_deps() {
  if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import spacy
import torch
import whisper
import whisper_timestamped
spacy.load("en_core_web_lg")
PY
  then
    cat >&2 <<EOF
Missing Python dependencies or spaCy model.

Install them with:
  $PYTHON_BIN -m pip install -r speechshield/requirements.txt
  $PYTHON_BIN -m spacy download en_core_web_lg
EOF
    exit 1
  fi
}

download_page_audio() {
  local filename="$1"
  local page_url="$2"
  local target="$3"
  local tmp_page
  local audio_url
  if [[ -f "$target" ]]; then
    echo "Audio already exists: $target"
    return 0
  fi
  tmp_page="$(mktemp)"
  if ! curl --fail --location --http1.1 --retry 5 --retry-delay 3 \
    --retry-all-errors --connect-timeout 30 -o "$tmp_page" "$page_url"; then
    rm -f "$tmp_page"
    echo "Failed to download audio page: $page_url" >&2
    return 1
  fi
  audio_url="$("$PYTHON_BIN" - "$page_url" "$tmp_page" <<'PY'
import re
import sys
from urllib.parse import urljoin

page_url, path = sys.argv[1], sys.argv[2]
html = open(path, encoding="utf-8", errors="ignore").read()
matches = re.findall(r'https?://[^"\'<>\s]+\.mp3', html, flags=re.I)
if not matches:
    matches = [
        urljoin(page_url, m)
        for m in re.findall(r'href=["\']([^"\']+\.mp3)["\']', html, flags=re.I)
    ]
if not matches:
    raise SystemExit(1)
print(matches[0])
PY
  )" || {
    rm -f "$tmp_page"
    echo "Could not find an MP3 URL on: $page_url" >&2
    return 1
  }
  rm -f "$tmp_page"
  echo "Downloading training audio $filename -> $target"
  download_file "$audio_url" "$target"
}

create_audio_clip() {
  local source="$1"
  local start="$2"
  local duration="$3"
  local target="$4"
  if [[ -f "$target" ]]; then
    echo "Audio clip already exists: $target"
    return 0
  fi
  echo "Creating VOA training clip -> $target"
  ffmpeg -hide_banner -loglevel error \
    -ss "$start" -t "$duration" -i "$source" \
    -vn -ac 1 -ar 22050 -b:a 56k "$target"
}

create_voa_training_clips() {
  local audio_dir_abs="$1"
  local source
  require_ffmpeg

  source="$audio_dir_abs/voa_special_english_food_safe.mp3"
  if [[ -f "$source" ]]; then
    create_audio_clip "$source" "00:00:00" "00:00:30" "$audio_dir_abs/voa_food_safe_clip_001.mp3"
    create_audio_clip "$source" "00:00:24" "00:00:30" "$audio_dir_abs/voa_food_safe_clip_002.mp3"
  fi

  source="$audio_dir_abs/voa_special_english_rooftop_vegetable_garden.mp3"
  if [[ -f "$source" ]]; then
    create_audio_clip "$source" "00:00:00" "00:00:30" "$audio_dir_abs/voa_rooftop_garden_clip_001.mp3"
    create_audio_clip "$source" "00:00:22" "00:00:30" "$audio_dir_abs/voa_rooftop_garden_clip_002.mp3"
  fi

  source="$audio_dir_abs/voa_special_english_double_drum_sawdust_stove.mp3"
  if [[ -f "$source" ]]; then
    create_audio_clip "$source" "00:00:00" "00:00:30" "$audio_dir_abs/voa_double_drum_clip_001.mp3"
    create_audio_clip "$source" "00:00:25" "00:00:30" "$audio_dir_abs/voa_double_drum_clip_002.mp3"
  fi
}

download_models() {
  mkdir -p "$(abs_path "$MODEL_DIR")"
  ensure_model tiny
  ensure_model large-v3
  echo "Whisper models ready in: $(abs_path "$MODEL_DIR")"
}

download_audio() {
  local audio_dir_abs
  local failures=0
  audio_dir_abs="$(abs_path "$AUDIO_DIR")"
  mkdir -p "$audio_dir_abs"

  download_page_audio \
    "voa_special_english_double_drum_sawdust_stove.mp3" \
    "https://www.manythings.org/voa/how/2018.html" \
    "$audio_dir_abs/voa_special_english_double_drum_sawdust_stove.mp3" || failures=$((failures + 1))
  download_page_audio \
    "voa_special_english_food_safe.mp3" \
    "https://www.manythings.org/voa/health/6930.html" \
    "$audio_dir_abs/voa_special_english_food_safe.mp3" || failures=$((failures + 1))
  download_page_audio \
    "voa_special_english_rooftop_vegetable_garden.mp3" \
    "https://www.manythings.org/voa/how/8197.html" \
    "$audio_dir_abs/voa_special_english_rooftop_vegetable_garden.mp3" || failures=$((failures + 1))

  if [[ "$failures" -gt 0 ]]; then
    echo "Warning: $failures VOA page download(s) failed; reusing local VOA files where available." >&2
  fi
  create_voa_training_clips "$audio_dir_abs"

  if [[ -f "$audio_dir_abs/test_jfk.flac" ]]; then
    echo "Test audio already exists: $audio_dir_abs/test_jfk.flac"
  else
    echo "Downloading test audio -> $audio_dir_abs/test_jfk.flac"
    download_file "$TEST_AUDIO_URL" "$audio_dir_abs/test_jfk.flac"
  fi

  echo "Audio ready in: $audio_dir_abs"
}

train_speechshield() {
  local audio_dir_abs labels_abs checkpoint_abs model_dir_abs labels_tmp
  audio_dir_abs="$(abs_path "$AUDIO_DIR")"
  labels_abs="$(abs_path "$LABELS_PATH")"
  checkpoint_abs="$(abs_path "$CHECKPOINT_PATH")"
  model_dir_abs="$(abs_path "$MODEL_DIR")"

  mkdir -p "$(dirname "$labels_abs")" "$(dirname "$checkpoint_abs")"

  if [[ -f "$labels_abs" ]]; then
    echo "SpeechShield training already completed; returning without retraining."
    echo "Existing label file: $labels_abs"
    if [[ -s "$checkpoint_abs" ]]; then
      echo "Existing NER checkpoint: $checkpoint_abs"
    else
      echo "SpeechShield NER checkpoint is missing or empty: $checkpoint_abs" >&2
    fi
    echo "To train again, remove both generated training outputs first, for example:"
    echo "  rm \"$labels_abs\""
    echo "  rm \"$checkpoint_abs\""
    return 0
  fi

  if [[ -s "$checkpoint_abs" ]]; then
    echo "SpeechShield training already completed; returning without retraining."
    echo "Existing NER checkpoint: $checkpoint_abs"
    echo "Label file is missing: $labels_abs"
    echo "To train again from audio, remove both generated training outputs first, for example:"
    echo "  rm \"$labels_abs\""
    echo "  rm \"$checkpoint_abs\""
    return 0
  fi

  require_ffmpeg
  check_python_training_deps
  export SPEECHSHIELD_WHISPER_MODEL_DIR="$model_dir_abs"

  require_model tiny
  if [[ ! -d "$audio_dir_abs" ]]; then
    echo "Audio directory does not exist: $audio_dir_abs" >&2
    exit 1
  fi
  if ! find "$audio_dir_abs" -type f \( -name '*.wav' -o -name '*.mp3' -o -name '*.flac' -o -name '*.m4a' \) -print -quit | grep -q .; then
    echo "No supported audio files found under: $audio_dir_abs" >&2
    echo "Run: ./ss.sh --download-audio --audio-dir \"$AUDIO_DIR\"" >&2
    exit 1
  fi
  labels_tmp="${labels_abs}.tmp.$$"
  trap 'if [[ -n "${labels_tmp:-}" && -f "$labels_tmp" ]]; then rm -f "$labels_tmp"; fi' INT TERM EXIT
  echo "Generating SpeechShield pseudo-labels -> $labels_abs"
  "$PYTHON_BIN" speechshield/train.py labels \
    --audio-dir "$audio_dir_abs" \
    --out "$labels_tmp" \
    --model tiny \
    --model-dir "$model_dir_abs"
  mv "$labels_tmp" "$labels_abs"
  trap - INT TERM EXIT

  echo "Training SpeechShield NER checkpoint -> $checkpoint_abs"
  "$PYTHON_BIN" speechshield/train.py ner \
    --jsonl "$labels_abs" \
    --out "$checkpoint_abs" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --lr "$LR"

  echo "SpeechShield training complete: $checkpoint_abs"
}

run_speechshield_comparison() {
  local audio_abs checkpoint_abs model_dir_abs
  local tiny_ckpt large_ckpt
  if [[ -z "$TEST_AUDIO" ]]; then
    echo "--speechshield requires --audio AUDIOFILE" >&2
    exit 2
  fi
  audio_abs="$(abs_path "$TEST_AUDIO")"
  checkpoint_abs="$(abs_path "$CHECKPOINT_PATH")"
  model_dir_abs="$(abs_path "$MODEL_DIR")"

  require_ffmpeg
  check_python_runtime_deps
  require_file "$audio_abs" "Audio file not found: $audio_abs"
  require_file "$checkpoint_abs" "NER checkpoint not found: $checkpoint_abs. Run ./ss.sh --train first."
  require_model tiny
  require_model large-v3
  tiny_ckpt="$(find_model_checkpoint tiny)"
  large_ckpt="$(find_model_checkpoint large-v3)"
  export SPEECHSHIELD_WHISPER_MODEL_DIR="$model_dir_abs"

  "$PYTHON_BIN" - "$audio_abs" "$checkpoint_abs" "$model_dir_abs" "$tiny_ckpt" "$large_ckpt" \
    "$EDGE_THRESHOLD" "$NER_THRESHOLD" "$MASK_BUFFER_MS" "$NOISE_RMS_FACTOR" "$BEAM_SIZE" "$WITH_BASELINE" <<'PY'
import json
import sys

import whisper_timestamped

from speechshield.speechshield import (
    SpeechShield,
    SpeechShieldConfig,
    configure_threads,
    join_words,
    load_whisper_model,
    transcribe_words,
)

(audio, checkpoint, model_dir, tiny_path, large_path,
 edge_threshold, ner_threshold, mask_buffer_ms, noise_rms_factor,
 beam_size, _with_baseline) = sys.argv[1:12]
beam_size = int(beam_size)
# --with-baseline is kept as a backwards-compatible no-op: the raw Large-v3
# baseline is now always produced so the cloud comparison is never empty.
print(f"CPU inference threads: {configure_threads()}", file=sys.stderr)

# Decode once with Whisper-Tiny and reuse the words/timestamps for both the
# local baseline and the entity detector.  The old script ran Tiny twice.
print("Loading local ASR model: Whisper-Tiny", file=sys.stderr)
tiny = load_whisper_model(tiny_path)
waveform = whisper_timestamped.load_audio(audio)
tiny_words, word_groups = transcribe_words(
    tiny,
    waveform,
    beam_size=beam_size,
    progress_label="Raw local baseline: Whisper-Tiny transcribing the original audio.",
)

print("Loading cloud ASR model: Whisper-Large-v3", file=sys.stderr)
large = load_whisper_model(large_path)
raw_cloud_words, _ = transcribe_words(
    large,
    waveform,
    beam_size=beam_size,
    progress_label="Raw cloud baseline: Whisper-Large-v3 transcribing the original audio.",
)

shield = SpeechShield(SpeechShieldConfig(
    whisper_model_dir=model_dir,
    ner_checkpoint=checkpoint,
    edge_threshold=float(edge_threshold),
    ner_threshold=float(ner_threshold),
    mask_buffer_ms=float(mask_buffer_ms),
    noise_rms_factor=float(noise_rms_factor),
    beam_size=beam_size,
), edge_model=tiny, cloud_model=large)
del tiny  # the engine drops its own reference before loading large-v3
result = shield.process(
    audio=waveform, words=tiny_words, groups=word_groups, free_edge=True,
    on_progress=lambda line: print(line, file=sys.stderr, flush=True),
)

cloud_baseline = join_words(raw_cloud_words)

print("\n=== Local ASR: Whisper-Tiny on raw audio ===")
print(join_words(tiny_words))

print("\n=== Cloud ASR: Whisper-Large-v3 on raw audio ===")
print(cloud_baseline)

print("\n=== SpeechShield: recovered transcript ===")
print(result["transcript"])

print("\n=== SpeechShield: masked cloud transcript before recovery ===")
print(result.get("cloud_transcript") or "")

print("\n=== SpeechShield: report summary ===")
print(json.dumps({
    "offloaded": result.get("offloaded"),
    "avg_confidence": result.get("avg_confidence"),
    "masked_spans": result.get("masked_spans"),
    "detected_entities": result.get("local_entities"),
    "edge_model": result.get("config", {}).get("resolved_edge_model"),
    "cloud_model": result.get("config", {}).get("resolved_cloud_model"),
    "beam_size": beam_size,
}, indent=2, ensure_ascii=False))
PY
}

run_asr() {
  local audio_abs output_abs model_path_abs model_dir_abs
  if [[ -z "$TEST_AUDIO" ]]; then
    echo "--asr requires --audio AUDIOFILE" >&2
    exit 2
  fi
  audio_abs="$(abs_path "$TEST_AUDIO")"
  model_dir_abs="$(abs_path "$MODEL_DIR")"

  require_ffmpeg
  check_python_asr_deps
  require_file "$audio_abs" "Audio file not found: $audio_abs"
  if [[ -n "$ASR_MODEL_PATH" ]]; then
    model_path_abs="$(abs_path "$ASR_MODEL_PATH")"
    require_file "$model_path_abs" "ASR model file not found: $model_path_abs"
  else
    require_model large-v3
    model_path_abs="$(find_model_checkpoint large-v3)"
  fi

  if [[ -n "$OUTPUT_PATH" ]]; then
    output_abs="$(abs_path "$OUTPUT_PATH")"
    mkdir -p "$(dirname "$output_abs")"
  else
    output_abs=""
  fi

  # Loading large-v3 on a CPU host needs ~7 GB of RAM. Two concurrent loads
  # (e.g. a stale web-console request plus a CLI run) get OOM-killed, so let
  # the jobs queue instead of fighting over memory.
  local lock_fd
  exec {lock_fd}>"${TMPDIR:-/tmp}/speechshield-asr.lock"
  if ! flock -w 600 "$lock_fd"; then
    echo "Timed out waiting for another ASR job to release the memory lock." >&2
    exit 1
  fi

  "$PYTHON_BIN" - "$audio_abs" "$model_path_abs" "$output_abs" "$ROOT_DIR" <<'PY'
import sys
import threading
import time

sys.path.insert(0, sys.argv[4])

import tqdm

from speechshield.speechshield import load_whisper_model


def progress(message):
    """Emit a machine-readable progress line consumed by /asr/process_stream."""
    print(f"PROGRESS: {message}", file=sys.stderr, flush=True)


class ReportingTqdm(tqdm.tqdm):
    """Replace Whisper's console bar with coarse progress events every 10%."""

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)
        self._frames = 0
        self._last_bucket = -1

    def update(self, n=1):
        super().update(n)
        # A disabled tqdm does not advance its own counter, so count here.
        self._frames += n
        if not self.total:
            return
        bucket = int(self._frames * 10 / self.total)
        if bucket > self._last_bucket:
            self._last_bucket = bucket
            progress(f"转写进度：{min(100, bucket * 10)}%（{self._frames}/{self.total} 帧）")


tqdm.tqdm = ReportingTqdm

audio, model_path, output_path = sys.argv[1:4]

# whisper.load_model() reads the fp16 checkpoint into heap memory and then
# builds a second fp32 copy of all weights (~2x).  The project helper assigns
# the fp16 tensors without copying and int8-quantizes Large models on CPU,
# keeping large-v3 within RAM and several times faster.
progress(f"正在准备 Whisper checkpoint：{model_path}")
stop_heartbeat = threading.Event()
started_at = time.monotonic()


def heartbeat():
    while not stop_heartbeat.wait(10):
        progress(f"仍在处理中… 已等待 {int(time.monotonic() - started_at)} 秒（加载模型或转写音频）。")


threading.Thread(target=heartbeat, daemon=True).start()
try:
    model = load_whisper_model(model_path, device="cpu")
    progress("模型已加载，开始转写音频（CPU 推理，首次加载可能较慢）。")
    result = model.transcribe(audio, task="transcribe", verbose=False)
finally:
    stop_heartbeat.set()
progress("转写完成，正在写出文本结果。")
text = (result.get("text") or "").strip()

if output_path:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")
    print(f"ASR transcript written to: {output_path}", file=sys.stderr)
else:
    print(text)
PY
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-models)
      set_action "download-models"
      shift
      ;;
    --download-audio)
      set_action "download-audio"
      shift
      ;;
    --train)
      set_action "train"
      shift
      ;;
    --speechshield)
      set_action "speechshield"
      shift
      ;;
    --asr)
      set_action "asr"
      shift
      ;;
    --model-dir)
      MODEL_DIR="${2:-}"
      shift 2
      ;;
    --audio-dir)
      AUDIO_DIR="${2:-}"
      shift 2
      ;;
    --audio)
      TEST_AUDIO="${2:-}"
      shift 2
      ;;
    --output)
      OUTPUT_PATH="${2:-}"
      shift 2
      ;;
    --model)
      ASR_MODEL_PATH="${2:-}"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT_PATH="${2:-}"
      shift 2
      ;;
    --labels)
      LABELS_PATH="${2:-}"
      shift 2
      ;;
    --epochs)
      EPOCHS="${2:-}"
      shift 2
      ;;
    --batch)
      BATCH="${2:-}"
      shift 2
      ;;
    --lr)
      LR="${2:-}"
      shift 2
      ;;
    --edge-threshold)
      EDGE_THRESHOLD="${2:-}"
      shift 2
      ;;
    --ner-threshold)
      NER_THRESHOLD="${2:-}"
      shift 2
      ;;
    --mask-buffer-ms)
      MASK_BUFFER_MS="${2:-}"
      shift 2
      ;;
    --noise-rms-factor)
      NOISE_RMS_FACTOR="${2:-}"
      shift 2
      ;;
    --beam-size)
      BEAM_SIZE="${2:-}"
      shift 2
      ;;
    --with-baseline)
      WITH_BASELINE="1"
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

cd "$ROOT_DIR"

if [[ "$ACTION" == "download-models" ]]; then
  download_models
elif [[ "$ACTION" == "download-audio" ]]; then
  download_audio
elif [[ "$ACTION" == "train" ]]; then
  train_speechshield
elif [[ "$ACTION" == "speechshield" ]]; then
  run_speechshield_comparison
elif [[ "$ACTION" == "asr" ]]; then
  run_asr
else
  usage >&2
  exit 2
fi
