"""
HTTP adapter for the algorithm_research_frontend contract.

Run from the repository root:

    python -m uvicorn speechshield.server:app --host 127.0.0.1 --port 8010

The front-end sends multipart/form-data with:
  - audio: uploaded audio file
  - method_id: "speechshield"
  - parameters: JSON string

The response contains text/json artifacts with HTTP URLs.
"""

from __future__ import annotations

import json
import os
import asyncio
import difflib
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .speechshield import SpeechShield, SpeechShieldConfig, join_words, release_memory


OUTPUT_ROOT = Path(os.environ.get("SPEECHSHIELD_OUTPUT_DIR", "/tmp/speechshield_results"))
DEFAULT_NER_CHECKPOINT = os.environ.get("SPEECHSHIELD_NER_CHECKPOINT")
DEFAULT_WHISPER_MODEL_DIR = os.environ.get("SPEECHSHIELD_WHISPER_MODEL_DIR", "./whisper_models")
MAX_UPLOAD_MB = float(os.environ.get("SPEECHSHIELD_MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
REPO_ROOT = Path(__file__).resolve().parents[1]
SS_SCRIPT = REPO_ROOT / "ss.sh"
ASR_MODEL_DIR = Path(os.environ.get("SPEECHSHIELD_WHISPER_MODEL_DIR", DEFAULT_WHISPER_MODEL_DIR))
ASR_MODELS = ("large-v3", "tiny")
ASR_TIMEOUT_SECONDS = int(os.environ.get("SPEECHSHIELD_ASR_TIMEOUT", str(30 * 60)))

app = FastAPI(title="SpeechShield adapter", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)
_ENGINE_CACHE: dict[tuple[Any, ...], SpeechShield] = {}


def _number(params: dict[str, Any], name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(params.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return value


def _config_from_params(params: dict[str, Any], checkpoint: str) -> SpeechShieldConfig:
    """Build a config from the form's method parameters (or JSON blob)."""
    return SpeechShieldConfig(
        ner_checkpoint=checkpoint,
        whisper_model_dir=os.environ.get("SPEECHSHIELD_WHISPER_MODEL_DIR", DEFAULT_WHISPER_MODEL_DIR),
        edge_threshold=_number(params, "edge_threshold", 0.8, 0.0, 1.0),
        ner_threshold=_number(params, "ner_threshold", 0.5, 0.0, 1.0),
        mask_buffer_ms=_number(params, "mask_buffer_ms", 100.0, 0.0, 1000.0),
        noise_rms_factor=_number(params, "noise_rms_factor", 1.0, 0.1, 3.0),
        beam_size=int(_number(params, "beam_size", 1, 1, 10)),
    )


def _merge_form_params(params: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Let both individual form fields and the JSON blob supply parameters.

    Individual fields are what the FastAPI interactive console exposes; the
    JSON blob is what the React frontend sends.
    """
    merged = dict(params)
    for name, value in values.items():
        if value is not None:
            merged[name] = value
    return merged


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _result_url(run_id: str, filename: str) -> str:
    return f"/results/{run_id}/{filename}"


def _find_asr_model(name: str) -> Path | None:
    """Resolve an ASR model name to a local Whisper checkpoint, like ss.sh does."""
    candidates = [
        ASR_MODEL_DIR / f"{name}.pt",
        ASR_MODEL_DIR / "whisper" / f"{name}.pt",
        REPO_ROOT / "whisper_models" / f"{name}.pt",
        REPO_ROOT / "whisper_models" / "whisper" / f"{name}.pt",
        REPO_ROOT / "models" / f"{name}.pt",
        REPO_ROOT / f"{name}.pt",
    ]
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else REPO_ROOT / candidate
        if path.is_file():
            return path
    return None


@app.get("/health")
def health() -> dict[str, str]:
    checkpoint_ok = bool(DEFAULT_NER_CHECKPOINT and Path(DEFAULT_NER_CHECKPOINT).is_file())
    return {
        "status": "ok",
        "ner_checkpoint": "ok" if checkpoint_ok else "missing",
        "cached_engines": str(len(_ENGINE_CACHE)),
        "asr_models": ",".join(name for name in ASR_MODELS if _find_asr_model(name)) or "missing",
    }


@app.get("/results/{run_id}/{filename}")
def result_file(run_id: str, filename: str) -> FileResponse:
    path = OUTPUT_ROOT / run_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail={"error": "Result file not found."})
    return FileResponse(path)


def _engine_key(cfg: SpeechShieldConfig) -> tuple[Any, ...]:
    return (
        cfg.edge_model,
        cfg.cloud_model,
        cfg.whisper_model_dir,
        cfg.ner_checkpoint,
        cfg.device,
        cfg.edge_threshold,
        cfg.ner_threshold,
        cfg.mask_buffer_ms,
        cfg.noise_rms_factor,
        cfg.entity_merge_gap_ms,
        cfg.recovery_delta,
        cfg.allow_untrained_ner,
        cfg.beam_size,
    )


def _get_engine(cfg: SpeechShieldConfig) -> SpeechShield:
    key = _engine_key(cfg)
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = SpeechShield(cfg)
    return _ENGINE_CACHE[key]


def _require_checkpoint() -> str:
    if not DEFAULT_NER_CHECKPOINT:
        raise RuntimeError(
            "SPEECHSHIELD_NER_CHECKPOINT is not set. Train the NER model first "
            "or export SPEECHSHIELD_NER_CHECKPOINT=/path/to/ckpt/ner.pt."
        )
    if not Path(DEFAULT_NER_CHECKPOINT).is_file():
        raise RuntimeError(f"NER checkpoint not found: {DEFAULT_NER_CHECKPOINT}")
    return DEFAULT_NER_CHECKPOINT


async def _save_upload(audio: UploadFile) -> str | JSONResponse:
    suffix = Path(audio.filename or "input.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        temp_path = tmp.name
        copied = 0
        while True:
            chunk = await audio.read(1024 * 1024)
            if not chunk:
                break
            copied += len(chunk)
            if copied > MAX_UPLOAD_BYTES:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
                return _error(413, f"Uploaded audio exceeds {MAX_UPLOAD_MB:g} MB.")
            tmp.write(chunk)
    return temp_path


def _extract_section(output: str, title: str) -> str:
    marker = f"=== {title} ==="
    start = output.find(marker)
    if start < 0:
        return ""
    start += len(marker)
    end = output.find("\n===", start)
    body = output[start:end if end >= 0 else None]
    return body.strip()


def _word_diff(cloud: str, recovered: str) -> str:
    if not cloud and not recovered:
        return "No cloud or recovered transcript was found."
    rows = list(difflib.ndiff(cloud.split(), recovered.split()))
    if not any(row.startswith(("- ", "+ ")) for row in rows):
        return "No token-level difference between cloud transcript and recovered transcript."
    return "\n".join(rows)


def _run_engine_pipeline(engine: SpeechShield, audio_path: str,
                         on_progress: Any = None) -> dict[str, Any]:
    """Run SpeechShield and always produce a Large-v3 transcript of the raw audio.

    The result panel compares the cloud transcript with the recovered one, so
    the cloud baseline must exist even when the edge threshold makes
    ``SpeechShield.process`` skip its own cloud pass.  The waveform is decoded
    once here and reused by the engine, and the cached Large-v3 checkpoint is
    shared with the masked-audio pass, so no extra model loads are paid.
    """
    waveform = engine.whisper_timestamped.load_audio(audio_path)
    cloud_words = engine.transcribe_cloud(
        waveform,
        16000,
        on_progress=on_progress,
        progress_label="Cloud baseline: Whisper-Large-v3 transcribing the original audio.",
    )
    result = engine.process(audio=waveform, on_progress=on_progress)
    result["cloud_baseline_transcript"] = join_words(cloud_words)
    # Return decoding buffers to the OS before the result files are written.
    release_memory()
    return result


def _ss_report_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Mirror the report summary printed by `ss.sh --speechshield`."""
    cfg = result.get("config", {})
    return {
        "offloaded": result.get("offloaded"),
        "avg_confidence": result.get("avg_confidence"),
        "masked_spans": result.get("masked_spans"),
        "detected_entities": result.get("local_entities"),
        "edge_model": cfg.get("resolved_edge_model"),
        "cloud_model": cfg.get("resolved_cloud_model"),
        "beam_size": cfg.get("beam_size"),
    }


def _ss_report_text(local: str, cloud: str, recovered: str, masked_cloud: str,
                    summary: dict[str, Any], log_lines: list[str]) -> str:
    """Reproduce the stdout blocks printed by `ss.sh --speechshield`."""
    sections = [
        ("Local ASR: Whisper-Tiny on raw audio", local),
        ("Cloud ASR: Whisper-Large-v3 on raw audio", cloud),
        ("SpeechShield: recovered transcript", recovered),
        ("SpeechShield: masked cloud transcript before recovery", masked_cloud),
        ("SpeechShield: report summary",
         json.dumps(summary, indent=2, ensure_ascii=False)),
    ]
    body = "\n\n".join(
        f"=== {title} ===\n{text}" for title, text in sections)
    log_text = "\n".join(log_lines).strip()
    return f"{log_text}\n\n{body}".strip() if log_text else body


def _artifact(run_id: str, kind: str, label: str, filename: str, content: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": kind,
        "label": label,
        "filename": filename,
        "url": _result_url(run_id, filename),
    }
    if content is not None:
        item["content"] = content
    return item


def _build_ss_artifacts(run_id: str, output_dir: Path, script_output: str) -> dict[str, Any]:
    local = _extract_section(script_output, "Local ASR: Whisper-Tiny on raw audio")
    cloud = _extract_section(script_output, "Cloud ASR: Whisper-Large-v3 on raw audio")
    recovered = _extract_section(script_output, "SpeechShield: recovered transcript")
    masked_cloud = _extract_section(script_output, "SpeechShield: masked cloud transcript before recovery")
    summary_text = _extract_section(script_output, "SpeechShield: report summary")
    diff_text = _word_diff(cloud, recovered)
    try:
        summary = json.loads(summary_text) if summary_text else {}
    except json.JSONDecodeError:
        summary = {"raw_summary": summary_text}
    report = {
        "local_tiny_transcript": local,
        "cloud_large_transcript": cloud,
        "recovered_transcript": recovered,
        "masked_cloud_transcript": masked_cloud,
        "cloud_vs_recovered_diff": diff_text,
        "summary": summary,
    }
    files = {
        "local_tiny_transcript.txt": local,
        "cloud_large_transcript.txt": cloud,
        "speechshield_recovered_transcript.txt": recovered,
        "cloud_vs_recovered_diff.txt": diff_text,
        "masked_cloud_transcript.txt": masked_cloud,
        "ss_output.log": script_output,
        "report.json": json.dumps(report, ensure_ascii=False, indent=2),
    }
    for filename, content in files.items():
        (output_dir / filename).write_text(content, encoding="utf-8")
    return {
        "message": "SpeechShield comparison completed with ss.sh.",
        "artifacts": [
            _artifact(run_id, "text", "Local transcript - Whisper-Tiny", "local_tiny_transcript.txt", local),
            _artifact(run_id, "text", "Cloud transcript - Whisper-Large-v3", "cloud_large_transcript.txt", cloud),
            _artifact(run_id, "text", "Recovered transcript - SpeechShield", "speechshield_recovered_transcript.txt", recovered),
            _artifact(run_id, "text", "Difference: cloud vs recovered", "cloud_vs_recovered_diff.txt", diff_text),
            _artifact(run_id, "text", "ss.sh processing output", "ss_output.log", script_output),
            _artifact(run_id, "json", "SpeechShield report", "report.json"),
        ],
    }


def _build_engine_artifacts(run_id: str, output_dir: Path,
                            result: dict[str, Any], log_lines: list[str]) -> dict[str, Any]:
    """Same comparison artifacts, built directly from the cached engine."""
    local = result.get("edge_transcript", "")
    # ``cloud_transcript`` is SpeechShield's masked-audio pass and is absent
    # when the edge threshold skips it; the comparison uses the Large-v3
    # transcript of the original audio, which is always produced.
    cloud = result.get("cloud_baseline_transcript") or ""
    masked_cloud = result.get("cloud_transcript") or ""
    recovered = result.get("transcript", "")
    diff_text = _word_diff(cloud, recovered)
    summary = _ss_report_summary(result)
    output_text = _ss_report_text(local, cloud, recovered, masked_cloud,
                                  summary, log_lines)
    files = {
        "transcript.txt": recovered,
        "report.json": json.dumps(result, ensure_ascii=False, indent=2),
        "local_tiny_transcript.txt": local,
        "cloud_large_transcript.txt": cloud,
        "masked_cloud_transcript.txt": masked_cloud,
        "speechshield_recovered_transcript.txt": recovered,
        "cloud_vs_recovered_diff.txt": diff_text,
        "ss_output.log": output_text,
    }
    for filename, content in files.items():
        (output_dir / filename).write_text(content, encoding="utf-8")
    return {
        "message": "SpeechShield filtering completed.",
        "artifacts": [
            _artifact(run_id, "text", "Recovered transcript", "transcript.txt", recovered),
            _artifact(run_id, "json", "Filtering report", "report.json"),
            _artifact(run_id, "text", "Local transcript - Whisper-Tiny", "local_tiny_transcript.txt", local),
            _artifact(run_id, "text", "Cloud transcript - Whisper-Large-v3", "cloud_large_transcript.txt", cloud),
            _artifact(run_id, "text", "Difference: cloud vs recovered", "cloud_vs_recovered_diff.txt", diff_text),
            _artifact(run_id, "text", "ss.sh output", "ss_output.log", output_text),
        ],
    }


@app.post("/process", response_model=None)
async def process(
    audio: UploadFile = File(...),
    method_id: str = Form("speechshield"),
    parameters: str = Form("{}"),
    edge_threshold: float | None = Form(None),
    ner_threshold: float | None = Form(None),
    mask_buffer_ms: float | None = Form(None),
    noise_rms_factor: float | None = Form(None),
    beam_size: int | None = Form(None),
):
    if method_id != "speechshield":
        return _error(400, "Unsupported method_id.")

    try:
        params = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        return _error(400, "parameters must be valid JSON.")
    if not isinstance(params, dict):
        return _error(400, "parameters must be a JSON object.")
    params = _merge_form_params(params, {
        "edge_threshold": edge_threshold,
        "ner_threshold": ner_threshold,
        "mask_buffer_ms": mask_buffer_ms,
        "noise_rms_factor": noise_rms_factor,
        "beam_size": beam_size,
    })

    try:
        cfg = _config_from_params(params, _require_checkpoint())
    except (RuntimeError, ValueError) as exc:
        return _error(400, str(exc))

    run_id = uuid.uuid4().hex
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    temp_path = await _save_upload(audio)
    if isinstance(temp_path, JSONResponse):
        return temp_path

    try:
        def run_pipeline() -> dict[str, Any]:
            engine = _get_engine(cfg)
            return _run_engine_pipeline(engine, temp_path, log_lines.append)

        log_lines: list[str] = []
        result = await asyncio.to_thread(run_pipeline)
    except Exception as exc:
        return _error(500, f"SpeechShield failed: {exc}")
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass

    return _build_engine_artifacts(run_id, output_dir, result, log_lines)


@app.post("/process_stream", response_model=None)
async def process_stream(
    audio: UploadFile = File(...),
    method_id: str = Form("speechshield"),
    parameters: str = Form("{}"),
    edge_threshold: float | None = Form(None),
    ner_threshold: float | None = Form(None),
    mask_buffer_ms: float | None = Form(None),
    noise_rms_factor: float | None = Form(None),
    beam_size: int | None = Form(None),
):
    """Stream progress while running the cached engine in a worker thread.

    Every method parameter accepted by the browser is honoured here.  The old
    implementation spawned `ss.sh --speechshield` per request, which reloaded
    3 GB of Whisper weights and transcribed the audio twice; the engine is now
    kept in `_ENGINE_CACHE` and the edge pass runs only once.
    """
    if method_id != "speechshield":
        return _error(400, "Unsupported method_id.")
    try:
        params = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        return _error(400, "parameters must be valid JSON.")
    if not isinstance(params, dict):
        return _error(400, "parameters must be a JSON object.")
    params = _merge_form_params(params, {
        "edge_threshold": edge_threshold,
        "ner_threshold": ner_threshold,
        "mask_buffer_ms": mask_buffer_ms,
        "noise_rms_factor": noise_rms_factor,
        "beam_size": beam_size,
    })

    try:
        cfg = _config_from_params(params, _require_checkpoint())
    except (RuntimeError, ValueError) as exc:
        return _error(400, str(exc))
    temp_path = await _save_upload(audio)
    if isinstance(temp_path, JSONResponse):
        return temp_path

    run_id = uuid.uuid4().hex
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    async def events():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        log_lines: list[str] = []

        def log(line: str) -> None:
            clean = str(line).strip()
            if not clean:
                return
            log_lines.append(clean)
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "log", "line": clean})

        initial = f"Using beam size {cfg.beam_size}; first run loads the Whisper checkpoints from disk."
        log_lines.append(initial)
        yield json.dumps({"type": "log", "line": initial}, ensure_ascii=False) + "\n"

        async def work() -> None:
            try:
                engine = await asyncio.to_thread(_get_engine, cfg)
                log("Engine ready. Running the Large-v3 cloud baseline and Whisper-Tiny entity detection.")
                result = await asyncio.to_thread(_run_engine_pipeline, engine, temp_path, log)
                log("Pipeline finished; writing result files.")
                payload = _build_engine_artifacts(run_id, output_dir, result, log_lines)
                output_artifact = next(
                    (item for item in payload["artifacts"]
                     if item["filename"] == "ss_output.log"), None)
                output_text = (output_artifact or {}).get("content", "")
                start = output_text.find("=== ")
                if start >= 0:
                    for line in output_text[start:].splitlines():
                        await queue.put({"type": "log", "line": line})
                await queue.put({"type": "result", "result": payload})
            except Exception as exc:
                await queue.put({"type": "error", "error": f"SpeechShield failed: {exc}"})
            finally:
                await queue.put(None)

        task = asyncio.create_task(work())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            if not task.done():
                task.cancel()
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering": "no",
                                      "Cache-Control": "no-cache"})


PROGRESS_PREFIX = "PROGRESS:"


def _asr_request_config(method_id: str, parameters: str) -> tuple[str, Path] | JSONResponse:
    """Validate the shared ASR request fields used by both endpoints."""
    if method_id != "asr":
        return _error(400, "Unsupported method_id.")
    try:
        params = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        return _error(400, "parameters must be valid JSON.")
    if not isinstance(params, dict):
        return _error(400, "parameters must be a JSON object.")

    model_name = str(params.get("model", "tiny"))
    if model_name not in ASR_MODELS:
        return _error(400, f"Unsupported ASR model: {model_name}.")

    checkpoint = _find_asr_model(model_name)
    if checkpoint is None:
        return _error(
            400,
            f"缺少 Whisper {model_name} 模型。请先运行 ./ss.sh --download-models，"
            f"或把 {model_name}.pt 放入 Whisper 模型目录。",
        )
    return model_name, checkpoint


def _asr_transcript(transcript_path: Path, stdout: bytes) -> str:
    if transcript_path.is_file():
        text = transcript_path.read_text(encoding="utf-8").strip()
    else:
        text = stdout.decode("utf-8", errors="replace").strip()
    transcript_path.write_text(text + ("\n" if text else ""), encoding="utf-8")
    return text


def _asr_output_text(log_lines: list[str], stdout: bytes, text: str) -> str:
    """Combine everything `ss.sh --asr` printed with its final transcript."""
    lines: list[str] = []
    for raw in log_lines:
        line = raw
        if line.startswith(PROGRESS_PREFIX):
            line = line[len(PROGRESS_PREFIX):].strip()
        if line:
            lines.append(line)
    stdout_text = stdout.decode("utf-8", errors="replace").strip()
    body = f"=== ASR transcript ===\n{text}"
    if stdout_text and stdout_text != text:
        body += f"\n\n=== ss.sh stdout ===\n{stdout_text}"
    log_text = "\n".join(lines).strip()
    return f"{log_text}\n\n{body}".strip() if log_text else body


def _asr_payload(run_id: str, model_name: str, text: str,
                 output_text: str | None = None) -> dict[str, Any]:
    artifacts = [
        _artifact(run_id, "text", "转写文本 / transcript", "transcript.txt", text),
    ]
    if output_text:
        artifacts.append(
            _artifact(run_id, "text", "ss.sh output", "ss_output.log", output_text))
    return {
        "message": f"Automatic speech recognition completed with Whisper-{model_name}.",
        "artifacts": artifacts,
    }


def _asr_command(temp_path: Path, checkpoint: Path, transcript_path: Path) -> list[str]:
    return [
        str(SS_SCRIPT), "--asr",
        "--audio", str(temp_path),
        "--model", str(checkpoint),
        "--output", str(transcript_path),
    ]


@app.post("/asr/process", response_model=None)
async def asr_process(
    audio: UploadFile = File(...),
    method_id: str = Form("asr"),
    parameters: str = Form("{}"),
):
    """Transcribe uploaded audio by invoking `ss.sh --asr --audio <file>`.

    The transcript is returned as a text artifact with inline `content` so the
    web result panel can display it, and is also written to transcript.txt for
    download.  Only the uploaded file is used; the original filename is never
    passed to the shell.
    """
    config = _asr_request_config(method_id, parameters)
    if isinstance(config, JSONResponse):
        return config
    model_name, checkpoint = config

    temp_path = await _save_upload(audio)
    if isinstance(temp_path, JSONResponse):
        return temp_path

    run_id = uuid.uuid4().hex
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcript.txt"

    try:
        process = await asyncio.create_subprocess_exec(
            *_asr_command(temp_path, checkpoint, transcript_path),
            cwd=str(REPO_ROOT),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=ASR_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            return _error(
                504,
                f"自动语音识别超时（超过 {ASR_TIMEOUT_SECONDS} 秒）。"
                "请尝试更短的音频或 Tiny 模型。",
            )
    except OSError as exc:
        return _error(500, f"无法启动 ss.sh --asr：{exc}")
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass

    stderr_text = stderr.decode("utf-8", errors="replace").strip()
    if process.returncode != 0:
        return _error(500, f"ss.sh --asr 执行失败：{stderr_text[-500:] or 'unknown error'}")

    text = _asr_transcript(transcript_path, stdout)
    output_text = _asr_output_text(stderr_text.splitlines(), stdout, text)
    return _asr_payload(run_id, model_name, text, output_text)


@app.post("/asr/process_stream", response_model=None)
async def asr_process_stream(
    audio: UploadFile = File(...),
    method_id: str = Form("asr"),
    parameters: str = Form("{}"),
):
    """Same ASR request, streamed as NDJSON progress events for the web page.

    `ss.sh --asr` prints `PROGRESS: ...` lines on stderr at each stage (and
    every 10% of frames while decoding).  They are relayed as `{"type":"log"}`
    events, followed by a single `{"type":"result"}` or `{"type":"error"}`.
    """
    config = _asr_request_config(method_id, parameters)
    if isinstance(config, JSONResponse):
        return config
    model_name, checkpoint = config

    temp_path = await _save_upload(audio)
    if isinstance(temp_path, JSONResponse):
        return temp_path

    run_id = uuid.uuid4().hex
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcript.txt"

    async def events():
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        log_lines: list[str] = []
        started = f"音频已上传，开始识别（Whisper-{model_name}，{checkpoint.name}）。"
        log_lines.append(started)
        yield json.dumps({"type": "log", "line": started}, ensure_ascii=False) + "\n"

        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                *_asr_command(temp_path, checkpoint, transcript_path),
                cwd=str(REPO_ROOT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            error = f"无法启动 ss.sh --asr：{exc}"
            log_lines.append(error)
            yield json.dumps({"type": "error", "error": error}, ensure_ascii=False) + "\n"
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            return

        async def pump() -> None:
            try:
                async with asyncio.timeout(ASR_TIMEOUT_SECONDS):
                    async for raw in process.stderr:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        log_lines.append(line)
                        message = (line[len(PROGRESS_PREFIX):].strip()
                                   if line.startswith(PROGRESS_PREFIX) else line)
                        if message:
                            await queue.put({"type": "log", "line": message})
                    stdout = await process.stdout.read()
                    returncode = await process.wait()
                if returncode != 0:
                    detail = "\n".join(log_lines[-8:])[-500:] or "unknown error"
                    await queue.put({"type": "error", "error": f"ss.sh --asr 执行失败：{detail}"})
                else:
                    text = _asr_transcript(transcript_path, stdout)
                    output_text = _asr_output_text(log_lines, stdout, text)
                    await queue.put({"type": "log", "line": "=== ASR transcript ==="})
                    for line in text.splitlines():
                        await queue.put({"type": "log", "line": line})
                    await queue.put({
                        "type": "result",
                        "result": _asr_payload(run_id, model_name, text, output_text),
                    })
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                await queue.put({
                    "type": "error",
                    "error": f"自动语音识别超时（超过 {ASR_TIMEOUT_SECONDS} 秒）。请尝试更短的音频或 Tiny 模型。",
                })
            except Exception as exc:
                await queue.put({"type": "error", "error": f"ASR 处理失败：{exc}"})
            finally:
                await queue.put(None)

        task = asyncio.create_task(pump())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            if not task.done():
                task.cancel()
            if process.returncode is None:
                process.kill()
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering": "no",
                                      "Cache-Control": "no-cache"})
