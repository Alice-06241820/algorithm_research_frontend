"""
SpeechShield -- reference implementation
Paper: "Safeguarding Privacy in Edge Speech Understanding with Tiny Foundation Models"
       (Benazir & Lin, SEC'25). Code released with the paper: https://github.com/afsara-ben/whisper-ner

Pipeline (paper Figure 2):
  1. On-device Whisper-Tiny decodes tokens + word-level timestamps (cross-attention + DTW)
  2. A tiny BiLSTM classifies each decoded token as entity / non-entity  (paper Sec.4)
  3. Entity time spans are replaced with white noise (+/-100 ms buffer) (paper Sec.4.2/6)
  4. Masked speech is decoded by Whisper-Large-v3 as the cloud-side ASR
  5. Local entity segments are merged with the cloud transcript using
     confidence-score based recovery                                  (paper Sec.5.3)

Optional: edge threshold -- if the mean token confidence of the on-device
model is above `edge_threshold`, the input is processed fully on-device
(paper Sec.6 / Table 5; 0.8-0.9 is the empirically optimal range).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import tempfile
import threading
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

WHISPER_VOCAB_SIZE = 51865  # Whisper multilingual vocabulary size (paper Sec.4.3)
REPO_ROOT = Path(__file__).resolve().parents[1]


def configure_threads() -> int:
    """Use all available CPU cores for inference (PyTorch often defaults to 2).

    A short audio file should not spend most of its time waiting on idle cores.
    Override with SPEECHSHIELD_NUM_THREADS when running several jobs at once.
    """
    requested = os.environ.get("SPEECHSHIELD_NUM_THREADS")
    if requested:
        count = max(1, int(requested))
    else:
        count = min(4, os.cpu_count() or 1)
    if count != torch.get_num_threads():
        torch.set_num_threads(count)
    return count


# Whisper checkpoints are loaded from disk once per process.  Loading large-v3
# as fp32 takes ~90s on a CPU host and needs ~6 GB of RAM, so a second load is a
# pure waste of time.  On CPU we instead keep the fp16 checkpoint in fp32 form
# only layer-by-layer while quantizing its linear layers to int8.
_WHISPER_MODEL_CACHE: dict[tuple[Any, ...], Any] = {}
_WHISPER_LOAD_LOCK = threading.Lock()


def release_memory() -> None:
    """Return freed Python/PyTorch heap blocks to the OS on glibc systems."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _quantization_requested(model_name: str, path: str) -> bool:
    """SPEECHSHIELD_QUANTIZE=auto|1|0; auto quantizes only Large checkpoints."""
    setting = os.environ.get("SPEECHSHIELD_QUANTIZE", "auto").strip().lower()
    if setting in {"0", "false", "no", "off"}:
        return False
    if setting in {"1", "true", "yes", "on"}:
        return True
    if "large" in Path(str(model_name)).name.lower():
        return True
    try:
        return os.path.getsize(path) > 500 * 1024 * 1024
    except OSError:
        return False


def _meta_whisper(dims):
    """Build the architecture without allocating its 3-6 GB of weights."""
    import whisper

    original_to_sparse = torch.Tensor.to_sparse

    def _to_sparse(self, *args, **kwargs):
        # The meta device has no sparse kernel.  The real alignment buffer is
        # rebuilt by _materialize_meta_buffers() after the weights are assigned.
        if self.is_meta:
            return torch.empty(self.shape, device="meta")
        return original_to_sparse(self, *args, **kwargs)

    torch.Tensor.to_sparse = _to_sparse
    try:
        with torch.device("meta"):
            return whisper.model.Whisper(dims)
    finally:
        torch.Tensor.to_sparse = original_to_sparse


def _materialize_meta_buffers(model, dims) -> None:
    """Create the non-persistent buffers that are absent from the checkpoint."""
    for module in model.modules():
        for name, buffer in list(module.named_buffers(recurse=False)):
            if not buffer.is_meta:
                continue
            if name == "mask":
                size = buffer.shape[0]
                module._buffers[name] = torch.empty(size, size).fill_(
                    -float("inf")).triu_(1)
            elif name == "alignment_heads":
                heads = torch.zeros(dims.n_text_layer, dims.n_text_head,
                                    dtype=torch.bool)
                heads[dims.n_text_layer // 2:] = True
                module._buffers[name] = heads.to_sparse()
            else:
                raise RuntimeError(f"Cannot materialize unknown meta buffer: {name}")


def _quantize_linear(module):
    """Dynamically quantize one fp16/fp32 Linear layer to int8."""
    from torch.ao.quantization import default_dynamic_qconfig

    observer = default_dynamic_qconfig.weight()
    observer(module.weight)
    scale, zero_point = observer.calculate_qparams()
    qweight = torch.quantize_per_tensor(
        module.weight.float(), scale, zero_point, torch.qint8)
    bias = module.bias.float() if module.bias is not None else None
    qlinear = torch.ao.nn.quantized.dynamic.Linear(
        module.in_features, module.out_features,
        bias_=bias is not None, dtype=torch.qint8)
    qlinear.set_weight_bias(qweight, bias)
    return qlinear.eval()


def _quantize_whisper_linears(module) -> None:
    """Replace Whisper's Linear subclasses with int8 dynamic modules."""
    import whisper

    linear_type = getattr(whisper.model, "Linear", torch.nn.Linear)
    for name, child in module.named_children():
        if type(child) is linear_type:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                setattr(module, name, _quantize_linear(child))
        else:
            _quantize_whisper_linears(child)


def _load_quantized_whisper(path: str, device: str):
    """Fast, low-memory CPU load: fp16 checkpoint -> int8 linear weights.

    The old path copied the whole fp16 checkpoint into a freshly allocated
    fp32 model (~120 s and a ~6 GB model).  Here the architecture is built on
    the meta device, the checkpoint tensors are assigned without copying, and
    each linear layer is quantized to int8 in place, so fp16 pages are released
    as we go.  Decoding then needs roughly half the RAM and is several times
    faster on CPUs with AVX512-VNNI.
    """
    import whisper

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    try:
        dims = whisper.model.ModelDimensions(**checkpoint["dims"])
        model = _meta_whisper(dims)
        model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    finally:
        del checkpoint
    _materialize_meta_buffers(model, dims)
    _quantize_whisper_linears(model)
    # Remaining fp16 tensors (embeddings, convolutions, layer norms) are small;
    # converting them keeps the existing fp32 CPU kernels working.
    model = model.float().to(device).eval()
    release_memory()
    return model


def _load_fp32_whisper(model_name: str, device: str,
                       download_root: Optional[str], path: str):
    """Previous loader, used for Tiny/CUDA or when quantization is disabled."""
    import whisper

    if device != "cpu" or not os.path.isfile(path):
        return whisper.load_model(model_name, device=device,
                                  download_root=download_root)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True,
                                mmap=True)
    except (RuntimeError, ValueError):
        return whisper.load_model(path, device=device,
                                  download_root=download_root)
    model = whisper.model.Whisper(
        whisper.model.ModelDimensions(**checkpoint["dims"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    release_memory()
    return model.to(device).eval()


def load_whisper_model(model_name: str, device: Optional[str] = None,
                       download_root: Optional[str] = None):
    """Load a Whisper checkpoint with a small memory footprint.

    On CPU, Large checkpoints are int8-quantized by default (see
    SPEECHSHIELD_QUANTIZE).  Tiny checkpoints keep full precision because the
    edge model's confidence scores drive the threshold decision.
    """
    import whisper

    configure_threads()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    path = resolve_whisper_model(model_name, download_root)
    quantize = (
        device == "cpu"
        and os.path.isfile(path)
        and _quantization_requested(model_name, path)
    )
    key = (model_name, str(device), str(download_root), quantize)
    with _WHISPER_LOAD_LOCK:
        if key in _WHISPER_MODEL_CACHE:
            return _WHISPER_MODEL_CACHE[key]

        if quantize:
            try:
                model = _load_quantized_whisper(path, device)
            except Exception as exc:
                print(f"warning: int8 Whisper quantization failed ({exc}); "
                      f"falling back to fp32 weights.", file=sys.stderr, flush=True)
                release_memory()
                model = _load_fp32_whisper(model_name, device, download_root, path)
        else:
            model = _load_fp32_whisper(model_name, device, download_root, path)
        _WHISPER_MODEL_CACHE[key] = model
        return model



# --------------------------------------------------------------------------- #
# Configuration (paper hyper-parameters)
# --------------------------------------------------------------------------- #
@dataclass
class SpeechShieldConfig:
    edge_model: str = "tiny"            # on-device tiny FM (39M params)
    cloud_model: str = "large-v3"       # paper cloud-side ASR for masked audio
    whisper_model_dir: Optional[str] = os.environ.get("SPEECHSHIELD_WHISPER_MODEL_DIR")
    ner_checkpoint: Optional[str] = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    edge_threshold: float = 0.8         # paper Sec.7.5: 0.8-0.9 optimal; low end favours local fast path
    ner_threshold: float = 0.5          # sigmoid threshold of the entity classifier
    mask_buffer_ms: float = 100.0       # +/-100 ms buffer around entity spans (paper Sec.6)
    noise_rms_factor: float = 1.0       # white-noise amplitude relative to speech RMS
    entity_merge_gap_ms: float = 50.0   # merge entity words separated by tiny gaps
    recovery_delta: float = 0.0         # delta bias towards edge tokens (paper Sec.5.3)
    allow_untrained_ner: bool = False   # demos/tests only; production should fail fast
    beam_size: int = 1                  # greedy by default; 5 = paper setting, ~4x slower on CPU


def resolve_whisper_model(model_name: str, model_dir: Optional[str]) -> str:
    if model_name.endswith(".pt") or os.path.isabs(model_name) or model_name.startswith(("./", "../")):
        return model_name
    search_roots = []
    if model_dir:
        search_roots.append(Path(model_dir))
    search_roots.extend([
        REPO_ROOT / "models",
        REPO_ROOT / "whisper_models",
        REPO_ROOT / "whisper-models",
        REPO_ROOT,
        Path.cwd() / "models",
        Path.cwd() / "whisper_models",
        Path.cwd() / "whisper-models",
        Path.cwd(),
    ])
    seen: set[Path] = set()
    for root in search_roots:
        for candidate in (root / f"{model_name}.pt", root / "whisper" / f"{model_name}.pt"):
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return str(candidate)
    return model_name


# --------------------------------------------------------------------------- #
# Data types
@dataclass
class Word:
    text: str
    start: float          # seconds
    end: float            # seconds
    prob: float           # confidence score (avg token probability within the word)


@dataclass
class Segment:
    text: str
    start: float
    end: float
    confidence: float
    source: str           # "edge" or "cloud"
    is_entity: bool = False


# --------------------------------------------------------------------------- #
# 1. Timestamped decoding (Whisper cross-attention + DTW word timestamps)
# --------------------------------------------------------------------------- #
def _group_tokens_into_words(token_ids: List[int], tokenizer) -> List[List[int]]:
    """Group a Whisper token-id sequence into words.

    English Whisper BPE: a token whose decoded text starts with a space begins
    a new word.  Special tokens (timestamps, eot, sot ...) are skipped.
    """
    groups: List[List[int]] = []
    cur: List[int] = []
    for tid in token_ids:
        piece = tokenizer.decode([tid])
        if piece.startswith("<"):            # special / timestamp token
            continue
        if piece.startswith(" ") or not cur:
            if cur:
                groups.append(cur)
            cur = [tid]
        else:
            cur.append(tid)
    if cur:
        groups.append(cur)
    return groups


def model_tokenizer(model, language: str = "en"):
    if hasattr(model, "tokenizer"):
        return model.tokenizer
    import whisper
    return whisper.tokenizer.get_tokenizer(
        multilingual=getattr(model, "is_multilingual", True),
        language=language,
        task="transcribe",
    )


def _word_confidence(word: dict) -> float:
    """whisper-timestamped uses 'confidence'; older versions use 'probability'."""
    for key in ("confidence", "probability"):
        if key in word and word[key] is not None:
            try:
                return float(word[key])
            except (TypeError, ValueError):
                pass
    return 1.0


def transcribe_words(model, audio, language: str = "en", beam_size: int = 1,
                     progress_label: Optional[str] = None,
                     on_progress: Optional[Callable[[str], None]] = None) -> Tuple[List[Word], List[List[int]]]:
    """Run a Whisper model and return (word list, per-word token-id groups).

    `audio` may be a path or a float32 16 kHz numpy array (whisper-timestamped
    handles both).  Word-level timestamps come from cross-attention scores
    aligned with DTW -- the same mechanism described in paper Sec.2.1.
    """
    import whisper_timestamped

    if progress_label:
        print(progress_label, file=sys.stderr, flush=True)
        if on_progress:
            on_progress(progress_label)
    with torch.inference_mode():
        result = whisper_timestamped.transcribe(
            model, audio, language=language, beam_size=beam_size,
        )
    words: List[Word] = []
    groups: List[List[int]] = []
    tokenizer = model_tokenizer(model, language)
    for seg in result["segments"]:
        seg_words = seg.get("words", [])
        seg_groups = _group_tokens_into_words(seg["tokens"], tokenizer)
        # align (whisper-timestamped may merge/split slightly differently)
        n = min(len(seg_words), len(seg_groups))
        for i in range(n):
            w = seg_words[i]
            words.append(Word(text=w["text"], start=float(w["start"]),
                              end=float(w["end"]),
                              prob=_word_confidence(w)))
            groups.append(seg_groups[i])
        # any unmatched predicted words still carry timing info -> keep, label 0
        for w in seg_words[n:]:
            words.append(Word(text=w["text"], start=float(w["start"]),
                              end=float(w["end"]),
                              prob=_word_confidence(w)))
            groups.append([])
    return words, groups


# --------------------------------------------------------------------------- #
# 2. Lightweight token->entity classifier (paper Sec.4.3)
#    Embedding(51865->128) + 3-layer BiLSTM(hidden=128) + FC.
#    BCEWithLogitsLoss, AdamW(lr=1e-3), batch 4, 10 epochs, threshold 0.5.
# --------------------------------------------------------------------------- #
class TokenNER(nn.Module):
    def __init__(self, vocab_size: int = WHISPER_VOCAB_SIZE,
                 hidden: int = 128, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(2 * hidden, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T) long -> logits (B, T)."""
        out, _ = self.lstm(self.emb(tokens))
        return self.fc(out).squeeze(-1)

    @torch.no_grad()
    def predict(self, token_ids: List[int], device: str,
                threshold: float = 0.5) -> Tuple[List[int], np.ndarray]:
        self.eval()
        if len(token_ids) == 0:
            return [], np.array([])
        t = torch.tensor([token_ids], dtype=torch.long, device=device)
        probs = torch.sigmoid(self.forward(t))[0].cpu().numpy()
        return (probs > threshold).astype(int).tolist(), probs


# --------------------------------------------------------------------------- #
# 3. Timestamp based masking (paper Sec.4.2 / Fig.3)
# --------------------------------------------------------------------------- #
def entity_spans(words: List[Word], word_labels: List[int],
                 merge_gap_ms: float = 50.0) -> List[Tuple[float, float]]:
    """Merge consecutive entity words into [start, end] spans to be masked."""
    spans: List[List[float]] = []
    for w, lab in zip(words, word_labels):
        if lab != 1:
            continue
        if spans and (w.start - spans[-1][1]) * 1000.0 <= merge_gap_ms:
            spans[-1][1] = w.end
        else:
            spans.append([w.start, w.end])
    return [(s, e) for s, e in spans]


def mask_audio(audio: np.ndarray, sr: int, spans: List[Tuple[float, float]],
               buffer_ms: float = 100.0, noise_rms_factor: float = 1.0) -> np.ndarray:
    """Replace each span (expanded by +/-buffer_ms) with white noise.

    White noise is the empirically best mask (paper Sec.3.1 / Sec.7.5): the
    cloud LM recovers well from it, whereas silence makes the cloud model
    hallucinate and stop after the first silent span.
    """
    out = audio.astype(np.float32).copy()
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2) + 1e-12))
    for (s, e) in spans:
        a = max(0, int((s - buffer_ms / 1000.0) * sr))
        b = min(len(out), int((e + buffer_ms / 1000.0) * sr))
        if b <= a:
            continue
        out[a:b] = np.random.uniform(-1.0, 1.0, b - a).astype(np.float32) \
            * rms * noise_rms_factor
    return out


# --------------------------------------------------------------------------- #
# 4. Confidence-score based transcript recovery (paper Sec.5.3, Fig.4)
# --------------------------------------------------------------------------- #
def confidence_recovery(edge_segments: List[Segment],
                        cloud_segments: List[Segment],
                        delta: float = 0.0) -> List[Segment]:
    """Merge edge (local) and cloud predictions and pick the best tokens.

    Rules (paper Sec.5.3):
      * merge & sort all segments by start time;
      * overlapping consecutive segments are in conflict -> keep one;
      * if one side is a locally saved *entity* segment, keep it unconditionally
        (whatever the cloud predicted there is a pseudo-entity, by construction
        wrong -- the real content was masked away);
      * otherwise keep the segment with the higher confidence, but only switch
        to a challenger if its confidence exceeds the incumbent's by `delta`.
    """
    merged = sorted(edge_segments + cloud_segments,
                    key=lambda s: (s.start, s.end))
    kept: List[Segment] = []
    for seg in merged:
        if kept and seg.start < kept[-1].end - 1e-6:        # overlap -> conflict
            prev = kept[-1]
            if prev.is_entity and prev.source == "edge":
                continue                                     # keep local entity
            if seg.is_entity and seg.source == "edge":
                kept[-1] = seg
            elif seg.confidence > prev.confidence + delta:
                kept[-1] = seg
            # else: drop the challenger
        else:
            kept.append(seg)
    return kept


def join_segments(segments: List[Segment]) -> str:
    return format_transcript_tokens(s.text for s in segments)


def word_to_dict(word: Word, is_entity: bool | None = None,
                 token_ids: Optional[List[int]] = None,
                 ner_prob: Optional[float] = None) -> dict:
    rec = {
        "text": word.text,
        "start": word.start,
        "end": word.end,
        "confidence": word.prob,
    }
    if is_entity is not None:
        rec["is_entity"] = is_entity
    if token_ids is not None:
        rec["token_ids"] = token_ids
    if ner_prob is not None:
        rec["ner_probability"] = ner_prob
    return rec


def segment_to_dict(segment: Segment) -> dict:
    return {
        "text": segment.text,
        "start": segment.start,
        "end": segment.end,
        "confidence": segment.confidence,
        "source": segment.source,
        "is_entity": segment.is_entity,
    }


# --------------------------------------------------------------------------- #
# 5. End-to-end SpeechShield engine
# --------------------------------------------------------------------------- #
class SpeechShield:
    def __init__(self, cfg: SpeechShieldConfig,
                 cloud_asr: Optional[Callable[[np.ndarray, int], List[Word]]] = None,
                 edge_model=None, cloud_model=None):
        """`edge_model` / `cloud_model` accept already-loaded Whisper models so
        callers that already hold them (e.g. baseline comparisons) do not pay
        for a second copy of the weights in memory.
        """
        import whisper_timestamped
        self.whisper_timestamped = whisper_timestamped
        self.cfg = cfg
        self.device = cfg.device
        self.edge = edge_model if edge_model is not None else load_whisper_model(
            cfg.edge_model, device=self.device, download_root=cfg.whisper_model_dir,
        )
        self.ner = TokenNER().to(self.device)
        if cfg.ner_checkpoint and os.path.exists(cfg.ner_checkpoint):
            self.ner.load_state_dict(torch.load(cfg.ner_checkpoint,
                                                map_location=self.device))
        elif cfg.allow_untrained_ner:
            print("warning: running SpeechShield with randomly initialized NER")
        else:
            raise FileNotFoundError(
                "SpeechShield requires a trained NER checkpoint. Set "
                "SPEECHSHIELD_NER_CHECKPOINT or pass SpeechShieldConfig."
                "ner_checkpoint to an existing ckpt/ner.pt file."
            )
        self._cloud = cloud_model
        self._cloud_asr = cloud_asr       # optional pluggable cloud (e.g. an API)

    # -- cloud is loaded lazily: pure on-device operation never needs it ----
    @property
    def cloud(self):
        if self._cloud_asr is not None:
            return None
        if self._cloud is None:
            self._cloud = load_whisper_model(
                self.cfg.cloud_model, device=self.device,
                download_root=self.cfg.whisper_model_dir,
            )
        return self._cloud

    def transcribe_cloud(self, masked_audio: np.ndarray, sr: int,
                         on_progress: Optional[Callable[[str], None]] = None,
                         progress_label: str = "SpeechShield cloud pass: Whisper-Large-v3 transcribing masked audio.") -> List[Word]:
        if self._cloud_asr is not None:
            return self._cloud_asr(masked_audio, sr)
        if on_progress:
            on_progress("Loading cloud ASR model (first run loads the checkpoint from disk).")
        words, _ = transcribe_words(
            self.cloud,
            masked_audio,
            beam_size=self.cfg.beam_size,
            progress_label=progress_label,
            on_progress=on_progress,
        )
        return words

    # ------------------------------------------------------------------ #
    def process(self, audio_path: Optional[str] = None, *,
                audio: Optional[np.ndarray] = None,
                words: Optional[List[Word]] = None,
                groups: Optional[List[List[int]]] = None,
                on_progress: Optional[Callable[[str], None]] = None,
                free_edge: bool = False) -> dict:
        """Run the full pipeline.

        Callers that already decoded the audio with the edge model (e.g. the
        CLI comparison that prints a local baseline) can pass ``audio``,
        ``words`` and ``groups`` so the tiny model is not run twice.
        ``on_progress`` receives human-readable status lines for streaming UIs.
        ``free_edge`` releases the tiny model after detection; use it only for
        one-shot CLI runs, since the engine can no longer run another edge pass.
        """
        cfg = self.cfg
        if audio is None:
            if audio_path is None:
                raise ValueError("process() needs either audio_path or audio.")
            audio = self.whisper_timestamped.load_audio(audio_path)  # 16 kHz float32
        sr = 16000

        # (1)+(2) on-device tokens, timestamps and entity labels
        if words is None or groups is None:
            words, groups = transcribe_words(
                self.edge,
                audio,
                beam_size=cfg.beam_size,
                progress_label="SpeechShield edge pass: Whisper-Tiny finding words, timestamps, and entity candidates.",
                on_progress=on_progress,
            )
        token_ids = [tid for g in groups for tid in g]
        tok_labels, tok_probs = self.ner.predict(token_ids, self.device,
                                                 cfg.ner_threshold)
        word_labels: List[int] = []
        off = 0
        for g in groups:
            labs = tok_labels[off:off + len(g)]
            off += len(g)
            word_labels.append(1 if any(labs) else 0)
        avg_conf = float(np.mean([w.prob for w in words])) if words else 0.0
        word_ner_probs: List[float] = []
        off = 0
        for g in groups:
            probs = tok_probs[off:off + len(g)]
            off += len(g)
            word_ner_probs.append(float(np.max(probs)) if len(probs) else 0.0)

        edge_transcript = join_words(words)
        spans = entity_spans(words, word_labels, cfg.entity_merge_gap_ms)
        local_entities = [Segment(text=w.text, start=w.start, end=w.end,
                                  confidence=w.prob, source="edge", is_entity=True)
                          for w, lab in zip(words, word_labels) if lab == 1]
        edge_words = [
            word_to_dict(w, lab == 1, g, prob)
            for w, lab, g, prob in zip(words, word_labels, groups, word_ner_probs)
        ]
        base_report = {
            "edge_transcript": edge_transcript,
            "cloud_transcript": None,
            "avg_confidence": avg_conf,
            "masked_spans": spans,
            "detected_entities": [segment_to_dict(s) for s in local_entities],
            "edge_words": edge_words,
            "cloud_words": [],
            "recovered_segments": [],
            "config": {
                **asdict(cfg),
                "resolved_edge_model": resolve_whisper_model(
                    cfg.edge_model, cfg.whisper_model_dir),
                "resolved_cloud_model": resolve_whisper_model(
                    cfg.cloud_model, cfg.whisper_model_dir),
            },
        }

        # edge-threshold optimization (paper Sec.6): trust the tiny FM entirely
        if avg_conf >= cfg.edge_threshold:
            if on_progress:
                on_progress(f"Average confidence {avg_conf:.3f} >= edge threshold "
                            f"{cfg.edge_threshold:g}; skipping cloud ASR entirely.")
            local_segments = [
                Segment(text=w.text, start=w.start, end=w.end,
                        confidence=w.prob, source="edge", is_entity=(lab == 1))
                for w, lab in zip(words, word_labels)
            ]
            return {
                **base_report,
                "transcript": edge_transcript,
                "offloaded": False,
                "masked_spans": [],
                "recovered_segments": [segment_to_dict(s) for s in local_segments],
                "local_entities": [s.text for s in local_entities],
            }

        # (3) mask entity spans, remember local entity segments
        if free_edge:
            # Large-v3 needs ~3 GB on a CPU host; do not keep Tiny resident too.
            self.edge = None
        if on_progress:
            on_progress(f"Masking {len(spans)} entity span(s) before cloud ASR.")
        masked = mask_audio(audio, sr, spans, cfg.mask_buffer_ms,
                            cfg.noise_rms_factor)

        # (4) cloud inference on sanitized speech
        cloud_words = self.transcribe_cloud(masked, sr, on_progress=on_progress)
        cloud_segments = [Segment(text=w.text, start=w.start, end=w.end,
                                  confidence=w.prob, source="cloud")
                          for w in cloud_words]

        # (5) confidence-score based recovery
        recovered = confidence_recovery(local_entities, cloud_segments,
                                        cfg.recovery_delta)
        cloud_transcript = join_words(cloud_words)
        return {
            **base_report,
            "transcript": join_segments(recovered),
            "offloaded": True,
            "cloud_transcript": cloud_transcript,
            "cloud_words": [word_to_dict(w) for w in cloud_words],
            "recovered_segments": [segment_to_dict(s) for s in recovered],
            "local_entities": [s.text for s in local_entities],
        }


def join_words(words: List[Word]) -> str:
    return format_transcript_tokens(w.text for w in words)


def format_transcript_tokens(tokens) -> str:
    """Join Whisper word/token strings into readable transcript text."""
    parts: List[str] = []
    no_space_before = set(".,!?;:%)]}'\"")
    no_space_after = set("([{'\"")
    for raw in tokens:
        text = str(raw).strip()
        if not text:
            continue
        if not parts:
            parts.append(text)
        elif text[0] in no_space_before or parts[-1][-1] in no_space_after:
            parts[-1] += text
        else:
            parts.append(text)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


# --------------------------------------------------------------------------- #
# 6. Evaluation metrics (paper Sec.7.3)
# --------------------------------------------------------------------------- #
def word_error_rate(ref: str, hyp: str) -> float:
    """Standard WER ([0, 1], lower is better) via edit distance.
    Apply a text normalizer (e.g. whisper.normalizers.EnglishTextNormalizer)
    before calling, as done in the paper."""
    r, h = ref.split(), hyp.split()
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    dp[:, 0] = np.arange(len(r) + 1)
    dp[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1,
                           dp[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return float(dp[len(r), len(h)]) / max(1, len(r))


def token_filter_rate(ground_truth_entities: List[str],
                      cloud_transcript: str) -> float:
    """Token-based privacy (paper Sec.7.3): fraction of ground-truth entity
    tokens that do NOT appear in the cloud-visible transcript.
    filter rate = 1 - leaked/total  (paper reports ~0.83 on SLURP-clean)."""
    entity_tokens = [
        tok
        for ent in ground_truth_entities
        for tok in re.findall(r"\w+", ent.lower())
    ]
    if not entity_tokens:
        return 1.0
    cloud_counts = Counter(re.findall(r"\w+", cloud_transcript.lower()))
    leaked = 0
    for tok in entity_tokens:
        if cloud_counts[tok] > 0:
            leaked += 1
            cloud_counts[tok] -= 1
    return 1.0 - leaked / len(entity_tokens)


# --------------------------------------------------------------------------- #
# CLI demo
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="SpeechShield reference implementation")
    ap.add_argument("--audio", required=True, help="input .wav file")
    ap.add_argument("--ner", required=True, help="path to trained NER checkpoint")
    ap.add_argument("--edge-threshold", type=float, default=0.9)
    ap.add_argument("--beam-size", type=int, default=1, help="1 = greedy (fast), 5 = paper setting")
    ap.add_argument("--eval-wer", default=None, help="reference transcript for WER")
    ap.add_argument("--eval-entities", default=None,
                    help="JSON list of ground-truth entities for privacy metric")
    args = ap.parse_args()

    cfg = SpeechShieldConfig(ner_checkpoint=args.ner,
                             edge_threshold=args.edge_threshold,
                             beam_size=args.beam_size)
    shield = SpeechShield(cfg)
    out = shield.process(args.audio)
    print(json.dumps({k: v for k, v in out.items() if k != "transcript"},
                     indent=2, ensure_ascii=False))
    print("\n=== transcript ===\n", out["transcript"])

    if args.eval_wer:
        with open(args.eval_wer) as f:
            ref = f.read()
        print(f"\nWER: {word_error_rate(ref, out['transcript']):.4f}")
    if args.eval_entities:
        with open(args.eval_entities) as f:
            entities = json.load(f)
        cloud_only = out.get("cloud_transcript") or ""
        print(f"token-based filter rate: "
              f"{token_filter_rate(entities, cloud_only):.4f}")


if __name__ == "__main__":
    main()
