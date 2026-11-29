"""
Training scripts for SpeechShield (companion of speechshield.py).

Sub-commands:
  1) labels     -- pseudo ground-truth generation (paper Sec.7.1):
                   Whisper-Tiny transcripts -> per-word timestamps
                   (whisper-timestamped) -> 18 OntoNotes entity types via
                   spaCy en_core_web_lg -> reverse-mapped word-level labels.
  2) finetune   -- parameter-efficient LoRA finetuning of Whisper-Tiny
                   (rank 32, dropout 0.05, lr 1e-3, batch 16, 5 epochs,
                   mixed precision; ~1.58% trainable params -- paper Sec.6).
                   Improves WER by ~31.89%.
  3) ner        -- train the 3-layer BiLSTM token->entity classifier
                   (paper Sec.4.3: AdamW lr 1e-3, batch 4, 10 epochs,
                   BCEWithLogitsLoss).

IMPORTANT (paper Table 4): train the NER on a MIX of entity and non-entity
utterances (NER(Ent.+non-Ent.) reaches 0.9129 accuracy; entity-only training
collapses to 0.6848 on mixed data).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path
from urllib.error import URLError
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from speechshield import (
    TokenNER,
    WHISPER_VOCAB_SIZE,
    _group_tokens_into_words,
    model_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. Pseudo ground-truth generation (paper Sec.7.1)
# --------------------------------------------------------------------------- #
def whisper_model_dir(value: str | None = None) -> str | None:
    return value or os.environ.get("SPEECHSHIELD_WHISPER_MODEL_DIR") or None


def resolve_whisper_model(model_name: str, download_root: str | None = None) -> str:
    if model_name.endswith(".pt") or os.path.isabs(model_name) or model_name.startswith(("./", "../")):
        return model_name
    root = whisper_model_dir(download_root)
    search_roots = []
    if root:
        search_roots.append(Path(root))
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
    for search_root in search_roots:
        for candidate in (
            search_root / f"{model_name}.pt",
            search_root / "whisper" / f"{model_name}.pt",
        ):
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return str(candidate)
    return model_name


def load_timestamped_model(model_name: str, download_root: str | None = None):
    import whisper_timestamped

    try:
        return whisper_timestamped.load_model(
            resolve_whisper_model(model_name, download_root),
            download_root=whisper_model_dir(download_root),
        )
    except URLError as exc:
        raise RuntimeError(
            f"Failed to load Whisper model {model_name!r}: {exc}. "
            "If network download is unreliable, put the checkpoint in a local "
            "model directory and pass --model-dir /path/to/models, or set "
            f"SPEECHSHIELD_WHISPER_MODEL_DIR. For {model_name}, the expected "
            f"cached filename is {model_name}.pt."
        ) from exc


def build_labels(audio_dir: str, out_jsonl: str,
                 model_name: str = "tiny", language: str = "en",
                 model_dir: str | None = None) -> None:
    import whisper_timestamped
    import spacy

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required to decode audio for Whisper, but it was not "
            "found on PATH. Install ffmpeg or provide an environment where the "
            "ffmpeg executable is available."
        )

    nlp = spacy.load("en_core_web_lg")          # 18 OntoNotes-style entity types
    model = load_timestamped_model(model_name, model_dir)
    tokenizer = model_tokenizer(model, language)
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)

    audio_files = []
    for extension in ("*.wav", "*.mp3", "*.flac", "*.m4a"):
        audio_files.extend(glob.glob(os.path.join(audio_dir, "**", extension), recursive=True))
    audio_files = sorted(set(audio_files))
    written = 0
    with open(out_jsonl, "w") as fout:
        for wav in audio_files:
            try:
                result = whisper_timestamped.transcribe(
                    model, wav, language=language, beam_size=5)
            except Exception as exc:                      # skip corrupt audio
                print(f"[skip] {wav}: {exc}")
                continue

            words = []
            token_groups: List[List[int]] = []
            for seg in result["segments"]:
                seg_words = seg.get("words", [])
                seg_groups = _group_tokens_into_words(seg["tokens"], tokenizer)
                n = min(len(seg_words), len(seg_groups))
                words.extend(seg_words[:n])
                token_groups.extend(seg_groups[:n])
                for w in seg_words[n:]:
                    words.append(w)
                    token_groups.append([])
            if not words:
                continue

            # character offsets of each word in the reconstructed transcript
            # (word texts from whisper-timestamped keep their leading space)
            offsets, pos = [], 0
            for w in words:
                offsets.append((pos, pos + len(w["text"])))
                pos += len(w["text"])
            # use the reconstructed string so character offsets always match
            text = "".join(w["text"] for w in words)

            doc = nlp(text)
            word_labels = [0] * len(words)
            for ent in doc.ents:
                for i, (a, b) in enumerate(offsets):
                    if a < ent.end_char and b > ent.start_char:
                        word_labels[i] = 1

            rec = {
                "audio": wav,
                "text": text,
                "words": [{"text": w["text"], "start": w["start"],
                           "end": w["end"], "prob": w.get("probability", 1.0),
                           "token_ids": token_ids, "is_entity": lab}
                          for w, token_ids, lab in zip(words, token_groups, word_labels)],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    if written == 0:
        raise RuntimeError(
            f"No labels were written to {out_jsonl}. Check the skipped audio "
            "errors above, input formats, and Whisper model availability."
        )
    print(f"labels written to {out_jsonl} ({written} utterances)")


# --------------------------------------------------------------------------- #
# 2. LoRA finetuning of Whisper-Tiny (paper Sec.6)
# --------------------------------------------------------------------------- #
class WhisperLoraDataset(Dataset):
    """(audio, reference text) pairs; labels are the whisper token ids."""

    def __init__(self, jsonl: str, tokenizer, max_len: int = 448):
        self.samples = []
        self.tok = tokenizer
        with open(jsonl) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("text", "").strip():
                    self.samples.append((rec["audio"], rec["text"]))
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import whisper_timestamped
        audio_path, text = self.samples[idx]
        audio = whisper_timestamped.load_audio(audio_path)
        ids = self.tok.encode(text)[: self.max_len - 1] + [self.tok.eot]
        return torch.from_numpy(audio).float(), torch.tensor(ids, dtype=torch.long)


def collate(batch, n_mels=80):
    import whisper
    mels, targets = [], []
    for audio, ids in batch:
        mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels)
        mels.append(whisper.pad_or_trim(mel, 3000).T)   # (3000, n_mels)
        targets.append(ids)
    mel_batch = nn.utils.rnn.pad_sequence(mels, batch_first=True)
    tgt_batch = nn.utils.rnn.pad_sequence(targets, batch_first=True,
                                          padding_value=-100)
    return mel_batch.transpose(1, 2).contiguous(), tgt_batch  # (B, n_mels, T)


def finetune_whisper_lora(jsonl: str, out_dir: str,
                          base_model: str = "tiny", epochs: int = 5,
                          batch_size: int = 16, lr: float = 1e-3,
                          rank: int = 32, lora_dropout: float = 0.05,
                          model_dir: str | None = None) -> None:
    import whisper
    from peft import LoraConfig, get_peft_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = whisper.load_model(resolve_whisper_model(base_model, model_dir), device=device,
                                   download_root=whisper_model_dir(model_dir))
    except URLError as exc:
        raise RuntimeError(
            f"Failed to load Whisper model {base_model!r}: {exc}. "
            "Use --model-dir /path/to/models or SPEECHSHIELD_WHISPER_MODEL_DIR "
            "with a cached checkpoint such as tiny.pt."
        ) from exc
    model.train()

    peft_cfg = LoraConfig(
        r=rank, lora_alpha=rank, lora_dropout=lora_dropout, bias="none",
        target_modules=["query", "key", "value", "out"],   # whisper attention linears
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()   # ~1.58% of 38.35M for tiny (paper Sec.6)

    tokenizer = whisper.tokenizer.get_tokenizer(
        model.is_multilingual,
        language="en",
        task="transcribe",
    )
    ds = WhisperLoraDataset(jsonl, tokenizer)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    collate_fn=collate, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        total, ntok = 0.0, 0
        for mel, ids in dl:
            mel, ids = mel.to(device), ids.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16,
                                enabled=(device == "cuda")):
                logits = model(mel, ids[:, :-1])          # teacher forcing
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    ids[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * (ids[:, 1:] != -100).sum().item()
            ntok += (ids[:, 1:] != -100).sum().item()
        print(f"[lora] epoch {ep + 1}/{epochs}  CE/token={total / max(1, ntok):.4f}")

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)       # load later with peft + whisper
    print(f"LoRA adapter saved to {out_dir}")


# --------------------------------------------------------------------------- #
# 3. Train the BiLSTM token->entity classifier (paper Sec.4.3)
# --------------------------------------------------------------------------- #
class NerTokenDataset(Dataset):
    """(token ids, per-token binary labels) built from word-level labels.

    A word's label is propagated to all of its tokens; token grouping mirrors
    the inference-time grouping in speechshield._group_tokens_into_words.
    """

    def __init__(self, jsonl: str, tokenizer):
        self.items: List[Tuple[List[int], List[int]]] = []
        skipped = 0
        with open(jsonl) as f:
            for line in f:
                rec = json.loads(line)
                words, labels = rec["words"], [w["is_entity"] for w in rec["words"]]
                if not any(labels):
                    pass  # KEEP non-entity utterances! (paper Table 4)
                ids, labs = [], []
                for w, lab in zip(words, labels):
                    w_ids = w.get("token_ids")
                    if not w_ids:
                        # Backward compatibility for older generated JSONL files.
                        w_ids = tokenizer.encode(w["text"])
                    ids.extend(w_ids)
                    labs.extend([lab] * len(w_ids))
                if ids:
                    self.items.append((ids, labs))
                else:
                    skipped += 1
        print(f"NER dataset: {len(self.items)} utterances ({skipped} skipped)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ids, labs = self.items[idx]
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(labs, dtype=torch.float))


def ner_collate(batch, max_len=448):
    ids, labs = zip(*batch)
    B, T = len(ids), min(max_len, max(len(x) for x in ids))
    tid = torch.zeros(B, T, dtype=torch.long)
    lab = torch.zeros(B, T, dtype=torch.float)
    msk = torch.zeros(B, T, dtype=torch.bool)
    for i, (x, y) in enumerate(zip(ids, labs)):
        t = min(T, len(x))
        tid[i, :t] = x[:t]
        lab[i, :t] = y[:t]
        msk[i, :t] = True
    return tid, lab, msk


def train_ner(jsonl: str, out_ckpt: str, epochs: int = 10,
              batch_size: int = 4, lr: float = 1e-3,
              hidden: int = 128, layers: int = 3,
              val_split: float = 0.2) -> None:
    import whisper

    if not os.path.isfile(jsonl):
        raise FileNotFoundError(
            f"Training labels not found: {jsonl}. "
            "Generate them first with: python speechshield/train.py labels "
            "--audio-dir /path/to/wav_dir --out data/train.jsonl"
        )
    os.makedirs(os.path.dirname(out_ckpt) or ".", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = whisper.tokenizer.get_tokenizer(
        multilingual=True,
        language="en",
        task="transcribe",
    )
    ds = NerTokenDataset(jsonl, tokenizer)
    if len(ds) == 0:
        raise RuntimeError(
            f"No usable utterances found in {jsonl}. Regenerate labels and "
            "check for [skip] messages during pseudo-label generation."
        )
    if val_split < 0.0 or val_split >= 1.0:
        raise ValueError("--val-split must be >= 0 and < 1")
    val_len = int(round(len(ds) * val_split)) if len(ds) >= 5 else 0
    train_len = len(ds) - val_len
    if val_len:
        train_ds, val_ds = random_split(
            ds,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(13),
        )
    else:
        train_ds, val_ds = ds, None
    dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                    collate_fn=ner_collate)
    val_dl = (DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                         collate_fn=ner_collate)
              if val_ds is not None else None)

    model = TokenNER(WHISPER_VOCAB_SIZE, hidden, layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    def score(loader):
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        tp = fp = fn = 0
        with torch.no_grad():
            for tid, lab, msk in loader:
                tid, lab, msk = tid.to(device), lab.to(device), msk.to(device)
                logits = model(tid)
                loss = loss_fn(logits, lab) * msk
                total_loss += loss.sum().item()
                total_tokens += msk.sum().item()
                pred = (torch.sigmoid(logits) > 0.5) & msk
                gold = lab.bool() & msk
                tp += (pred & gold).sum().item()
                fp += (pred & ~gold).sum().item()
                fn += ((~pred) & gold).sum().item()
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return total_loss / max(1, total_tokens), prec, rec, f1

    best = -1.0
    for ep in range(epochs):
        model.train()
        for tid, lab, msk in dl:
            tid, lab, msk = tid.to(device), lab.to(device), msk.to(device)
            logits = model(tid)
            loss = (loss_fn(logits, lab) * msk).sum() / msk.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        train_loss, train_p, train_r, train_f1 = score(dl)
        if val_dl is not None:
            val_loss, val_p, val_r, val_f1 = score(val_dl)
            select_f1 = val_f1
            print(f"[ner] epoch {ep + 1}/{epochs}  "
                  f"train_loss={train_loss:.4f} train_F1={train_f1:.4f} "
                  f"val_loss={val_loss:.4f} val_P={val_p:.4f} "
                  f"val_R={val_r:.4f} val_F1={val_f1:.4f}")
        else:
            select_f1 = train_f1
            print(f"[ner] epoch {ep + 1}/{epochs}  "
                  f"train_loss={train_loss:.4f} train_P={train_p:.4f} "
                  f"train_R={train_r:.4f} train_F1={train_f1:.4f}")
        if select_f1 > best:
            best = select_f1
            torch.save(model.state_dict(), out_ckpt)
    source = "validation" if val_dl is not None else "training"
    print(f"best {source} F1={best:.4f}; checkpoint -> {out_ckpt}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="SpeechShield training utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("labels", help="build pseudo ground-truth jsonl")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="tiny", choices=["tiny"])
    p.add_argument("--model-dir", default=None,
                   help="directory containing cached Whisper checkpoints, e.g. tiny.pt")

    p = sub.add_parser("finetune", help="LoRA-finetune Whisper-Tiny")
    p.add_argument("--jsonl", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="tiny")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--model-dir", default=None,
                   help="directory containing cached Whisper checkpoints, e.g. tiny.pt")

    p = sub.add_parser("ner", help="train the BiLSTM entity classifier")
    p.add_argument("--jsonl", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-split", type=float, default=0.2,
                   help="validation fraction for checkpoint selection; disabled for tiny datasets")

    args = ap.parse_args()
    if args.cmd == "labels":
        build_labels(args.audio_dir, args.out, args.model, model_dir=args.model_dir)
    elif args.cmd == "finetune":
        finetune_whisper_lora(args.jsonl, args.out, args.base,
                              args.epochs, args.batch, args.lr, args.rank,
                              model_dir=args.model_dir)
    elif args.cmd == "ner":
        train_ner(args.jsonl, args.out, args.epochs, args.batch, args.lr,
                  val_split=args.val_split)


if __name__ == "__main__":
    main()
