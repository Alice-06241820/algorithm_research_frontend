"""
Dataset evaluator for the local SpeechShield implementation.

Input is the JSONL produced by:

    python speechshield/train.py labels --audio-dir ./audio --out data/train.jsonl

The script reports:
  * token-level NER precision/recall/F1 against pseudo labels;
  * end-to-end WER against each record's text/reference field;
  * cloud-visible token filter rate before recovery;
  * threshold sensitivity for one or more edge thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Iterable, List

import numpy as np
import torch

from speechshield import (
    SpeechShield,
    SpeechShieldConfig,
    TokenNER,
    WHISPER_VOCAB_SIZE,
    token_filter_rate,
    word_error_rate,
)


def load_records(jsonl: str) -> list[dict]:
    records = []
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def word_token_ids(word: dict, tokenizer) -> list[int]:
    ids = word.get("token_ids")
    if ids:
        return [int(x) for x in ids]
    return tokenizer.encode(word["text"])


def record_token_labels(record: dict, tokenizer) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    labels: list[int] = []
    for word in record.get("words", []):
        word_ids = word_token_ids(word, tokenizer)
        label = int(word.get("is_entity", 0))
        ids.extend(word_ids)
        labels.extend([label] * len(word_ids))
    return ids, labels


def entity_texts(record: dict) -> list[str]:
    entities: list[str] = []
    current: list[str] = []
    for word in record.get("words", []):
        if int(word.get("is_entity", 0)) == 1:
            current.append(word.get("text", ""))
        elif current:
            entities.append("".join(current).strip())
            current = []
    if current:
        entities.append("".join(current).strip())
    return [entity for entity in entities if entity]


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_ner(records: Iterable[dict], checkpoint: str,
                 threshold: float, device: str) -> dict[str, float]:
    import whisper

    tokenizer = whisper.tokenizer.get_tokenizer(
        multilingual=True,
        language="en",
        task="transcribe",
    )
    model = TokenNER(WHISPER_VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    tp = fp = fn = total = correct = 0
    for record in records:
        ids, labels = record_token_labels(record, tokenizer)
        if not ids:
            continue
        pred, _ = model.predict(ids, device, threshold)
        for yhat, gold in zip(pred, labels):
            total += 1
            correct += int(yhat == gold)
            tp += int(yhat == 1 and gold == 1)
            fp += int(yhat == 1 and gold == 0)
            fn += int(yhat == 0 and gold == 1)

    scores = prf(tp, fp, fn)
    scores["accuracy"] = correct / max(1, total)
    scores["tokens"] = float(total)
    return scores


def normalizer(enabled: bool):
    if not enabled:
        return lambda text: text
    try:
        import whisper
        return whisper.normalizers.EnglishTextNormalizer()
    except Exception:
        return lambda text: text.lower().strip()


def average(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def evaluate_end_to_end(records: list[dict], checkpoint: str,
                        model_dir: str | None, thresholds: list[float],
                        ner_threshold: float, normalize_text: bool) -> list[dict]:
    norm = normalizer(normalize_text)
    rows: list[dict] = []
    for edge_threshold in thresholds:
        cfg = SpeechShieldConfig(
            ner_checkpoint=checkpoint,
            whisper_model_dir=model_dir,
            edge_threshold=edge_threshold,
            ner_threshold=ner_threshold,
        )
        shield = SpeechShield(cfg)
        wers: list[float] = []
        filters: list[float] = []
        local_count = 0
        processed = 0
        for record in records:
            audio = record.get("audio")
            if not audio or not os.path.isfile(audio):
                continue
            result = shield.process(audio)
            ref = record.get("reference") or record.get("text") or ""
            hyp = result.get("transcript", "")
            wers.append(word_error_rate(norm(ref), norm(hyp)))
            if result.get("offloaded"):
                filters.append(token_filter_rate(
                    entity_texts(record),
                    result.get("cloud_transcript") or "",
                ))
            else:
                filters.append(1.0)
                local_count += 1
            processed += 1
        rows.append({
            "edge_threshold": edge_threshold,
            "utterances": processed,
            "local_fraction": local_count / max(1, processed),
            "wer": average(wers),
            "token_filter_rate": average(filters),
        })
    return rows


def parse_thresholds(raw: str) -> list[float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not values:
        raise argparse.ArgumentTypeError("threshold list must not be empty")
    for value in values:
        if value < 0.0 or value > 1.0:
            raise argparse.ArgumentTypeError("thresholds must be between 0 and 1")
    return values


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SpeechShield JSONL data")
    ap.add_argument("--jsonl", default="data/train.jsonl",
                    help="labels JSONL produced by train.py labels")
    ap.add_argument("--ner", required=True, help="trained NER checkpoint")
    ap.add_argument("--model-dir", default=os.environ.get("SPEECHSHIELD_WHISPER_MODEL_DIR"),
                    help="directory containing cached tiny.pt and large-v3.pt")
    ap.add_argument("--edge-thresholds", type=parse_thresholds,
                    default=parse_thresholds("0.8,0.9,0.95"),
                    help="comma-separated edge threshold sweep")
    ap.add_argument("--ner-threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-normalize", action="store_true",
                    help="disable Whisper English text normalization before WER")
    ap.add_argument("--skip-e2e", action="store_true",
                    help="only evaluate the NER checkpoint against JSONL labels")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    records = load_records(args.jsonl)
    ner_scores = evaluate_ner(records, args.ner, args.ner_threshold, args.device)
    result = {"ner": ner_scores, "end_to_end": []}
    print("NER token metrics:")
    print(json.dumps(ner_scores, indent=2))

    if not args.skip_e2e:
        rows = evaluate_end_to_end(
            records,
            args.ner,
            args.model_dir,
            args.edge_thresholds,
            args.ner_threshold,
            normalize_text=not args.no_normalize,
        )
        result["end_to_end"] = rows
        print("\nEnd-to-end threshold sweep:")
        for row in rows:
            print(
                f"threshold={row['edge_threshold']:.2f} "
                f"utterances={row['utterances']} "
                f"local={row['local_fraction']:.3f} "
                f"WER={row['wer']:.4f} "
                f"filter={row['token_filter_rate']:.4f}"
            )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
