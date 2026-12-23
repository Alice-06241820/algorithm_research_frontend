"""Resumable Large-v3 -> spaCy pseudo labels, isolated from the first run."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import spacy
import torch
import whisper
import whisper_timestamped

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'speechshield'))
from speechshield import load_whisper_model, release_memory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['train', 'test'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(13)
    torch.set_num_threads(4)
    outdir = ROOT / 'repro/spacy'
    outdir.mkdir(parents=True, exist_ok=True)
    source = ROOT / ('repro/train_headset.jsonl' if args.split == 'train' else 'repro/test_main1000.jsonl')
    rows = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    if args.limit:
        rows = rows[:args.limit]
    dest = outdir / f'{args.split}_large_spacy.jsonl'
    done = set()
    if dest.exists():
        # Do not silently ignore a corrupt or partially written last line.
        for line in dest.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)['slurp_id'])
    print(f'RESUME split={args.split} completed={len(done)} requested={len(rows)}', flush=True)
    nlp = spacy.load('en_core_web_lg')
    tok = whisper.tokenizer.get_tokenizer(multilingual=True, language='en', task='transcribe')
    model = load_whisper_model(str(ROOT/'whisper_models/large-v3.pt'), device='cpu')
    metadata = {'teacher': 'large-v3', 'teacher_precision': 'dynamic-int8 CPU',
                'beam_size': 1, 'spacy': spacy.__version__, 'ner_model': nlp.meta.get('name'),
                'ner_model_version': nlp.meta.get('version'), 'student_tokenizer': 'multilingual tiny',
                'source': str(source), 'note': 'Official split and previous headset subset retained; not full paper dataset.'}
    (outdir / f'{args.split}_protocol.json').write_text(json.dumps(metadata, indent=2))
    started = time.time()
    with dest.open('a', encoding='utf-8') as fout:
        for rec in rows:
            if rec['slurp_id'] in done:
                continue
            with torch.inference_mode():
                result = whisper_timestamped.transcribe(model, rec['audio'], language='en',
                                                       beam_size=1, fp16=False, verbose=None)
            raw_words = [w for seg in result['segments'] for w in seg.get('words', [])]
            if not raw_words:
                raise RuntimeError(f'No aligned words for {rec["slurp_id"]}; inspect before continuing')
            # Reconstruct with explicit word boundaries: timestamped word strings
            # do not consistently contain leading spaces across library versions.
            text = ''; words = []
            for w in raw_words:
                surface = w['text'].strip()
                if not surface:
                    continue
                prefix = ' ' if text else ''
                a = len(text) + len(prefix)
                text += prefix + surface
                words.append({'text': prefix + surface, 'char_start': a, 'char_end': len(text),
                              'start': float(w['start']), 'end': float(w['end']),
                              'prob': float(w.get('confidence', w.get('probability', 1.0))),
                              'token_ids': tok.encode(prefix + surface)})
            doc = nlp(text)
            entities = [{'text': e.text, 'label': e.label_, 'start_char': e.start_char,
                         'end_char': e.end_char} for e in doc.ents]
            prev = None
            for w in words:
                hit = next((i for i, e in enumerate(entities)
                            if w['char_start'] < e['end_char'] and w['char_end'] > e['start_char']), None)
                w['is_entity'] = int(hit is not None)
                w['bio'] = ('I-' if hit == prev else 'B-') + entities[hit]['label'] if hit is not None else 'O'
                prev = hit
                assert w['token_ids'] and max(w['token_ids']) < 51865
            output = {'slurp_id': rec['slurp_id'], 'split': rec['split'], 'audio': rec['audio'],
                      'text': text, 'reference': text, 'slurp_reference': rec['reference'],
                      'words': words, 'spacy_entities': entities}
            fout.write(json.dumps(output, ensure_ascii=False) + '\n')
            fout.flush()
            done.add(rec['slurp_id'])
            if len(done) % 10 == 0 or len(done) <= 3:
                os.fsync(fout.fileno())
                print(json.dumps({'split': args.split, 'completed': len(done), 'requested': len(rows),
                                  'elapsed_seconds': round(time.time()-started),
                                  'last_id': rec['slurp_id'], 'last_entity_count': len(entities)}), flush=True)
            del result, doc, raw_words, words, output
            gc.collect()
            release_memory()
    print('LABELS_COMPLETE', args.split, len(done), flush=True)


if __name__ == '__main__':
    main()
