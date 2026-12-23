import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]/'repro/spacy'
paper = {'zeroshot': [(0.8175, .1487, .4050), (.7359, .1413, .1329), (.7117, .1414, .0288), (.7090, .1454, 0)],
         'finetuned': [(.9078, .1188, .7085), (.8269, .1129, .3878), (.7722, .1125, .1854), (.7201, .1159, 0)]}
avg = lambda xs: sum(xs)/len(xs) if xs else None
rows = []
ids = None
baselines = {}
for variant in ['zeroshot', 'finetuned']:
    records = [json.loads(s) for s in (root/f'{variant}_thresholds.jsonl').read_text().splitlines() if s.strip()]
    current = {r['slurp_id'] for r in records}
    assert len(records) == len(current) == 1000
    assert ids is None or current == ids
    ids = current
    baselines[variant] = {'edge_wer': avg([r['edge_wer'] for r in records]),
                          'large_wer': avg([r['large_raw_wer'] for r in records]),
                          'entity_utterances': sum(bool(r['entities']) for r in records)}
    for i,t in enumerate(['0.80','0.90','0.95','1.00']):
        rows.append({'variant':variant,'threshold':t,
                     'privacy':avg([r['thresholds'][t]['filter_rate'] for r in records]),
                     'privacy_entity_only':avg([r['thresholds'][t]['filter_rate'] for r in records if r['entities']]),
                     'wer':avg([r['thresholds'][t]['wer'] for r in records]),
                     'local':avg([r['thresholds'][t]['local'] for r in records]),
                     'paper_privacy':paper[variant][i][0],'paper_wer':paper[variant][i][1],
                     'paper_local':paper[variant][i][2]})
summary = {'n':1000, 'baselines':baselines, 'rows': rows}
(root/'summary.json').write_text(json.dumps(summary,indent=2))
md = ['# Table 5: spaCy-label subset experiment', '',
      'Train pool: 1,000 utterances (800 training / 200 validation). Test: 1,000 independent utterances.',
      'Labels: dynamic-int8 Large-v3, beam size 1, then en_core_web_lg. WER reference: Large-v3 pseudo transcript.', '',
      '| Model | Threshold | Privacy | Paper privacy | WER | Paper WER | Local fraction | Paper local | Entity-only privacy |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    md.append('| '+r['variant']+' | '+r['threshold']+' | '+' | '.join(f'{r[k]:.4f}' for k in ['privacy','paper_privacy','wer','paper_wer','local','paper_local','privacy_entity_only'])+' |')
md += ['', '## Interpretation and limitations', '',
       '- Privacy is a macro average over utterances. No-entity utterances count as 1; the last column excludes these utterances.',
       '- WER is the mean per-utterance WER, not corpus WER.',
       '- Previous run used SLURP reference text and different entity labels. Its WER/privacy cannot be directly compared with this run to attribute changes to NER.',
       '- Reuses the previous SLURP-reference LoRA adapter. The adapter was not retrained using the new pseudo transcripts.',
       '- The training subset is the first 1,000 headset records; NER best validation F1: 0.7352.',
       '- CPU int8 teacher, small training subset, and simplified confidence recovery differ from a full paper reproduction.',
       '- Privacy measures recovery of entity text from masked-audio transcripts; it is not a proof of audio privacy.', '',
       '## Measured baselines', '', '```json', json.dumps(baselines,indent=2), '```', '']
(root/'Table5.md').write_text('\n'.join(md))
print(json.dumps(summary,indent=2))
