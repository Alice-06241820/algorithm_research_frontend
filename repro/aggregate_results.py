import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'repro'
TH=['0.80','0.90','0.95','1.00']
def read(name):
 p=ROOT/'results'/name
 return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def avg(xs): return sum(xs)/len(xs) if xs else float('nan')
zero=read('zeroshot_thresholds.jsonl'); fine=read('finetuned_thresholds.jsonl')
if len(zero)!=1000 or len(fine)!=1000: raise SystemExit(f'expected 1000 rows each; got {len(zero)}, {len(fine)}')
if len({r['slurp_id'] for r in zero})!=1000 or len({r['slurp_id'] for r in fine})!=1000: raise SystemExit('duplicate sample IDs')
paper={'zeroshot':{'0.80':(.8175,.1487,.4050),'0.90':(.7359,.1413,.1329),'0.95':(.7117,.1414,.0288),'1.00':(.7090,.1454,0.0)},'finetuned':{'0.80':(.9078,.1188,.7085),'0.90':(.8269,.1129,.3878),'0.95':(.7722,.1125,.1854),'1.00':(.7201,.1159,0.0)}}
rows=[]
for t in TH:
 z=[r['thresholds'][t] for r in zero]; f=[r['thresholds'][t] for r in fine]
 rows.append({'threshold':float(t),'zeroshot':{'privacy':avg([x['filter_rate'] for x in z]),'wer':avg([x['wer'] for x in z]),'local':avg([x['local'] for x in z])},'finetuned':{'privacy':avg([x['filter_rate'] for x in f]),'wer':avg([x['wer'] for x in f]),'local':avg([x['local'] for x in f])}})
report={'n':1000,'entity_utterances':sum(bool(r['entities']) for r in zero),'entity_fraction':sum(bool(r['entities']) for r in zero)/1000,'baseline':{'tiny_wer':avg([r['edge_wer'] for r in zero]),'large_v3_wer':avg([r['large_raw_wer'] for r in zero]),'all_offload_privacy_filter':0.0,'all_on_device_privacy_filter':1.0},'table5':rows,'protocol':{'split':'SLURP official test, headset audio, one recording per transcript','sample':'stratified 420 entity / 580 non-entity, seed 20261208','reference':'SLURP reference sentence; Whisper EnglishTextNormalizer','ner_train':'SLURP official train split, headset one per transcript, gold SLURP entity spans','cloud':'locally run quantized Whisper-Large-v3 CPU, beam_size=1','edge':'Whisper-Tiny CPU; NER threshold=.5; mask +/-100 ms uniform white noise RMS factor 1','thresholds':TH,'caveats':['subset reproduction, not full 22k SLURP-clean','NER training labels use official SLURP entity spans rather than paper Large-v3+spaCy pseudo-label pipeline','CPU dynamic int8 Large-v3 and greedy beam_size=1 differ from paper platform/configuration','LoRA adapter micro-batch 4 with gradient accumulation 4 to emulate effective batch 16']}}
(ROOT/'results'/'summary_1000.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
md=['# SpeechShield Table 5 reproduction (SLURP 1,000-item subset)','','Samples: 1,000 (420 entity-containing utterances, 580 non-entity; fixed seed 20261208). “Measured” columns are this run; “Paper” columns are published Table 5 values.','', '| Tiny model | Threshold | Privacy measured | Privacy paper | WER measured | WER paper | Local measured | Local paper |','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
 for key,label in [('zeroshot','Zero-shot'),('finetuned','LoRA fine-tuned')]:
  x=r[key]; pp=paper[key][f"{r['threshold']:.2f}"]
  md.append(f"| {label} | {r['threshold']:.2f} | {x['privacy']:.4f} | {pp[0]:.4f} | {x['wer']:.4f} | {pp[1]:.4f} | {x['local']:.4f} | {pp[2]:.4f} |")
md+=['','## Baselines measured on the same subset','',f"- Whisper-Tiny on original audio WER: {report['baseline']['tiny_wer']:.4f}",f"- Whisper-Large-v3 on original audio WER: {report['baseline']['large_v3_wer']:.4f}",'- All-offload privacy filter: 0.0000 by protocol definition (all raw audio is sent to cloud).','- All-on-device privacy filter: 1.0000 by protocol definition (no audio is sent to cloud).','','## Protocol and differences from the paper','', '- Official SLURP test split, headset recordings only; one recording per transcript. Fixed stratified subset: 420 entity and 580 non-entity utterances.','- WER uses SLURP reference sentences with Whisper English normalization. Privacy is token-based, measured against the masked-audio cloud transcript before recovery; local-only utterances count as fully filtered.','- NER was trained on the official SLURP train split using its gold entity spans. The paper describes generating labels with Large-v3 and spaCy, so this is a documented deviation.','- The server has no usable GPU. Large-v3 runs with dynamic int8 CPU quantization; decoding uses beam size 1. Tiny LoRA uses micro-batch 4 with gradient accumulation 4 (effective batch 16).','- This is a 1,000-utterance subset reproduction, not the paper’s full SLURP-clean evaluation. Results should not be described as exact reproductions of the paper’s full-table values.','']
(ROOT/'results'/'Table5_reproduction.md').write_text('\n'.join(md),encoding='utf-8')
print('summary_written',len(zero),len(fine))
