import argparse,json,sys,time,gc
from pathlib import Path
import torch,whisper_timestamped
from whisper.normalizers import EnglishTextNormalizer
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'speechshield'))
from speechshield import SpeechShield,SpeechShieldConfig,transcribe_words,join_words,word_error_rate,token_filter_rate,release_memory
from eval import entity_texts
AP=argparse.ArgumentParser(); AP.add_argument('--variant',choices=['zeroshot','finetuned'],required=True); AP.add_argument('--adapter',default=None); AP.add_argument('--limit',type=int,default=1000); args=AP.parse_args()
DATA=ROOT/'repro/spacy/test_large_spacy.jsonl'; NER=ROOT/'repro/spacy/ner_large_spacy.pt'; MODEL=str(ROOT/'whisper_models')
BASE=ROOT/'repro/spacy/raw_baselines.jsonl'; OUT=ROOT/f'repro/spacy/{args.variant}_thresholds.jsonl'; THRESHOLDS=[.8,.9,.95,1.0]
torch.manual_seed(13); __import__('numpy').random.seed(13); torch.set_num_threads(4); norm=EnglishTextNormalizer()
records=[json.loads(s) for s in DATA.read_text().splitlines() if s.strip()][:args.limit]
base_cache={}
if BASE.exists():
 for s in BASE.read_text().splitlines():
  if s.strip():
   r=json.loads(s);base_cache[r['slurp_id']]=r
completed={}
if OUT.exists():
 for s in OUT.read_text().splitlines():
  if s.strip():
   r=json.loads(s);completed[r['slurp_id']]=r
cfg=SpeechShieldConfig(ner_checkpoint=str(NER),whisper_model_dir=MODEL,edge_threshold=1.000001,ner_threshold=.5,mask_buffer_ms=100,noise_rms_factor=1,beam_size=1)
if args.variant=='zeroshot':
 engine=SpeechShield(cfg)
else:
 if not args.adapter: raise ValueError('--adapter required for finetuned')
 import whisper
 from peft import PeftModel
 base_model=whisper.load_model(str(Path(MODEL)/'tiny.pt'),device='cpu')
 edge=PeftModel.from_pretrained(base_model,args.adapter).eval()
 engine=SpeechShield(cfg,edge_model=edge)
tiny=engine.edge; large=engine.cloud
start=time.time()
with OUT.open('a',encoding='utf-8') as outf, BASE.open('a',encoding='utf-8') as baseout:
 for i,rec in enumerate(records,1):
  sid=rec['slurp_id']
  if sid in completed: continue
  t0=time.time(); audio=whisper_timestamped.load_audio(rec['audio'])
  edge_words,groups=transcribe_words(tiny,audio,beam_size=1)
  edge_text=join_words(edge_words)
  if sid in base_cache:
   raw=base_cache[sid]['large_raw_transcript']
   raw_wer=base_cache[sid]['large_raw_wer']
  else:
   cw,_=transcribe_words(large,audio,beam_size=1);raw=join_words(cw)
   raw_wer=word_error_rate(norm(rec['reference']),norm(raw))
   base_row={'slurp_id':sid,'large_raw_transcript':raw,'large_raw_wer':raw_wer}
   baseout.write(json.dumps(base_row,ensure_ascii=False)+'\n');baseout.flush();base_cache[sid]=base_row
  forced=engine.process(audio=audio,words=edge_words,groups=groups)
  cloud_masked=forced.get('cloud_transcript') or ''
  ents=[e['text'] for e in rec['spacy_entities']]; values={}
  for threshold in THRESHOLDS:
   local=(threshold < 1.0 and forced['avg_confidence']>=threshold)
   hyp=edge_text if local else forced['transcript']
   filtered=1.0 if local else token_filter_rate(ents,cloud_masked)
   values[f'{threshold:.2f}']={'transcript':hyp,'wer':word_error_rate(norm(rec['reference']),norm(hyp)),'filter_rate':filtered,'local':local}
  row={'slurp_id':sid,'audio':rec['audio'],'reference':rec['reference'],'entities':ents,'avg_confidence':forced['avg_confidence'],'edge_transcript':edge_text,'edge_wer':word_error_rate(norm(rec['reference']),norm(edge_text)),'large_raw_transcript':raw,'large_raw_wer':raw_wer,'large_masked_transcript':cloud_masked,'masked_filter_rate':token_filter_rate(ents,cloud_masked),'thresholds':values,'masked_spans':forced.get('masked_spans',[]),'elapsed_s':time.time()-t0}
  outf.write(json.dumps(row,ensure_ascii=False)+'\n');outf.flush();completed[sid]=row
  if i%10==0 or i==1:
   print(json.dumps({'variant':args.variant,'completed':len(completed),'requested':len(records),'id':sid,'sample_seconds':round(time.time()-t0,1),'elapsed_hours':round((time.time()-start)/3600,2)},ensure_ascii=False),flush=True)
  del audio,edge_words,groups,forced,cloud_masked,ents,values,row,edge_text,raw
  if 'cw' in locals(): del cw
  gc.collect();release_memory()
print('RUN_COMPLETE',args.variant,OUT,flush=True)
