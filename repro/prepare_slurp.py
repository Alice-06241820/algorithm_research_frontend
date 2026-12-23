import json,random
from pathlib import Path
import whisper
ROOT=Path(__file__).resolve().parents[1]/'datasets/slurp'
AUDIO=ROOT/'audio/slurp_real'
OUT=Path(__file__).resolve().parents[1]/'repro'
OUT.mkdir(parents=True,exist_ok=True)
TOK=whisper.tokenizer.get_tokenizer(multilingual=True,language='en',task='transcribe')
def read(split): return [json.loads(s) for s in (ROOT/f'dataset/slurp/{split}.jsonl').read_text().splitlines() if s.strip()]
def make_record(rec,split):
    candidates=[x['file'] for x in rec.get('recordings',[]) if '-headset' in x.get('file','') and (AUDIO/x['file']).is_file()]
    if not candidates: return None
    spans={i for e in rec.get('entities',[]) for i in e.get('span',[])}
    words=[]; ids_all=[]
    for i,t in enumerate(rec.get('tokens',[])):
        text=t.get('surface','')
        enc=TOK.encode(text if i==0 else ' '+text)
        words.append({'text':text if i==0 else ' '+text,'token_ids':enc,'is_entity':int(i in spans)})
        ids_all.extend(enc)
    return {'audio':str(AUDIO/candidates[0]),'text':rec.get('sentence',''),'reference':rec.get('sentence',''),'words':words,'slurp_id':rec.get('slurp_id'),'split':split,'entities':rec.get('entities',[])}
for split in ['train','devel','test']:
    rows=[x for r in read(split) if (x:=make_record(r,split))]
    dest=OUT/f'{split}_headset.jsonl'
    dest.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    print(split,len(rows),'with_entities',sum(bool(x['entities']) for x in rows),'saved',dest)
# fixed, stratified 1000-item sample from official test split, one headset recording per utterance
rows=[json.loads(s) for s in (OUT/'test_headset.jsonl').read_text().splitlines() if s.strip()]
pos=[x for x in rows if x['entities']]; neg=[x for x in rows if not x['entities']]
rng=random.Random(20261208)
# 420 entity and 580 non-entity utterances, preserving both strata explicitly
sample=rng.sample(pos,min(420,len(pos)))+rng.sample(neg,min(580,len(neg)))
rng.shuffle(sample)
(OUT/'test_main1000.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in sample))
print('main_sample',len(sample),'entities',sum(bool(x['entities']) for x in sample),'seed=20261208')
