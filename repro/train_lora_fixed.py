from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import os,torch,torch.nn as nn,whisper
from torch.utils.data import DataLoader
from peft import LoraConfig,get_peft_model
import sys
sys.path.insert(0,str(ROOT/'speechshield'))
from train import WhisperLoraDataset
JSONL=str(ROOT/'repro/train_headset.jsonl')
MODEL=str(ROOT/'whisper_models/tiny.pt')
OUT=str(ROOT/'repro/checkpoints/lora_tiny_slurp')
DEVICE='cpu'; BATCH=4; ACCUM=4; EPOCHS=5; LR=1e-3; RANK=32; MAXLEN=448

def collate_safe(batch,n_mels=80):
    mels=[]; seqs=[]
    for audio,ids in batch:
        mel=whisper.log_mel_spectrogram(audio,n_mels=n_mels)
        mels.append(whisper.pad_or_trim(mel,3000).T)
        seqs.append(ids[:MAXLEN])
    melbatch=torch.stack(mels).transpose(1,2).contiguous()
    maxlen=max(len(x) for x in seqs)
    eot=whisper.tokenizer.get_tokenizer(multilingual=True,language='en',task='transcribe').eot
    padded=torch.full((len(seqs),maxlen),eot,dtype=torch.long)
    for i,x in enumerate(seqs): padded[i,:len(x)]=x
    decoder=padded[:,:-1]
    labels=padded[:,1:].clone()
    for i,x in enumerate(seqs): labels[i,max(0,len(x)-1):]=-100
    return melbatch,decoder,labels

torch.set_num_threads(4)
model=whisper.load_model(MODEL,device=DEVICE)
peft=get_peft_model(model,LoraConfig(r=RANK,lora_alpha=RANK,lora_dropout=.05,bias='none',target_modules=['query','key','value','out']))
peft.print_trainable_parameters()
tok=whisper.tokenizer.get_tokenizer(peft.is_multilingual,language='en',task='transcribe')
ds=WhisperLoraDataset(JSONL,tok)
dl=DataLoader(ds,batch_size=BATCH,shuffle=True,collate_fn=collate_safe,num_workers=1)
opt=torch.optim.AdamW(peft.parameters(),lr=LR)
for ep in range(EPOCHS):
 peft.train(); total=0.;ntok=0;opt.zero_grad()
 for step,(mel,decoder,labels) in enumerate(dl,1):
  mel,decoder,labels=mel.to(DEVICE),decoder.to(DEVICE),labels.to(DEVICE)
  logits=peft(mel,decoder)
  loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),labels.reshape(-1),ignore_index=-100)
  (loss/ACCUM).backward()
  if step%ACCUM==0 or step==len(dl):
   torch.nn.utils.clip_grad_norm_(peft.parameters(),1.0);opt.step();opt.zero_grad()
  n=(labels!=-100).sum().item();total+=loss.item()*n;ntok+=n
  if step%100==0: print(f'[lora] epoch {ep+1}/{EPOCHS} step={step}/{len(dl)} CE/token={total/max(1,ntok):.4f}',flush=True)
 print(f'[lora] epoch {ep+1}/{EPOCHS} CE/token={total/max(1,ntok):.4f}',flush=True)
os.makedirs(OUT,exist_ok=True);peft.save_pretrained(OUT);print('ADAPTER_SAVED',OUT,flush=True)
