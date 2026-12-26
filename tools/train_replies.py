"""Train a permutation-invariant deck ranker for replay review.

Includes a ninth, explicit "no immediate response" outcome. Neither wins nor
future card positions are input. Timing information is in 20 Hz replay ticks.
"""
from __future__ import annotations

from pathlib import Path
from time import monotonic
import json,argparse,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.replies import STORAGE,KEYS,THEIRS,OURS,SIZE,END
from app import ROOT,MODEL,DATA
from app.runtime import session,softmax

class Reply(nn.Module):
    def __init__(self):
        super().__init__()
        width=36
        self.keys=nn.Embedding(len(KEYS),width,padding_idx=0)
        self.first=nn.Sequential(nn.Linear((SIZE+1)*width+SIZE+3,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.10))
        self.mix=nn.Sequential(nn.Linear(256,384),nn.SiLU(),nn.Dropout(.08),nn.Linear(384,256))
        self.last=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,len(KEYS)+OURS+1))
    def forward(self,ids,ages):
        emb=self.keys(ids)
        history=emb[:,:SIZE].flatten(1)
        membership=emb[:,SIZE:].sum(1)*.35
        clock=ages[:,0:1]
        seen=torch.cat((clock/6000.,(clock>=2400.).float(),(clock>=3600.).float(),(clock>=4800.).float(),
            torch.log1p(ages[:,1:])/7.),1)
        h=self.first(torch.cat((history,membership,seen),dim=1))
        logits=self.last(h+self.mix(h))
        # Learn the effect of the responding player's own recent cycle, in
        # addition to the absolute score for each of the eight candidate cards.
        deck=ids[:,SIZE:]
        overlap=(deck[:,:,None]==ids[:,None,THEIRS:SIZE]).float()
        boost=(overlap*logits[:,None,len(KEYS):-1]).sum(2)
        score=torch.gather(logits[:,:len(KEYS)],1,deck)+boost
        return torch.cat((score,logits[:,-1:]),1)

def data():
    files=sorted((STORAGE/'replies').glob('part-*.npz'))
    if len(files)!=32:raise RuntimeError('Run tools.replies first')
    size=sum(len(np.load(f)['y']) for f in files)
    out={}
    offset=0
    for f in files:
        rows=dict(np.load(f))
        n=len(rows['y'])
        for key,v in rows.items():
            if key not in out:out[key]=np.empty((size,*v.shape[1:]),dtype=v.dtype)
            out[key][offset:offset+n]=v
        offset+=n
    return out

def tensors(z,idx,device):
    return [torch.from_numpy(z[k][idx]).to(device=device,dtype=dt)
            for k,dt in [('x',torch.long),('ages',torch.float32),('y',torch.long)]]

@torch.no_grad()
def validation(model,z,subset,device):
    model.eval()
    pred=[]
    for i in range(0,len(subset),4096):
        x,a,_=tensors(z,subset[i:i+4096],device)
        pred.append(model(x,a).cpu().numpy())
    return np.concatenate(pred)

def nll(scores,labels,temp=1.):
    p=softmax(scores/temp)
    return float(-np.log(np.maximum(1e-9,p[np.arange(len(labels)),labels])).mean())

def response_frequencies(z):
    # Use the exact same train population as the ranker, down to excluding
    # simultaneous plays. Each available deck member gets one opportunity.
    width=len(KEYS)
    present=np.zeros(width*width,np.int64)
    played=np.zeros_like(present)
    for offset in range(0,len(z['x']),100000):
        chunk=slice(offset,offset+100000)
        train=z['group'][chunk]>=3
        x=z['x'][chunk][train]
        y=z['y'][chunk][train]
        keys=x[:,0,None].astype(np.int32)*width+x[:,SIZE:]
        present+=np.bincount(keys.reshape(-1),minlength=len(present))
        played+=np.bincount(keys[y<8,y[y<8]],minlength=len(played))
    return (played/np.maximum(present,1)).reshape(width,width)

def evaluate(z,idx,temperature):
    net=session(MODEL/'replies.onnx',1)
    freq=response_frequencies(z)
    pred=[]
    for i in range(0,len(idx),4096):
        ix=idx[i:i+4096]
        pred.append(net.run(None,{'ids':z['x'][ix].astype(np.int64),'ages':z['ages'][ix].astype(np.float32)})[0])
    raw=np.concatenate(pred)/temperature
    probs=softmax(raw)
    y=z['y'][idx]
    x=z['x'][idx]
    # These rates are a simpler training-fold baseline with no cycle history.
    rates=freq[x[:,0,None],x[:,SIZE:]]
    base=rates.argmax(1)
    early=y<8
    best=probs[:,:8].argmax(1)
    rank=np.argsort(-probs[:,:8],axis=1)
    pred=probs.argmax(1)
    def measure(mask):
        chosen=mask&early
        return dict(n=int(mask.sum()),immediate=int(chosen.sum()),matched=int((mask&(pred==y)).sum()),
            replies_correct=int((chosen&(best==y)).sum()),
            replies_top3=int((chosen&(rank[:,:3]==y[:,None]).any(1)).sum()),
            association_baseline=int((chosen&(base==y)).sum()))
    result=dict(overall=measure(np.ones(len(y),bool)),loss=round(nll(raw,y),5),thresholds={})
    result['baseline']='Next-card frequency per training trigger and responder deck member. Excludes same-tick ties.'
    p=probs[np.arange(len(y)),best]
    for t in (.20,.25,.30,.35,.40,.50,.60):
        # Include cases where there was no reply in the denominator.
        eligible=p>=t
        result['thresholds'][str(t)]=dict(n=int(eligible.sum()),hits=int((eligible&(best==y)).sum()),
            mean_score=round(float(p[eligible].mean()),4) if eligible.any() else None)
    result['recent_cycle']=measure(x[:,THEIRS+3]>0)
    result['no_history']=measure(x[:,THEIRS]==0)
    return result

def main(steps=6400,batch=3072,seed=141231):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    z=data()
    train=np.flatnonzero(z['group']>=3)
    dev=np.flatnonzero(z['group']==2)
    test=np.flatnonzero(z['group']<2)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    print(len(train),len(dev),len(test),device,flush=True)
    model=Reply().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005,foreach=False)
    rate=torch.optim.lr_scheduler.OneCycleLR(opt,.003,steps,pct_start=.08)
    subset=rng.choice(dev,size=min(len(dev),40000),replace=False)
    dst=ROOT/'.cache/replies.pt'
    best=np.inf
    start=monotonic()
    records=[]
    for step in range(1,steps+1):
        x,a,y=tensors(z,train[rng.integers(0,len(train),batch)],device)
        opt.zero_grad(set_to_none=True)
        model.train()
        loss=F.cross_entropy(model(x,a),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        rate.step()
        if step in (1,30,steps) or step%400==0:
            logits=validation(model,z,subset,device)
            val=nll(logits,z['y'][subset])
            accuracy=float((logits.argmax(1)==z['y'][subset]).mean())
            if not np.isfinite(val):raise RuntimeError('Numerical instability')
            if val<best:
                best=val
                torch.save(model.state_dict(),dst)
            records.append(dict(step=step,nll=round(val,5),accuracy=round(accuracy,5)))
            print(records[-1],round(monotonic()-start,1),flush=True)
    model.load_state_dict(torch.load(dst,map_location=device,weights_only=True))
    scores=validation(model,z,dev,device)
    temp=round(float(min(np.arange(.84,1.21,.02),key=lambda t:nll(scores,z['y'][dev],float(t)))),2)
    model.cpu().eval()
    x,a,_=tensors(z,dev[:16],'cpu')
    torch.onnx.export(model,(x,a),str(MODEL/'replies.onnx'),opset_version=17,dynamo=False,
         input_names=['ids','ages'],output_names=['scores'],dynamic_axes={k:{0:'batch'} for k in ['ids','ages','scores']})
    (MODEL/'replies.json').write_text(json.dumps(dict(keys=KEYS,temperature=temp))+'\n')
    net=session(MODEL/'replies.onnx',1)
    out=net.run(None,dict(ids=x.numpy(),ages=a.numpy()))[0]
    diff=float(np.max(np.abs(out-model(x,a).detach().numpy())))
    if diff>.001:raise ValueError('ONNX export mismatch')
    results=evaluate(z,test,temp)
    print(results,flush=True)
    payload=dict(source='A1A2CV3/IL_Replay_1115',split='Same grouped battles as anticipation.json',
        task='First friendly card within four seconds of an opponent card, else no response. Complete own deck, event histories and times. No hand or outcome information.',
        train=len(train),dev=len(dev),test=len(test),steps=steps,batch=batch,seed=seed,device=device,
        temperature=temp,export_max_error=diff,log=records,heldout=results)
    (ROOT/'reports/replies.json').write_text(json.dumps(payload,indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=6400)
    p.add_argument('--batch',type=int,default=3072)
    main(**vars(p.parse_args()))

