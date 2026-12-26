"""Small next-play ranker trained locally. Hold out complete battles."""
from __future__ import annotations
from pathlib import Path
from time import monotonic
import argparse,json,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from app import ROOT,MODEL
from tools.turns import STORAGE,KEYS,ME,OTHER,SEEN,COLS

class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        width=32
        self.lookup=nn.Embedding(len(KEYS),width,padding_idx=0)
        self.incoming=nn.Sequential(nn.Linear(width*(ME+OTHER+1)+7,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.08))
        self.mix=nn.Sequential(nn.Linear(256,384),nn.SiLU(),nn.Dropout(.07),nn.Linear(384,256))
        self.norm=nn.LayerNorm(256)
        self.scores=nn.Linear(256,len(KEYS)+COLS+1)
        self.scores.bias.data[0]=-18.
    def forward(self,ids,ages):
        tokens=self.lookup(ids)
        turn=ages[:,0:1]
        recency=torch.clip(ages[:,1:]/300.,0,1)
        scales=torch.cat([turn/6000.,(turn>=2400.).float(),(turn>=3600.).float(),(turn>=4800.).float(),
             recency,(ids[:,ME+OTHER:]>0).float().mean(1,keepdim=True)],1)
        hist=tokens[:,:ME+OTHER].flatten(1)
        known=tokens[:,ME+OTHER:].sum(1)*.35
        h=self.incoming(torch.cat([hist,known,scales],1))
        h=self.norm(h+self.mix(h))
        all_logits=self.scores(h)
        base=all_logits[:,:len(KEYS)]
        extra=all_logits[:,len(KEYS):-1]
        logits=base.scatter_add(1,ids,extra*(ids>0).float())
        return logits,all_logits[:,-1]

def samples():
    arrays=[]
    paths=sorted((STORAGE/'turns').glob('part-*.npz'))
    assert len(paths)==32
    for p in paths:
        z=np.load(p)
        arrays.append({k:z[k] for k in ('x','ages','y','group','time')})
    data={k:np.concatenate([x[k] for x in arrays]) for k in arrays[0]}
    return data

def tensors(z,ix,device):
    return [torch.from_numpy(z[k][ix]).to(device=device,dtype=dt)
           for k,dt in [('x',torch.long),('ages',torch.float32),('y',torch.long),('time',torch.float32)]]

@torch.no_grad()
def valid(net,z,idx,device,temps=(1.,)):
    net.eval()
    losses=np.zeros(len(temps))
    hits=0
    for i in range(0,len(idx),4096):
        x,a,y,t=tensors(z,idx[i:i+4096],device)
        pred,_=net(x,a)
        hits+=int((pred.argmax(1)==y).sum().item())
        for k,temp in enumerate(temps):losses[k]+=F.cross_entropy(pred/temp,y,reduction='sum').item()
    return losses/len(idx),hits/len(idx)

def evaluate(z,idx,pop):
    from app.runtime import session,softmax
    net=session(MODEL/'turns.onnx',2)
    temp=json.loads((MODEL/'turns.json').read_text())['temperature']
    rows={k:np.zeros(8,np.float64) for k in ['all','five_plays','complete','shown','high_score']}
    buckets=np.zeros((10,3))
    # Only the training distribution supplies a fallback when fewer than five
    # previous plays have been observed. No held-out counts enter predictions.
    for i in range(0,len(idx),4096):
        ix=idx[i:i+4096];n=len(ix)
        x=z['x'][ix].astype('int64');a=z['ages'][ix].astype('float32')
        logits,head=net.run(None,{'ids':x,'ages':a})
        logits[:,0]=-1e6
        p=softmax(logits/temp)
        top=p.argmax(1); score=p[np.arange(n),top]
        y=z['y'][ix]
        seen=x[:,ME+OTHER:]
        seen_count=(seen!=0).sum(1)
        others=np.broadcast_to(pop,(n,len(pop))).copy()
        others[np.arange(n)[:,None],x[:,:4]]=0
        baseline=np.where(x[:,4]>0,x[:,4],others.argmax(1))
        three=(np.argpartition(p,-3,axis=1)[:,-3:]==y[:,None]).any(1)
        right=top==y;baseline_right=baseline==y
        bins=np.minimum(9,(score*10).astype('int64'))
        buckets[:,0]+=np.bincount(bins,minlength=10)
        buckets[:,1]+=np.bincount(bins,weights=score,minlength=10)
        buckets[:,2]+=np.bincount(bins,weights=right,minlength=10)
        early=z['time'][ix]<=80
        rapid=1/(1+np.exp(-head))
        for tag,mask in [('all',np.ones(n,bool)),('five_plays',x[:,4]!=0),('complete',seen_count==8),
                         ('shown',(score>=.30)&(x[:,3]!=0)),('high_score',score>=.50)]:
            rows[tag]+=np.array([mask.sum(),right[mask].sum(),three[mask].sum(),baseline_right[mask].sum(),score[mask].sum(),
                         ((score[mask]-right[mask])**2).sum(),((rapid[mask]-early[mask])**2).sum(),early[mask].sum()])
    out={}
    for tag,(n,c,k,b,conf,brier,early,frequent) in rows.items():
        out[tag]=dict(examples=int(n),hits=int(c),top3=int(k),cycle_hits=int(b),mean_confidence=round(conf/n,5),
                      top_brier=round(brier/n,5),within_four_brier=round(early/n,5),within_four=int(frequent))
    out['calibration']=[dict(bin=i,n=int(n),mean=round(x/n,4),actual=round(hit/n,4)) for i,(n,x,hit) in enumerate(buckets) if n>0]
    return out

def main(steps,batch_size):
    seed=912173
    np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    z=samples()
    train,dev,test=[np.flatnonzero(m).astype('int32') for m in [z['group']>=3,z['group']==2,z['group']<2]]
    print('Samples',len(train),len(dev),len(test),device,flush=True)
    pop=np.bincount(z['y'][train],minlength=len(KEYS))
    dev_subset=np.random.choice(dev,65536,replace=False)
    model=Rank().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.0035,steps,pct_start=.08)
    path=ROOT/'.cache/turns.pt'
    start=monotonic()
    log=[];best=float('inf')
    for step in range(1,steps+1):
        rand=train[np.random.randint(len(train),size=batch_size)]
        xs,ages,y,t=tensors(z,rand,device)
        model.train();opt.zero_grad(set_to_none=True)
        scores,early=model(xs,ages)
        loss=F.cross_entropy(scores,y)+.24*F.binary_cross_entropy_with_logits(early,(t<=80).float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step();scheduler.step()
        if step==30 or step%400==0 or step==steps:
            (v,),acc=valid(model,z,dev_subset,device)
            log.append(dict(step=step,dev_loss=round(v,5),accuracy=round(acc,5)))
            print(log[-1],'elapsed',round(monotonic()-start,1),flush=True)
            if v<best:
                best=v
                torch.save(model.state_dict(),path)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    temps=np.arange(.88,1.19,.02)
    losses,_=valid(model,z,dev,device,temps)
    temp=round(float(temps[losses.argmin()]),3)
    model.cpu().eval()
    inputs=tensors(z,dev[:4],'cpu')[:2]
    torch.onnx.export(model,tuple(inputs),str(MODEL/'turns.onnx'),opset_version=17,dynamo=False,
         input_names=['ids','ages'],output_names=['scores','early'],
         dynamic_axes={k:{0:'batch'} for k in ['ids','ages','scores','early']})
    (MODEL/'turns.json').write_text(json.dumps(dict(keys=KEYS,temperature=temp))+'\n')
    results=evaluate(z,test,pop)
    print('Held out',results,flush=True)
    report=dict(source='A1A2CV3/IL_Replay_1115',split='Same replay groups as anticipation.json',
        train=len(train),dev=len(dev),test=len(test),steps=steps,batch=batch_size,seed=seed,device=device,
        temperature=temp,log=log,heldout=results)
    (ROOT/'reports/turns.json').write_text(json.dumps(report,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=7000)
    p.add_argument('--batch-size',type=int,default=3072)
    main(**vars(p.parse_args()))
