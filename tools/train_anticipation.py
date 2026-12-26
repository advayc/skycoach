"""Learn which cards are probably still hidden. The network gets no enemy hand."""
from __future__ import annotations
from pathlib import Path
import json,time
import numpy as np
import torch
from torch import nn
from app import ROOT, MODEL,DATA
from app.catalog import DEFAULT

def prepare(z):
    n=len(z['keys'])
    lookup={k:i for i,k in enumerate(z['keys'])}
    ids=[lookup[k] for k in DEFAULT['cards']]
    counts=np.isin(z['decks'],ids).sum(1)
    info={}
    for k in range(5,9):
        rows=counts==k
        info[k]={'sides':int(rows.sum()),'wins':int((z['results'][rows]==1).sum()),'draws':int((z['results'][rows]==0).sum())}
    # Descriptive, association-only response rates. Keep minimum evidence and
    # exclude test and validation battles from these tables.
    np.savez_compressed(DATA/'transitions.npz',keys=z['keys'],opportunities=z['opportunities'].astype('int32'),
        replies=z['replies'].astype('int32'))
    test=z['group']<2; dev=z['group']==2; train=z['group']>=3
    return n,train,dev,test,info

def batch_inputs(first,decks,take):
    n=len(first)
    # Index 0 is padding, cleared before the model sees it.
    x=torch.zeros(n,CARD_COUNT)
    y=torch.zeros_like(x)
    y.scatter_(1,decks,1.)
    shown=torch.where(torch.arange(8)[None,:]<take[:,None],first,0)
    x.scatter_(1,shown,1.)
    x[:,0]=0.
    return x,y

@torch.no_grad()
def measure(net,first,decks,pop,device,ks):
    results={}
    net.eval()
    for k in ks:
        valid=torch.nonzero(first[:,k-1],as_tuple=True)[0]
        positive=np.zeros(2,float);retrieved=positive.copy()
        brier=np.zeros(2,float);n=0;bins=np.zeros((10,3))
        for ids in valid.split(2048):
            x,y=batch_inputs(first[ids],decks[ids],torch.full((len(ids),),k))
            pred=torch.sigmoid(net(x.to(device))).cpu()
            n+=len(ids)
            for i,probs in enumerate([pred,pop.expand(len(ids),-1)]):
                scores=probs.masked_fill(x.bool(),0.)
                scores[:,0]=0
                top=scores.topk(3,dim=1)
                hits=y.gather(1,top.indices)
                positive[i]+=hits[:,0].sum().item()
                retrieved[i]+=hits.sum().item()
                brier[i]+=((top.values[:,0]-hits[:,0])**2).sum().item()
                if not i:
                    s=top.values[:,0].numpy()
                    indices=np.minimum(9,(s*10).astype(int))
                    bins[:,0]+=np.bincount(indices,minlength=10)
                    bins[:,1]+=np.bincount(indices,weights=s,minlength=10)
                    bins[:,2]+=np.bincount(indices,weights=hits[:,0].numpy(),minlength=10)
        results[k]=dict(sides=n,model_hit=round(positive[0]/n,5),popular_hit=round(positive[1]/n,5),
          hits=int(positive[0]),popular_hits=int(positive[1]),model_top3_hits=round(retrieved[0]/n,5),
          popular_top3_hits=round(retrieved[1]/n,5),model_brier=round(brier[0]/n,5),popular_brier=round(brier[1]/n,5),
          top1_calibration=[dict(bucket=i,count=int(v),mean=round(p/v,3),actual=round(q/v,3)) for i,(v,p,q) in enumerate(bins) if v])
    return results

def train():
    global CARD_COUNT
    torch.manual_seed(1729);np.random.seed(1729);torch.set_num_threads(2)
    z=dict(np.load(ROOT/'.cache/il/sequences.npz'))
    CARD_COUNT,train,dev,test,overlap=prepare(z)
    print('Main-deck overlap',overlap,flush=True)
    deck=torch.from_numpy(z['decks']).long(); first=torch.from_numpy(z['first']).long()
    t_ids=torch.from_numpy(np.flatnonzero(train))
    popular=torch.bincount(deck[train].flatten(),minlength=CARD_COUNT)/len(t_ids)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    net=nn.Sequential(nn.Linear(CARD_COUNT,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                      nn.Dropout(.08),nn.Linear(256,CARD_COUNT))
    net[-1].bias.data.fill_(-3.4)
    net.to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    steps=4100
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.005,steps,pct_start=.09)
    best=-1.;checkpoint=None
    start=time.perf_counter();trace=[]
    for step in range(1,steps+1):
        ix=t_ids[torch.randint(len(t_ids),(1536,))]
        take=torch.randint(1,8,(len(ix),))
        x,y=batch_inputs(first[ix],deck[ix],take)
        x=x.to(device); y=y.to(device)
        logits=net(x)
        per_card=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')
        loss=(per_card*(1-x)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
        if step%500==0 or step in (100,steps):
            val=measure(net,first[dev],deck[dev],popular,device,[2,4,6])
            quality=float(np.mean([v['model_hit'] for v in val.values()]))
            if quality>best:
                best=quality
                checkpoint={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            trace.append(dict(step=step,bce=round(loss.item(),4),dev_top1=round(quality,5)))
            print(trace[-1],round(time.perf_counter()-start,1),flush=True)
            net.train()
    net.load_state_dict(checkpoint)
    heldout=measure(net,first[test],deck[test],popular,device,range(1,8))
    for k,m in heldout.items(): print(k,m['sides'],m['model_hit'],m['popular_hit'],flush=True)
    net.cpu().eval()
    torch.onnx.export(net,torch.zeros(1,CARD_COUNT),str(MODEL/'anticipation.onnx'),
        opset_version=17,dynamo=False,input_names=['observed'],output_names=['logits'])
    (MODEL/'anticipation.json').write_text(json.dumps(z['keys'].tolist()))
    result=dict(source='A1A2CV3/IL_Replay_1115',seed=1729,split='BLAKE2b-64(replay_tag) mod 20. 0–1 test, 2 dev, 3–19 train.',
        train=int(train.sum()//2),dev=int(dev.sum()//2),test=int(test.sum()//2),device=device,events=int(z['events']),
        matched_plays=int(z['used']),excluded=int(z['dropped']),deck_overlap=overlap,history=trace,heldout=heldout)
    (ROOT/'reports/anticipation.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':train()
