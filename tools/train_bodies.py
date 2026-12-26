"""Refine the unit detector with hand-graded tracks and real square crops."""
from __future__ import annotations
import re,hashlib,json,time,math
from pathlib import Path
import numpy as np
import cv2
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from app import ROOT,MODEL
from app.crops import crop,pad,SIZE
from tools.frames import paths,labels

CACHE=ROOT/'.cache'
def category(vid):
    x=int.from_bytes(hashlib.blake2b(vid.encode(),digest_size=4).digest(),'big')%20
    return 2 if x<3 else 1 if x<5 else 0

def samples():
    cached=CACHE/'body-samples.npz'
    if cached.is_file():
        z=np.load(cached)
        return z['names'].tolist(),z['x'],z['y'],z['split'],z['origin']
    doc=(CACHE/'research/SudhishNeel-clash-royale-detection.md').read_text()
    named={int(i):k for i,k in re.findall(r"'(\d+)': ([\w-]+)",doc)}
    names=[named[i] for i in range(209)]
    data=[];ids=[];split=[];sources=[]
    q=pq.ParquetFile(CACHE/'research/crops.pq')
    for batch in q.iter_batches(batch_size=128,use_threads=False):
        for d in batch.to_pylist():
            img=cv2.imdecode(np.frombuffer(d['image']['bytes'],np.uint8),1)
            data.append(pad(img));ids.append(d['label'])
            split.append(category(d['video_id']));sources.append(d['source'])
    print('Tracks',len(data),np.bincount(split),flush=True)
    for p in paths('train'):
        image=cv2.imread(str(p.with_suffix('.jpg')))
        for b,_ in labels(p):
            if b.label in names:
                data.append(crop(image,b));ids.append(names.index(b.label))
                split.append(0);sources.append('kata')
    np.savez(cached,x=np.stack(data),y=np.int64(ids),names=np.array(names),split=np.uint8(split),origin=np.array(sources))
    return names,np.stack(data),np.int64(ids),np.uint8(split),np.array(sources)

class Residual(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n),nn.SiLU(),
             nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n))
    def forward(self,x):return F.silu(self.body(x)+x)

def net(n):
    layers=[]
    c=3
    for i,k in enumerate([32,64,112,160]):
        layers.extend([nn.Conv2d(c,k,3,padding=1,bias=False),nn.BatchNorm2d(k),nn.SiLU(),nn.MaxPool2d(2)])
        if i:layers.append(Residual(k))
        c=k
    return nn.Sequential(*layers,nn.AvgPool2d(2),nn.Flatten(),nn.Linear(640,384),nn.SiLU(),nn.Dropout(.18),nn.Linear(384,n))

def aug(x):
    n=len(x)
    def rand(*shape):return torch.rand(n,*shape,device=x.device)
    mat=torch.zeros(n,2,3,device=x.device)
    mat[:,0,0]=(.82+rand()*.36)*torch.where(rand()<.5,-1.,1.)
    mat[:,1,1]=.84+rand()*.30
    mat[:,0,1]=(rand()-.5)*.1
    mat[:,1,0]=(rand()-.5)*.09
    mat[:,0,2]=(rand()-.5)*.3
    mat[:,1,2]=(rand()-.5)*.34
    grid=F.affine_grid(mat,x.shape,align_corners=False)
    x=F.grid_sample(x,grid,align_corners=False,padding_mode='border')
    return (x*(.78+rand(1,1,1)*.43)+(rand(1,1,1)-.5)*.36+(rand(3,1,1)-.5)*.17).clamp(-1,1)

def learn():
    torch.set_num_threads(2)
    seed=391
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    names,x,y,split,source=samples()
    print('All',len(y),np.bincount(split),device,flush=True)
    targets=torch.tensor(y,dtype=torch.long,device=device)
    x=torch.from_numpy(x).permute(0,3,1,2)
    model=net(len(names)).to(device)
    steps=3600;batch=112
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.028)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,.003,steps,pct_start=.08)
    count=np.bincount(y[split==0],minlength=len(names))
    p=(split==0)*np.maximum(count[y],20.)**(-.48)*np.where(source=='kata',.65,1.)
    ids=rng.choice(len(y),(steps,batch),p=p/p.sum())
    def tensor(ix):return x[ix].to(device).float()/127.5-1.
    @torch.no_grad()
    def assess(which):
        model.eval()
        ix=np.where(split==which)[0]
        prob=torch.cat([model(tensor(group)) for group in np.array_split(ix,math.ceil(len(ix)/192))]).div(1.15).softmax(1).cpu().numpy()
        ok=prob.argmax(1)==y[ix]
        res={}
        for threshold in [0.,.45,.65,.75,.85,.9]:
            known=prob.max(1)>=threshold
            res[threshold]={'n':int(known.sum()),'correct':int(ok[known].sum()),'accuracy':round(float(ok[known].mean()),5) if known.any() else 0}
        model.train()
        return res
    t=time.perf_counter();best=-1
    for i,ix in enumerate(ids,1):
        logits=model(aug(tensor(ix)))
        loss=F.cross_entropy(logits,targets[torch.tensor(ix,device=device)],label_smoothing=.02)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();lr.step()
        if i%100==0:print(i,round(float(loss.item()),4),round(time.perf_counter()-t,1),flush=True)
        if i%400==0:
            scores=assess(1);print('dev',scores,flush=True)
            if scores[0]['accuracy']>best:
                best=scores[0]['accuracy']
                torch.save(model.state_dict(),CACHE/'bodies.pt')
    model.load_state_dict(torch.load(CACHE/'bodies.pt',weights_only=True,map_location=device))
    test=assess(2)
    print('test',test,flush=True)
    model.cpu().eval()
    torch.onnx.export(model,torch.zeros(1,3,SIZE,SIZE),str(MODEL/'bodies.onnx'),opset_version=17,dynamo=False,
        input_names=['bgr'],output_names=['class'],dynamic_axes={'bgr':{0:'batch'},'class':{0:'batch'}})
    (MODEL/'bodies.json').write_text(json.dumps(names))
    res=dict(train=int((split==0).sum()),dev=int((split==1).sum()),test=int((split==2).sum()),device=device,
        steps=steps,seed=seed,dev_best=best,heldout=test,support={k:int(n) for k,n in zip(names,count)})
    (ROOT/'reports/body-training.json').write_text(json.dumps(res,indent=1)+'\n')
if __name__=='__main__':learn()
