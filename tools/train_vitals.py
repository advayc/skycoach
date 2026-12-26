"""Train a small visual estimate from annotated bar positions and measured fill.

Fill is a pixel-derived proxy. Validation with this target cannot establish
accuracy in game HP units. Occluded and ambiguous labels stay out of training.
"""
from pathlib import Path
import json,random,time
import numpy as np,cv2
import torch
from torch import nn
from torch.nn import functional as F
from app import ROOT,MODEL
from app.vitals import patch
from tools.frames import paths,labels
from tools.train_team import block
from app.arena import CARDS,identity

def fraction(img,points,side):
    (x,y),(r,d)=points
    w=r-x
    if w<36 or w>95 or d-y<11 or d-y>27 or x<0 or r>img.shape[1]-1:return None
    left=round(x+16);right=round(r-3)
    yy=round((y+d)/2)
    a=img[yy-2:yy+3,left:right]
    if a.shape[0]!=5:return None
    b,g,red=np.median(a,axis=0).T
    if side:
        full=(red>174)&(red-g>53)&(red-b>26)
        flash=(red>207)&(g>139)&(b>137)
        dark=(red<162)&(g<118)&(b<132)
    else:
        full=(b>180)&(g>137)&(b-red>47)
        flash=(b>213)&(g>206)&(red>164)
        dark=(b<166)&(g<156)&(red<128)
    filled=full|flash
    if np.mean(filled|dark)<.78:return None
    # Require one monotone prefix, allowing a few bad pixels near edges.
    cost=np.r_[0,np.cumsum(dark)]+np.r_[np.cumsum(filled[::-1])[::-1],0]
    n=int(cost.argmin())
    if cost[n]>max(2,.12*len(full)):return None
    if n==0 and not np.all(dark[:5]):return None
    return float(np.clip(n/len(full),.03,1.))

def associate(img,p):
    boxes=[(b,s) for b,s in labels(p) if CARDS.get(identity(b.label),{}).get('kind') in ('troop','building')]
    anchors=[]
    for raw in json.loads(p.read_text())['shapes']:
        if raw['label'] not in ('bar0','bar1'):continue
        side=int(raw['label'][-1])
        pt=raw['points'];(x,y),(r,d)=pt
        anchors.append(((x+r)/2,(y+d)/2,side,fraction(img,pt,side)))
    edges=[];near=set()
    for i,(b,s) in enumerate(boxes):
        for j,(x,y,team,f) in enumerate(anchors):
            if team!=s:continue
            dx=abs(b.x-x);dy=y-b.y+b.h*.5+6
            if dx<25 and abs(dy)<43:near.add(i)
            if dx<12 and -28<=dy<=24:edges.append((dx+abs(dy)*.58,i,j))
    seen=set();taken=set()
    for _,i,j in sorted(edges):
        if i in seen or j in taken:continue
        seen.add(i);taken.add(j)
        target=anchors[j][-1]
        if target is not None:yield boxes[i][0],1.,target
    for i,(b,s) in enumerate(boxes):
        if i not in near:yield b,0.,1.

def data(split):
    path=ROOT/'.cache'/('vitals-'+split+'.npz')
    if not path.is_file():
        examples=[];targets=[]
        for k,p in enumerate(paths(split)):
            img=cv2.imread(str(p.with_suffix('.jpg')))
            for b,v,y in associate(img,p):
                examples.append(patch(img,b));targets.append([v,y])
        np.savez(path,x=np.stack(examples),y=np.float32(targets))
    z=np.load(path)
    x=(torch.from_numpy(z['x']).float().permute(0,3,1,2).contiguous()-127.5)/127.5
    y=torch.from_numpy(z['y'])
    print(split,len(x),'bars',int(y[:,0].sum()),flush=True)
    return x,y

def model():
    return nn.Sequential(block(3,16),block(16,24),block(24,48),block(48,64),nn.Flatten(),
                         nn.Linear(64*2*4,96),nn.SiLU(),nn.Dropout(.08),nn.Linear(96,2),nn.Sigmoid())
@torch.no_grad()
def metrics(net,x,y):
    pred=torch.cat([net(a) for a in x.split(384)]).cpu()
    visible=pred[:,0]>.80
    truth=y[:,0]==1
    valid=visible&truth
    diff=(pred[valid,1]-y[valid,1]).abs()
    estimate=torch.where(visible,pred[:,1],1.)
    return dict(n=len(y),bars=int(truth.sum()),kept=int(visible.sum()),confirmed=int(valid.sum()),
       precision=round(float(valid.sum()/visible.sum().clamp_min(1)),4),
       recall=round(float(valid.sum()/truth.sum()),4),
       proxy_mae=round(float(diff.mean()),4) if len(diff) else None,
       overall_proxy_mae=round(float((estimate-y[:,1]).abs().mean()),4),
       no_bar_mae=round(float((1-y[:,1]).abs().mean()),4))

def fit():
    seed=1534
    torch.manual_seed(seed);random.seed(seed);torch.set_num_threads(2)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    (x,y),(v,vy),(t,ty)=[data(split) for split in ('train','dev','test')]
    x=x.to(device);y=y.to(device);v=v.to(device)
    net=model().to(device);epochs=23
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.021)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=epochs,steps_per_epoch=(len(x)+255)//256,pct_start=.1)
    saved=ROOT/'.cache/vitals.pt'
    best=1e3
    start=time.monotonic()
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(x)).split(256):
            ix=idx.to(device)
            batch=F.pad(x[ix],(4,4,6,6),mode='replicate')
            left=random.randrange(9);top=random.randrange(13)
            batch=batch[:,:,top:top+40,left:left+64]
            batch=batch*random.uniform(.84,1.14)+random.uniform(-.09,.09)
            if random.random()<.2:batch=F.avg_pool2d(batch,3,1,1)
            target=y[ix]
            out=net(batch)
            loss=F.binary_cross_entropy(out[:,0],target[:,0])+5.*(target[:,0]*(out[:,1]-target[:,1]).abs()).sum()/target[:,0].sum().clamp_min(1.)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
        net.eval()
        perf=metrics(net,v,vy)
        print(ep,round(time.monotonic()-start,1),perf,flush=True)
        rank=perf['overall_proxy_mae']+.08*(1-perf['precision'])
        if rank<best:
            best=rank;dev=perf
            torch.save(net.state_dict(),saved)
    net.cpu().eval()
    net.load_state_dict(torch.load(saved,map_location='cpu',weights_only=True))
    test=metrics(net,t,ty)
    print('test',test,flush=True)
    torch.onnx.export(net,torch.zeros(1,3,40,64),str(MODEL/'vitals.onnx'),opset_version=17,dynamo=False,
        input_names=['bgr'],output_names=['estimates'],dynamic_axes={'bgr':{0:'n'},'estimates':{0:'n'}})
    (ROOT/'reports/vitals.json').write_text(json.dumps(dict(seed=seed,epochs=epochs,source='KataCR annotated bar positions + pixel heuristic for fill. Not labeled troop HP.',train=len(x),dev=dev,test=test),indent=1)+'\n')
if __name__=='__main__':fit()
