"""Train on real labels. Entire videos are isolated for development and final evaluation."""
import json,random,sys,time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from app.team import context
from tools.frames import labels,paths

torch.manual_seed(763)
torch.set_num_threads(3)
np.random.seed(763)
random.seed(763)
def prepare(split):
    path=Path(f'.cache/team-{split}.npz')
    if not path.exists():
        xx=[];yy=[];names=[]
        for k,f in enumerate(paths(split)):
            if k%1000==0:print(split,k,len(xx),flush=True)
            boxes=list(labels(f))
            if not boxes:continue
            img=cv2.imread(str(f.with_suffix('.jpg')))
            if img is None: continue
            for b,side in boxes:
                xx.append(context(img,b));yy.append(side);names.append(b.label)
        np.savez(path,x=np.stack(xx),y=np.int64(yy),names=np.array(names))
    d=np.load(path)
    return (torch.from_numpy(d['x']).permute(0,3,1,2).contiguous().float()-127.5)/127.5,torch.from_numpy(d['y']),d['names']

def block(i,j):
    return nn.Sequential(nn.Conv2d(i,j,3,1,1,bias=False),nn.BatchNorm2d(j),nn.SiLU(),nn.MaxPool2d(2))
class Net(nn.Sequential):
    def __init__(self,n=2):
        super().__init__(block(3,16),block(16,32),block(32,56),block(56,80),
            nn.Flatten(),nn.Linear(80*3*2,112),nn.SiLU(),nn.Dropout(.1),nn.Linear(112,n))
def fit():
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    x,y,_=prepare("train")
    test,target,_=prepare("dev")
    print(x.shape,test.shape,float(y.float().mean()),device,flush=True)
    net=Net().to(device)
    b=256
    epochs=int(sys.argv[1]) if len(sys.argv)>1 else 20
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.004,epochs=epochs,steps_per_epoch=(len(x)+b-1)//b,pct_start=.15)
    test=test.to(device)
    x=x.to(device)
    y=y.to(device)
    best=0.
    for ep in range(epochs):
        net.train()
        t=time.monotonic()
        for ids in torch.randperm(len(x)).split(b):
            ids=ids.to(device)
            inp=x[ids]
            if random.random()<.5:inp=inp.flip(3)
            # Random shifts approximate detector noise. Keep the team palette intact.
            inp=F.pad(inp,(4,4,4,4),mode='replicate')
            a=random.randrange(9);d=random.randrange(9)
            inp=inp[:,:,a:a+48,d:d+40]
            jitter=torch.rand((len(ids),2,1,1),device=device)
            inp=inp*(.72+jitter[:,0:1]*.52)+jitter[:,1:2]*.3-.15
            if random.random()<.22:
                inp=F.avg_pool2d(inp,3,stride=1,padding=1)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(inp),y[ids],label_smoothing=.03)
            loss.backward()
            opt.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            pred=torch.cat([net(part) for part in test.split(256)]).cpu()
            acc=(pred.argmax(1)==target).float().mean().item()
            print(ep,round(acc,5),round(time.monotonic()-t,2),flush=True)
            if acc>best:
                best=acc
                torch.save(net.state_dict(),'.cache/team.pt')
    net=Net().eval()
    net.load_state_dict(torch.load('.cache/team.pt',weights_only=True,map_location='cpu'))
    torch.onnx.export(net,torch.zeros(1,3,48,40),'models/team.onnx',input_names=['bgr'],output_names=['logits'],dynamic_axes={'bgr':{0:'n'},'logits':{0:'n'}},opset_version=17,dynamo=False)
    Path('reports/team-training.json').write_text(json.dumps(dict(train=len(x),dev=len(target),dev_accuracy=best,epochs=epochs,seed=763,device=device),indent=2))
if __name__=='__main__':fit()
