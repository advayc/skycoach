"""Fine-tune a compact 208-class proposal model on a local Mac.
No data, credentials, or checkpoints leave the machine. Do not overwrite the
reference detector until validation has finished on both generations of footage.
"""
import argparse, math, json, os, time, mmap, random
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import numpy as np
import cv2
from tools.export_detector import ALLOWED,torch,nn
from tools.fine_index import INDEX,DST,NAMES
from app import ROOT
from ultralytics.utils.loss import v8DetectionLoss

SOURCE=ROOT/'.cache/research/y8.pt'

def base():
    with torch.serialization.safe_globals(ALLOWED):
        m=torch.load(SOURCE,weights_only=True,map_location='cpu')['model'].float()
    old=[m.names[i] for i in range(len(m.names))]
    assert old==NAMES[:len(old)]
    head=m.model[-1]
    head.nc=len(NAMES)
    head.no=head.nc+head.reg_max*4
    head.export=False
    m.names=dict(enumerate(NAMES))
    m.yaml['nc']=head.nc
    # New variants start with the parent's features, with a conservative prior.
    for seq in head.cv3:
        before=seq[-1]
        after=nn.Conv2d(before.in_channels,head.nc,1,bias=True)
        with torch.no_grad():
            after.weight[:len(old)].copy_(before.weight)
            after.bias[:len(old)].copy_(before.bias)
            for j in range(len(old),len(NAMES)):
                k=NAMES[j].removesuffix('-hero').removesuffix('-evolution')
                if k in old:
                    i=old.index(k)
                    after.weight[j].copy_(before.weight[i])
                    after.bias[j].copy_(before.bias[i]-2.4)
                else:
                    after.weight[j].copy_(before.weight.mean(0))
                    after.bias[j].copy_(before.bias.mean()-1)
        seq[-1]=after
    return m

class Sampling:
    def __init__(self,seed,res,batch,ratio):
        self.r=random.Random(seed)
        self.height=res
        self.width=round(res*568/896/32)*32
        self.batch=batch
        self.ratio=ratio
        self.index=json.loads(INDEX.read_text())
        assert self.index['labels']==NAMES
        self.stream=(DST/'records').open('rb')
        self.data=mmap.mmap(self.stream.fileno(),0,access=mmap.ACCESS_READ)

    def draw(self,idx):
        r=self.r
        p,sz,raw=r.choice(self.index['synthetic' if r.random()<self.ratio else 'real'])
        image=cv2.imdecode(np.frombuffer(self.data[p:p+sz],np.uint8),1) if sz else cv2.imread(p)
        w=self.width
        h=self.height
        sx=r.uniform(.92,1.12)
        sy=sx*r.uniform(.97,1.03)
        dx=(1-sx)*.5+r.uniform(-.04,.04)
        dy=(1-sy)*.5+r.uniform(-.04,.04)
        image=cv2.warpAffine(image,np.float32([[sx*w/568,0,dx*w],[0,sy*h/896,dy*h]]),(w,h),borderMode=cv2.BORDER_REPLICATE)
        flip=r.random()<.5
        if flip:image=cv2.flip(image,1)
        if r.random()<.36:
            tw=int(r.uniform(.59,.92)*w)
            small=cv2.resize(image,(tw,round(tw*h/w)),interpolation=cv2.INTER_AREA)
            image=cv2.resize(small,(w,h))
        img=cv2.convertScaleAbs(image,alpha=r.uniform(.84,1.1),beta=r.uniform(-9,11))
        boxes=[]
        for k,x,y,a,b in raw:
            x,a=max(0,x*sx/568+dx),min(1,a*sx/568+dx)
            y,b=max(0,y*sy/896+dy),min(1,b*sy/896+dy)
            if a-x<.009 or b-y<.006:continue
            cx=(a+x)/2
            boxes.append((idx,k,(1-cx if flip else cx),(b+y)/2,a-x,b-y))
        return img,boxes
    def sample(self,device):
        rows=[self.draw(i) for i in range(self.batch)]
        labels=torch.from_numpy(np.array([b for _,row in rows for b in row],dtype='float32').reshape(-1,6)).to(device)
        images=torch.from_numpy(np.ascontiguousarray(np.stack([x for x,_ in rows])[:,:,:,::-1])).to(device).permute(0,3,1,2)
        return dict(img=images.float()/255,batch_idx=labels[:,0],cls=labels[:,1:2],bboxes=labels[:,2:])

def train(a):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(a.seed)
    sampler=Sampling(a.seed,a.res,a.batch,a.ratio)
    m=base()
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    m.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
    m=m.to(device).train()
    for i,mod in enumerate(m.model):
        if i<a.freeze:mod.eval()
        for name,p in mod.named_parameters():p.requires_grad_(i>=a.freeze and 'dfl.' not in name)
    params=[p for p in m.parameters() if p.requires_grad]
    print(device,'trainable',sum(p.numel() for p in params),'training plan',vars(a),flush=True)
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.0004,foreach=False)
    start=0
    if a.resume:
        ck=torch.load(a.resume,weights_only=True,map_location='cpu')
        m.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sampler.r.setstate(ck['rng'])
        start=ck['step']
        print('Resuming at',start,flush=True)
    loss_fn=v8DetectionLoss(m)
    t=time.monotonic()
    acc=[]
    for step in range(start+1,a.steps+1):
        batch=sampler.sample(device)
        lr=a.lr*min(1,step/70)*(.15+.85*(1+math.cos(math.pi*(step-1)/a.steps))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        values,_=loss_fn(m(batch['img']),batch)
        values.sum().div(a.batch).backward()
        torch.nn.utils.clip_grad_norm_(params,10)
        opt.step()
        acc.append(values.detach()/a.batch)
        if step in (1,5,10) or step%25==0 or step==a.steps:
            val=torch.stack(acc).mean(0).cpu().numpy()
            if not np.isfinite(val).all():raise ValueError('Non-finite loss')
            elapsed=time.monotonic()-t
            mem=torch.mps.driver_allocated_memory()/2**30 if device=='mps' else 0
            print(f'{step}/{a.steps}: {val.round(4)} | {lr:.6f} | {elapsed:.1f}s {(step-start)*a.batch/elapsed:.2f}fps | {mem:.2f}GiB',flush=True)
            acc.clear()
        if step%a.interval==0 or step==a.steps:
            path=DST/(a.name+f'-{step:05d}.pt')
            tmp=path.with_suffix('.temp')
            torch.save({'step':step,'model':m.state_dict(),'args':vars(a),'optimizer':opt.state_dict(),'rng':sampler.r.getstate()},tmp)
            tmp.replace(path)
            if device=='mps':torch.mps.empty_cache()

def export(path):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    m=base()
    m.load_state_dict(ck['model'])
    m.eval()
    m.args={}
    name=path.with_suffix('.800.mlpackage')
    from tools.export_apple import export_model
    export_model(m,name)
    name.with_suffix('.json').write_text(json.dumps(NAMES))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=831)
    ap.add_argument('--steps',type=int,default=2400)
    ap.add_argument('--interval',type=int,default=400)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--res',type=int,default=640)
    ap.add_argument('--freeze',type=int,default=8)
    ap.add_argument('--lr',type=float,default=.00035)
    ap.add_argument('--ratio',type=float,default=.62)
    ap.add_argument('--resume')
    ap.add_argument('--name',default='adapt')
    ap.add_argument('--export',type=Path)
    args=ap.parse_args()
    if args.export:export(args.export)
    else:train(args)
