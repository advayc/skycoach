"""Learn hand recognition from card reference views with color, selection and UI occlusion augmentation."""
from __future__ import annotations
import json,random,time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from app import DATA,MODEL,ROOT
from tools.train_team import Net

def sources():
    pool=ROOT/'.cache/inputs'
    refs={}
    for key,c in json.loads((DATA/'cards.json').read_text()).items():
        forms=['']+(['-evo'] if c['cycles'] else [])+(['-hero'] if c['hero'] else [])
        for suffix in forms:
            name=key+suffix
            png=pool/'icons'/(key+suffix.replace('-evo','-ev1')+'.png')
            webp=pool/'refs'/(name+'.webp')
            choices=[f for f in [png,webp,pool/"old"/png.name] if f.is_file()]
            assert choices,name
            refs[name]=choices
    return refs

def samples(refs):
    labels=['unknown']+list(refs)
    data=[]; targets=[]
    for idx,k in enumerate(labels[1:],1):
        for p in refs[k]:
            rgba=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
            if rgba.shape[-1]==4:
                y,x=np.where(rgba[:,:,3]>208)
                rgba=rgba[y.min():y.max()+1,x.min():x.max()+1,:3]
            data.append(cv2.resize(rgba,(80,96),interpolation=cv2.INTER_AREA));targets.append(idx)
    # Unrelated interface fragments and arena textures teach an explicit rejection class.
    unknown=[]
    g=random.Random(204)
    paths=sorted((ROOT/'.cache/kat/WTY_20240301').rglob('*.jpg'))
    for path in g.sample(paths,50):
        img=cv2.imread(str(path))
        for _ in range(6):
            x=g.randint(0,img.shape[1]-100);y=g.randint(0,img.shape[0]-120)
            unknown.append(cv2.resize(img[y:y+120,x:x+100],(80,96)))
    return labels,torch.tensor(np.stack(data+unknown)).permute(0,3,1,2).float()/127.5-1,torch.tensor(targets+[0]*len(unknown))

def augment(img,y):
    device=img.device
    n=len(y)
    def rand(*s):return torch.rand((n,*s),device=device)
    one=rand(1,1,1)
    # Variable scale and vertical offset for tapped cards, shifted borders and next-slot sizes.
    theta=torch.zeros(n,2,3,device=device)
    theta[:,0,0]=.62+rand()*.48
    theta[:,1,1]=.58+rand()*.50
    theta[:,0,2]=rand()*.30-.15
    theta[:,1,2]=rand()*.54-.29
    theta[:,0,1]=(rand()-.5)*.10
    theta[:,1,0]=(rand()-.5)*.07
    grid=F.affine_grid(theta,(n,3,48,40),align_corners=False)
    x=F.grid_sample(img,grid,padding_mode='border',align_corners=False)
    # Low-elixir hand states are desaturated. Do not rely on border color.
    grey=x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:]*.299
    # The game masks cards that cost too much with a moving radial wipe.
    # Desaturated art beneath a translucent white wedge is still identifiable.
    gray_state=one<.47
    x=torch.where(gray_state,grey,x)
    angle=torch.atan2(grid[...,0],-grid[...,1]).unsqueeze(1)
    turn=torch.remainder(angle/(2*torch.pi)+1,1)
    alpha=(.24+rand(1,1,1)*.47)*gray_state*(turn>rand(1,1,1))
    x=x*(1-alpha)+alpha
    # Some captured inputs have desktop key hints near the center.
    if random.random()<.43:
        k=(grid[...,0].unsqueeze(1)-.16).square()+(grid[...,1].unsqueeze(1)-.18).square()
        x=torch.where(k<rand(1,1,1)*.048,x*.43+(rand(1,1,1)-.38)*.88,x)
    x=x*(.5+rand(1,1,1)*.77)+(rand(1,1,1)-.62)*.64+(rand(3,1,1)-.5)*.14
    if random.random()<.4:
        x=F.avg_pool2d(x,3,1,padding=1)
    # Cost bubbles, motion dimming and highlights around borders.
    mask=(grid[...,0].unsqueeze(1)-.1).square()+(grid[...,1].unsqueeze(1)-.96).square()
    x=torch.where(mask<rand(1,1,1)*.21,rand(3,1,1)*2-1,x)
    if random.random()<.3:
        x=x+(rand(1,48,40)-.5)*.2
    solid=(y[:,None,None,None]==0)&(rand(1,1,1)<.30)
    x=torch.where(solid,rand(3,1,1)*2-1,x)
    return x.clamp(-1,1)

def train():
    seed=4412
    torch.manual_seed(seed)
    random.seed(seed)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(3)
    labels,x,y=samples(sources())
    x=x.contiguous().to(device);y=y.to(device)
    n=len(labels)
    net=Net(n).to(device)
    # A larger penultimate layer for 188 variants.
    net[5]=nn.Linear(480,288).to(device);net[-1]=nn.Linear(288,n).to(device)
    print(n,len(x),device,flush=True)
    freq=torch.bincount(y.cpu()); w=1./freq[y.cpu()].float();w[y.cpu()==0]*=25.
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    steps=3100
    batch=256
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.004,steps,pct_start=.08)
    all_ids=torch.multinomial(w,steps*batch,True).view(steps,batch).to(device)
    start=time.perf_counter()
    for i,idx in enumerate(all_ids):
        ids=y[idx]
        inp=augment(x[idx],ids)
        opt.zero_grad(set_to_none=True)
        pred=net(inp)
        loss=F.cross_entropy(pred,ids,label_smoothing=.02)
        loss.backward()
        opt.step();sch.step()
        if (i+1)%100==0:
            print(i+1,round(loss.item(),4),round((pred.argmax(1)==ids).float().mean().item(),4),round(time.perf_counter()-start,1),flush=True)
    net=net.cpu().eval()
    torch.save(net.state_dict(),'.cache/hand.pt')
    torch.onnx.export(net,torch.zeros(1,3,48,40),str(MODEL/'hand.onnx'),
          input_names=['bgr'],output_names=['logits'],dynamic_axes={'bgr':{0:'n'},'logits':{0:'n'}},opset_version=17,dynamo=False)
    (MODEL/'hand.json').write_text(json.dumps(labels)+'\n')
    (ROOT/'reports/hand-training.json').write_text(json.dumps(dict(forms=n-1,seed=seed,crops_seen=steps*batch,device=device,negatives=int(freq[0]),reference_images=len(y)-int(freq[0])),indent=2))
if __name__=='__main__':train()
