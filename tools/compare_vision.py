"""Check our compact native exports against ONNX on the same development inputs."""
from pathlib import Path
from time import perf_counter
import argparse
import cv2,json,numpy as np
from app import ROOT,MODEL
from app.runtime import session
from app.coreml import Classifier
from app.hud import centers,portrait,read_crop
from tools.latency import distribution

def sample(name,r,n):
    # Background, edge and portrait patches. This checks numerical agreement,
    # not classification accuracy.
    h,w={'hand':(48,40),'team':(48,40),'vitals':(40,64),'bodies':(64,64)}[name]
    imgs=[]
    for i in range(n):
        frame=r.randrange(76,995)
        img=cv2.imread(str(ROOT/f'.cache/frames87/{frame:04}.jpg'))
        if name=='hand':
            x,y,a,b=r.choice(centers(True,937))
            crop=read_crop(img,x,y,a,b)
        else:
            y=r.randrange(178,705);x=r.randrange(60,411)
            crop=cv2.resize(img[y:y+64,x:x+64],(w,h))
        imgs.append(crop)
    return (np.stack(imgs).astype('float32').transpose(0,3,1,2)-127.5)/127.5

def measure(name,path,steps=50):
    import random
    rng=random.Random(15)
    n=Classifier.batches[name]
    cpu=session(MODEL/f'{name}.onnx',1,providers=['CPUExecutionProvider'])
    ml=Classifier(path/f'{name}.mlpackage')
    data=sample(name,rng,52)
    times=[[],[]]
    match=total=0
    peak=0.
    delta=[]
    for i in range(steps+5):
        a=rng.choice([1,4,n,n+2]) if name!='hand' else 9
        start=rng.randrange(0,len(data)-a)
        x=data[start:start+a]
        outs={}
        for j in ((0,1) if i%2 else (1,0)):
            m=(cpu,ml)[j]
            before=perf_counter()
            outputs=m.run(None,{'bgr':x})[0]
            duration=(perf_counter()-before)*1000
            if i>=5:times[j].append(duration)
            outs[j]=outputs
        if i>=5:
            peak=max(float(np.max(abs(outs[0]-outs[1]))),peak)
            delta.append(float(np.mean(abs(outs[0]-outs[1]))))
            total+=a
            if name=='vitals': match+=np.sum((outs[0][:,0]>.8)==(outs[1][:,0]>.8))
            else:match+=np.sum(outs[0].argmax(1)==outs[1].argmax(1))
    return dict(onnx=distribution(times[0]),coreml=distribution(times[1]),total=total,same=int(match),mae=round(float(np.mean(delta)),6),peak=round(peak,5))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dir',type=Path,default=MODEL)
    parser.add_argument('--steps',type=int,default=50)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/accelerator.json')
    args=parser.parse_args()
    results={}
    for name in ['hand','team','bodies','vitals']:
        results[name]=measure(name,args.dir,args.steps)
        print(name,results[name],flush=True)
        args.out.write_text(json.dumps(results,indent=1)+'\n')
