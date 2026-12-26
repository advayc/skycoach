import time, random,sys,json
from pathlib import Path
import cv2
import numpy as np
from app.detector import Detector,TOWERS,IGNORE
from tools.frames import paths,labels,iou

def evaluate(net,files):
    scores=[]
    for f in files:
        img=cv2.imread(str(f.with_suffix('.jpg')))
        gt=list(labels(f))
        t=time.perf_counter()
        pred=net(img,.08)
        latency=(time.perf_counter()-t)*1000
        used=set()
        results=[]
        for b in pred:
            if b.label in TOWERS or b.label in IGNORE:continue
            overlap,i=max(((iou(a,b),j) for j,(a,_) in enumerate(gt) if j not in used and a.label==b.label),default=(0,-1))
            ok=overlap>=.5
            if ok:used.add(i)
            results.append((b.score,ok))
        scores.append((latency,len(gt),results))
    return scores

def summarize(rows,thresh):
    lat,n,events=zip(*rows)
    dt=[ok for e in events for score,ok in e if score>=thresh]
    return dict(n=len(rows),truth=sum(n),detections=len(dt),correct=sum(dt),precision=round(sum(dt)/max(1,len(dt)),4),recall=round(sum(dt)/sum(n),4),f1=round(2*sum(dt)/(sum(n)+len(dt)),4),p50_ms=round(np.median(lat),2),p95_ms=round(np.percentile(lat,95),2))
if __name__=='__main__':
    frames=list(paths('dev')); random.Random(351).shuffle(frames);frames=frames[:int(sys.argv[1]) if len(sys.argv)>1 else 120]
    data={}
    for net in ['y8.640','y9.640','y8.512','y9.512','y8.800','y9.800']:
        d=Detector(Path('.cache/research/'+net+'.onnx'))
        rows=evaluate(d,frames)
        data[net]={str(t):summarize(rows,t) for t in [.12,.20,.27,.35,.45,.55,.70]}
        best=max(data[net].items(),key=lambda x:x[1]['f1'])
        print(net,best,flush=True)
        Path('.cache/field-compare.json').write_text(json.dumps(data,indent=2))
