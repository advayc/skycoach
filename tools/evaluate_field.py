"""IoU matching with strict unit identity. The upstream detector may have seen this corpus."""
from collections import Counter,defaultdict
import time,json
import numpy as np,cv2
from app import ROOT
from app.detector import Detector,TOWERS,IGNORE
from app.team import Team
from app.crops import Crops,classify_units
from app.arena import Arena
from tools.frames import paths,labels,iou

def totals(counts):
    n,found,hits,teams,sides=map(int,counts)
    return dict(truth=n,predictions=found,matched=hits,matched_side=teams,team_given_box=sides,
                precision=round(hits/max(1,found),4),recall=round(hits/max(1,n),4),
                f1=round(2*hits/max(1,found+n),4),side_f1=round(2*teams/max(1,found+n),4),
                team_accuracy=round(sides/max(1,n),4))
def main():
    arena=Arena(None)
    team=arena.team
    samples=list(paths('test'))
    results=defaultdict(lambda:np.zeros(5,dtype='int64'))
    times=[]
    sources=Counter()
    for i,p in enumerate(samples):
        img=cv2.imread(str(p.with_suffix('.jpg')))
        sources[str(p.relative_to(ROOT/'.cache/kat') if p.is_absolute() else p).split('/')[2]]+=1
        gt=list(labels(p))
        side=team(img,[a for a,_ in gt])
        for (a,j),p in zip(gt,side):
            results[a.label][0]+=1
            results[a.label][4]+=int((p>.5)==j)
        t=time.perf_counter()
        _,pairs=arena.detect(img,img)
        times.append((time.perf_counter()-t)*1000)
        taken=set()
        for b,v in pairs:
            label=b.label
            results[label][1]+=1
            overlap,j=max(((iou(a,b),k) for k,(a,_) in enumerate(gt) if k not in taken and a.label==label),default=(0,-1))
            if overlap>=.5:
                taken.add(j)
                results[label][2]+=1
                results[label][3]+=int((v>.5)==gt[j][1])
        if i%300==0:print(i,flush=True)
    overall=totals(sum(results.values()))
    print(len(samples),sources,overall)
    raw=dict(frames=len(samples),groups=sources,backend=arena.net.backend,fusion=bool(arena.second),
        threshold=arena.threshold,adapted=bool(arena.adapted),iou=.5,known=False,
        duration_ms=dict(zip(['p50','p95','p99'],np.percentile(times,[50,95,99]).round(3))),
        overall=overall,classes={k:totals(c) for k,c in sorted(results.items())})
    (ROOT/'reports/field.json').write_text(json.dumps(raw,indent=1)+'\n')
if __name__=='__main__':main()
