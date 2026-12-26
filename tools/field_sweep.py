"""Match-level development folds for choosing between the fast and tuned readers."""
from __future__ import annotations
from dataclasses import astuple
from itertools import chain
import argparse,json
from pathlib import Path
import cv2,numpy as np
from app import ROOT,MODEL
from app.arena import identity,Arena,Box,TOWERS,IGNORE,W,H
from app.crops import crop
from app.fusion import combine
from tools.frames import paths,labels,iou
from tools.evaluate_field import totals
from tools.compare_modern import single

CACHE=ROOT/'.cache/fine/development.jsonl'
def record():
    arena=Arena(None)
    candidates=[arena.net,arena.second,arena.adapted]
    if not all(candidates):raise RuntimeError('Build all three field models before running this sweep.')
    with CACHE.open("w") as out:
        for i,src in enumerate(paths('dev')):
            img=cv2.imread(str(src.with_suffix('.jpg')))
            data=arena.net.prepare(img)
            groups=[[r for r in n.predict(data,.055) if r.label not in TOWERS|IGNORE and identity(r.label)] for n in candidates]
            nested=[]
            flat=list(chain(*groups))
            probs=arena.team(img,flat)
            extra=dict(zip([j for j,b in enumerate(flat) if b.score<.57],arena.body.classify([crop(img,b) for b in flat if b.score<.57])))
            j=0
            for g in groups:
                group=[]
                for b in g:
                    group.append((*astuple(b),float(probs[j]),*extra.get(j,(None,0.))))
                    j+=1
                nested.append(group)
            gt=[(*astuple(b),k) for b,k in labels(src)]
            out.write(json.dumps(dict(truth=gt,groups=nested))+'\n')
            if i%200==0:print('Prepared',i,flush=True)
def decode():
    result=[]
    for d in map(json.loads,CACHE.read_text().splitlines()):
        actual=[(Box(*r[:6]),r[6]) for r in d['truth']]
        sets=[[(Box(*r[:6]),*r[6:]) for r in part] for part in d['groups']]
        result.append((actual,sets))
    assert len(result)==len(list(paths('dev')))>0
    return result

def score(data,indices,threshold):
    count=np.zeros(4,dtype=np.int32)
    for truth,groups in data:
        selected=[groups[i] for i in indices]
        pred=list(single(selected[0]) if len(indices)==1 else combine(selected,threshold=threshold))
        count[0]+=len(truth)
        count[1]+=len(pred)
        taken=set()
        for b,p in pred:
            best,j=max(((iou(a,b),j) for j,(a,cat) in enumerate(truth) if a.label==b.label and j not in taken),default=(0.,-1))
            if best>=.5:
                taken.add(j);count[2]+=1
                count[3]+=int((p>.5)==truth[j][1])
    o=totals([*count,0])
    del o['team_accuracy'],o['team_given_box']
    return dict(models=indices,threshold=threshold,**o)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--refresh',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'reports/field-sweep.json')
    a=p.parse_args()
    if a.refresh or not CACHE.exists():record()
    rows=decode()
    all=[]
    for indices in ([0],[0,1],[0,2],[1,2],[0,1,2]):
        for threshold in ([.28] if len(indices)==1 else [.26,.30,.35,.40]):
            out=score(rows,indices,threshold)
            print(indices,threshold,out['precision'],out['recall'],out['f1'],out['side_f1'],flush=True)
            all.append(out)
    a.output.write_text(json.dumps(dict(frames=len(rows),detectors=['v8','v10','adapted 2400'],results=all),indent=2)+'\n')
if __name__=='__main__':main()
