"""Evaluate candidate detectors and fusions on development frames.

Cache proposals to avoid rerunning a model when changing thresholds. The sidecars
are used only to check attribution. Never pass them to an inference function.
"""
import json
from pathlib import Path
import cv2,numpy as np
from app import ROOT
from app.hud import Hud,portrait,layout
from app.arena import identity
from app.detector import Detector,TOWERS,IGNORE,W,H
from app.crops import Crops,crop
from app.team import Team
from tools.coverage import POOL, select, decks

LOCATION=ROOT/'.cache/field-candidates.jsonl'

def compute():
    nets=[Detector()]+[Detector(ROOT/f'.cache/research/y{v}.800.onnx') for v in [9,10]]
    hud=Hud()
    side=Team();body=Crops()
    known,sets=select()
    print('Backends',[n.backend for n in nets],flush=True)
    def examples():
        for name in ['.cache/phone/1.jpg','.cache/hud/screenshots/1.png','.cache/hud/screenshots/8.png',
                     '.cache/phone-tv/790-22.jpg','.cache/frames87/0498.jpg']:
            yield ROOT/name
        for idx in sets['development']:
            paths=sorted((POOL/str(idx)).glob('*.jpg'))
            print(idx,len(paths),flush=True)
            yield from paths
    with LOCATION.open('w') as dest:
        for path in examples():
            img=portrait(cv2.imread(str(path)))[0]
            r=hud.read(img)
            if not r.valid: continue
            x,y,a,b=layout(len(img),r.tv,r.clock_y)
            arena=img[y:b,x:a]
            frame=cv2.resize(arena,(W,H))
            boxes=[]
            for net in nets:
                boxes.append([b for b in net(arena,.055) if b.label not in TOWERS|IGNORE and identity(b.label)])
            all_boxes=sum(boxes,[])
            team=side(arena,all_boxes)
            classes=body.classify([crop(frame,b) for b in all_boxes])
            start=0
            output=[]
            for group in boxes:
                out=[]
                for b in group:
                    other,conf=classes[start]
                    out.append([b.label,*[round(x,3) for x in (b.score,b.x,b.y,b.w,b.h,float(team[start]))],other,round(conf,3)])
                    start+=1
                output.append(out)
            row=dict(file=str(path.relative_to(ROOT/'.cache')),boxes=output,shown=[[c.key for c in hand] for hand in (r.hand,r.enemy_hand)])
            dest.write(json.dumps(row)+'\n')
            dest.flush()

if __name__=='__main__':compute()
