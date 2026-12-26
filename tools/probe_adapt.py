"""Evaluate the optional trained proposal head on development matches only."""
import argparse,json
from pathlib import Path

import cv2
from app import ROOT
from app.arena import identity
from app.detector import Detector,H,W,TOWERS,IGNORE
from app.team import Team
from app.hud import Hud,layout,portrait
from app.crops import Crops,crop
from tools.compare_modern import truth,observations,bench
from tools.coverage import POOL

def probe(file,full=False):
    cv2.setNumThreads(1)
    refs=truth()
    net=Detector(file)
    side=Team()
    body=Crops()
    obs=[]
    hud=Hud()
    for frame,groups,known,decks in observations():
        if frame not in refs and not full:continue
        i,j=frame
        view=portrait(cv2.imread(str(POOL/i/f'{j:03}.jpg')))[0]
        read=hud.read(view)
        x,y,a,b=layout(len(view),read.tv,read.clock_y)
        arena=view[y:b,x:a]
        img=cv2.resize(arena,(W,H))
        boxes=[b for b in net(arena,.055) if b.label not in TOWERS|IGNORE and identity(b.label)]
        inds=[n for n,b in enumerate(boxes) if b.score<.57]
        crops=dict(zip(inds,body.classify([crop(img,boxes[n]) for n in inds])))
        group=[(b,float(p),*crops.get(n,(None,0.))) for n,(b,p) in enumerate(zip(boxes,side(arena,boxes)))]
        obs.append((frame,[*groups,group],known,decks))
    rows=[]
    for choice in [[0],[2],[3],[0,2],[0,3],[2,3],[0,2,3]]:
        for t in ([.30] if len(choice)==1 else [.26,.30,.35,.40]):
            r=bench(obs,refs,choice,t)
            rows.append(r)
            print(choice,t,r['hits'],r['clear'],r['either'],r['compatible'],r['percent'],flush=True)
    name=file.name.split('.')[0]
    (ROOT/'reports'/f'{name}{"-full" if full else ""}.json').write_text(json.dumps(rows,indent=1)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    parser.add_argument('--full',action='store_true')
    probe(**vars(parser.parse_args()))
