"""Development check for additional scales. These transformations are analysis only."""
from dataclasses import replace,astuple
import json,cv2
import numpy as np
from app import ROOT
from app.detector import Detector,W,H,TOWERS,IGNORE
from app.arena import identity
from app.hud import Hud,portrait,layout
from app.team import Team
from app.crops import Crops,crop
from tools.candidate_field import LOCATION
from tools.compare_modern import truth
from app.fusion import overlap

def alternate(net,frame,scale,flip=False):
    rows=[]
    x,y=frame.shape[1]*.5,frame.shape[0]*.5
    def zoom(center):
        mx,my=center
        f=1./scale
        A=np.array([[scale,0,x-mx*scale],[0,scale,y-my*scale]],np.float32)
        img=cv2.warpAffine(frame,A,(int(2*x),int(2*y)),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if scale!=1 else frame
        if flip: img=cv2.flip(img,1)
        for b in net(img,.055):
            if b.label in TOWERS|IGNORE or not identity(b.label):continue
            tx=(W-b.x if flip else b.x)-W/2
            ty=b.y-H/2
            if not (10<b.x<W-10 and 6<b.y<H-6):continue
            r=replace(b,x=tx*f+mx*W/(2*x),y=ty*f+my*H/(2*y),w=b.w*f,h=b.h*f)
            if 6<r.x<W-6 and 6<r.y<H-6:yield r
    if scale>1:
        dirs=[(x/scale,y),(2*x-x/scale,y)]
    else:dirs=[(x,y)]
    for center in dirs:
        for b in zoom(center):
            if not any(overlap(b,p)>.45 for p in rows):rows.append(b)
    return rows

def compute():
    net=Detector()
    large=Detector(ROOT/'.cache/research/y10.800.onnx')
    hud=Hud();body=Crops();flags=Team()
    refs=truth()
    rows=[json.loads(s) for s in LOCATION.read_text().splitlines()]
    with (ROOT/'.cache/zoom.jsonl').open('w') as file:
        for row in rows:
            parts=row['file'].split('/')
            if parts[0]=='coverage' and (parts[1],int(parts[2][:3])) not in refs:continue
            img=portrait(cv2.imread(str(ROOT/'.cache'/row['file'])))[0]
            read=hud.read(img)
            x,y,r,b=layout(len(img),read.tv,read.clock_y)
            a=img[y:b,x:r]; full=cv2.resize(a,(W,H))
            for d,z,f in [(net,1,True),(net,.84,False),(net,1.48,False),(large,1.48,False),(large,1.,True)]:
                boxes=alternate(d,a,z,f)
                side=flags(a,boxes)
                c=body.classify([crop(full,v) for v in boxes])
                row['boxes'].append([[v.label,*[round(k,3) for k in (v.score,v.x,v.y,v.w,v.h,float(p))],n,round(q,3)] for v,p,(n,q) in zip(boxes,side,c)])
            file.write(json.dumps(row)+'\n')
            file.flush()
if __name__=='__main__':compute()
