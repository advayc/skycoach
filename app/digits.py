"""Segment the small, high-contrast numerals shown in the game HUD."""
from dataclasses import dataclass
import cv2
import numpy as np
from . import MODEL

@dataclass(frozen=True)
class Glyph:
    x:int
    y:int
    w:int
    h:int
    bits:np.ndarray
    @property
    def cx(self):return self.x+self.w/2
    @property
    def cy(self):return self.y+self.h/2

def glyphs(img,rect,min_height=15,max_height=26,threshold=184):
    x0,y0,x1,y1=rect
    cut=img[y0:y1,x0:x1]
    if not cut.size:return []
    mask=cv2.inRange(cut,(threshold,)*3,(255,)*3)
    count,lbl,stats,_=cv2.connectedComponentsWithStats(mask)
    out=[]
    for i in range(1,count):
        x,y,w,h,area=map(int,stats[i])
        if min_height<=h<=max_height and .21*h<=w<1.12*h and area>.25*w*h:
            a=(lbl[y:y+h,x:x+w]==i).astype('uint8')*255
            norm=cv2.resize(a,(16,20),interpolation=cv2.INTER_AREA)
            out.append(Glyph(x0+x,y0+y,w,h,norm))
    return sorted(out,key=lambda v:v.x)

class Digits:
    def __init__(self):
        with np.load(MODEL/'numbers.npz') as z:
            self.embeddings=z['images'].astype('float32').reshape(-1,320)/255.
            self.targets=z['targets']
            self.ratios=z['ratios']
    def read(self,g):
        diffs=self.embeddings-g.bits.ravel().astype('float32')/255.
        losses=np.mean(diffs**2,axis=1)+.65*(self.ratios-g.w/g.h)**2
        i=int(np.argmin(losses))
        return int(self.targets[i]),float(losses[i])

    def clock(self,img):
        area=(439,8,540,min(313,max(200,len(img)-860)))
        ordinary=self._clock_group(img,glyphs(img,area))
        if ordinary[0] is not None:return ordinary
        # The clock pulses red in the final 30 seconds. Segment the digits
        # separately from the red overtime plate behind white numbers.
        roi=img[area[1]:area[3],area[0]:area[2]]
        if not roi.size:return ordinary
        red=cv2.inRange(roi,(0,0,170),(122,123,255))
        if cv2.countNonZero(red)<185:return ordinary
        rgb=cv2.cvtColor(red,cv2.COLOR_GRAY2BGR)
        chars=[Glyph(g.x+area[0],g.y+area[1],g.w,g.h,g.bits)
               for g in glyphs(rgb,(0,0,red.shape[1],red.shape[0]))]
        v=self._clock_group(img,chars)
        return v if v[0] is not None and v[0]<=30 else ordinary

    def _clock_group(self, img, chars):
        # Minute, colon, two seconds. Grouping and a limited vertical search keep
        # player names, emotes and the double-elixir badge out of the clock.
        best=None
        for a in chars:
            if a.x>481:continue
            tail=[g for g in chars if g.cx>a.cx+13 and abs(g.cy-a.cy)<4 and abs(g.h-a.h)<5]
            for b,d in zip(tail,tail[1:]):
                if not (14<b.cx-a.cx<34 and 8<=d.cx-b.cx<23 and d.x+d.w>=503):continue
                (i,u),(j,v),(k,w)=map(self.read,[a,b,d])
                if i>3 or j>5 or (i==3 and (j or k)):continue
                if max(u,v,w)>.159 or u+v+w>.289:continue
                loss=u+v+w
                if best is None or loss<best[0]:
                    seconds=i*60+j*10+k
                    y=round(b.cy)
                    bg=img[y-11:y+12,443:539].astype('int16')
                    border=bg[:,:17]
                    overtime=((border[:,:,2]>135)&(border[:,:,2]-border[:,:,1]>45)&(border[:,:,2]-border[:,:,0]>30)).mean()>.16
                    best=loss,seconds,y,bool(overtime and seconds<=120)
        return best[1:] if best else (None,None,False)

    def elixir(self,img,tv,top=False):
        h=img.shape[0]
        # Tall-phone mirrored HUDs put the elixir digit farther right.
        centers=(35,48) if tv else (161,)
        y0,y1=(3,min(h-1,143)) if top else (h-90,h-6)
        candidates=glyphs(img,(centers[0]-22,y0,centers[-1]+23,y1),14,25,185)
        found=[]
        for x in centers:
            for g in candidates:
                if abs(g.cx-x)>3.9:continue
                digit,loss=self.read(g)
                if loss<.141:found.append((loss,digit,round(g.cy)))
            for a in candidates:
                if a.cx>=x-6 or a.w>10:continue
                for b in candidates:
                    if not (x+1<b.cx<x+10 and abs(a.cy-b.cy)<3.5 and b.w>12):continue
                    i,u=self.read(a);j,v=self.read(b)
                    if i==1 and j==0 and max(u,v)<.16:
                        found.append(((u+v)*.45,10,round(b.cy)))
        if not found:return None,None,1.
        loss,value,y=min(found)
        # Numerical glyph is offset from the center of the bar on player screens.
        return value, y+(3 if tv else 10),loss
