"""Read an uncropped phone image or the central portrait region of a recording."""
from __future__ import annotations
from dataclasses import dataclass,field
import math
import cv2
import numpy as np
from . import MODEL
from .catalog import read, split_variant
from .digits import Digits
from .runtime import session, softmax

def portrait(frame):
    h,w=frame.shape[:2]
    if h<200 or w<140:raise ValueError('Choose a larger source window.')
    left=top=0
    if w>h*.65:
        # Prefer the actual edges of a centered phone when sidebars are black.
        stripe=frame[h//5:4*h//5:5]
        active=np.flatnonzero((stripe.max(axis=2)>30).mean(axis=0)>.3)
        if len(active) and .411< (active[-1]-active[0]+1)/h <.63:
            left=int(active[0]);w=int(active[-1]-active[0]+1)
        else:
            width=round(h*9/16)
            left=(w-width)//2;w=width
    if h/w>2.34:
        height=round(w*2.17)
        top=(h-height)//2;h=height
    img=frame[top:top+h,left:left+w]
    hh=round(540*h/w)
    if w!=540:img=cv2.resize(img,(540,hh),interpolation=cv2.INTER_AREA if w>810 else cv2.INTER_LINEAR)
    return img,(left,top,w,h)

@dataclass(slots=True)
class Card:
    key:str|None=None
    form:str='normal'
    score:float=0.
    def as_dict(self):
        return dict(key=self.key,form=self.form,score=round(self.score,3))

@dataclass(slots=True)
class Readout:
    tv:bool
    seconds:int|None
    overtime:bool
    elixir:int|None
    bar:int
    clock_y:int|None
    hand:list[Card]
    enemy_elixir:int|None=None
    enemy_hand:list[Card]=field(default_factory=list)
    fraction:float=0.
    @property
    def card_count(self):return sum(c.key is not None for c in self.hand[:4])
    @property
    def valid(self):
        return self.card_count>=2 and (self.seconds is not None or self.elixir is not None)

def layout(h,tv,clock_y=None):
    """Estimate arena bounds in 540-wide screen space. Refined against visible towers later."""
    extra=max(-38,min(235,h-960))
    if tv:
        width=428+.33*extra
        river=508+.65*extra
        typical_y=159+.39*extra
    else:
        width=455+.30*extra
        river=409+.54*extra
        typical_y=36+.30*extra
    if clock_y is not None and abs(clock_y-typical_y)<48:
        river+=(clock_y-typical_y)*.48
    height=round(width*896/568)
    left=round((540-width)/2)
    y=round(river-.523*height)
    return (left,max(0,y),540-left,min(h,y+height))

def centers(tv,bar,top=False):
    if tv:
        sign=1 if top else -1
        return [(105.5+71.3*i,bar+sign*60,55,69) for i in range(4)]+[(34,bar+sign*69,29,35)]
    return [(168+102*i,bar-82,77,94) for i in range(4)]+[(50,bar-15,36,44)]

def read_crop(img,x,y,w,h):
    x=round(x-w/2);y=round(y-h/2);w=round(w);h=round(h)
    roi=img[max(0,y):y+h,max(0,x):x+w]
    if not roi.size:return np.zeros((48,40,3),np.uint8)
    return cv2.resize(roi,(40,48),interpolation=cv2.INTER_LINEAR)

class HandReader:
    def __init__(self):
        self.names=read(MODEL/'hand.json')
        self.net=session(MODEL/'hand.onnx',1)
    def predict(self,crops):
        x=np.stack(crops).transpose(0,3,1,2).astype('float32')
        return softmax(self.net.run(None,{'bgr':(x-127.5)/127.5})[0])
    def cards(self,img,tv,bar,top=False):
        coords=centers(tv,bar,top)
        crops=[read_crop(img,*xy) for xy in coords]
        # A selected card lifts by about a sixth of its artwork height.
        for x,y,w,h in coords[:4]:
            crops.append(read_crop(img,x,y+(.19 if top else -.19)*h,w*.92,h*.92))
        prob=self.predict(crops)
        result=[]
        for i,a in enumerate(prob[:5]):
            if i<4:
                b=prob[i+5]
                if b.max()>a.max() or (b.argmax()==a.argmax()):a=b*.74+a*.26
                else:a=a*.74+b*.26
            idx=int(a.argmax())
            s=float(a[idx])
            name,form=split_variant(self.names[idx])
            result.append(Card(name if idx and s>.36 else None,form,s if idx else 0.))
        # If two slots identify as the same card, keep only the stronger observation.
        for i,a in enumerate(result):
            if a.key and any(j!=i and b.key==a.key and (b.score,-j)>(a.score,-i) for j,b in enumerate(result)):
                result[i]=Card()
        return result

def fill_value(img,bar,tv):
    """A secondary endpoint reading. Never use a fractional estimate to unlock a card."""
    left,right=(50,521) if tv else (141,520)
    roi=img[bar-4:bar+6,left:right]
    if not roi.size:return None
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    mag=(hsv[:,:,0]>131)&(hsv[:,:,0]<170)&(hsv[:,:,1]>50)&(hsv[:,:,2]>134)
    pts=np.flatnonzero(mag.mean(0)>.41)
    if len(pts)<6:return 0.
    return min(10.,(pts[-1]+1)*10./(right-left))

class Hud:
    def __init__(self):
        self.hand=HandReader()
        self.digits=Digits()
    def read(self,img,hint=None):
        h=img.shape[0]
        seconds,clock_y,ot=self.digits.clock(img)
        tv=(clock_y>126+.16*max(0,h-960)) if clock_y else bool(hint)
        def attempt(tv):
            elix,bar,loss=self.digits.elixir(img,tv)
            if bar is None:
                bar=h-24-round(max(0,h-960)*(.14 if tv else .095))
            cards=self.hand.cards(img,tv,bar)
            # The post-spend flash can cover the elixir numeral. Tall phones
            # without a home-indicator inset keep the tray near the very edge.
            # Recover hand history only. A missing numeral still blocks advice.
            if elix is None and not tv and h>1070:
                edge=h-22
                other=self.hand.cards(img,False,edge)
                def strength(slots):return sum(c.score for c in slots[:4] if c.key)
                if strength(other)>strength(cards)+.2:
                    cards,bar=other,edge
            fill=fill_value(img,bar,tv)
            fraction=0.
            if elix is not None and fill is not None and elix<=fill<elix+1:
                fraction=float(fill-elix)
            return Readout(tv,seconds,ot,elix,bar,clock_y,cards,fraction=fraction)
        choice=attempt(tv)
        if choice.card_count<2 and (clock_y is None or hint is None):
            alt=attempt(not tv)
            if alt.card_count>choice.card_count:choice=alt
        if choice.tv and choice.valid:
            v,b,_=self.digits.elixir(img,True,True)
            if b is not None:
                choice.enemy_elixir=v
                choice.enemy_hand=self.hand.cards(img,True,b,True)
        return choice
