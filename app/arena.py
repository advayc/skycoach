"""Map a detected arena, including partially obscured threats, to tactical coordinates.

Coordinates are in the bottom player's view. X grows from the left, Y from the
friendly back edge. The placement lattice is 18 by 32 with a centered river.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from collections import Counter
from functools import lru_cache
import math
import logging
import cv2
import numpy as np

from .catalog import CARDS
from . import MODEL, fusion, king
from .detector import Box, Detector, H, W, TOWERS, IGNORE
from .team import Team
from .vitals import Vitals
from .crops import Crops,classify_units
from .hud import layout
from .digits import glyphs

ALIAS={
    'archer':'archers','barbarian':'barbarians','bat':'bats','elite-barbarian':'elite-barbarians',
    'goblin':'goblins','goblin-brawler':'goblin-cage','guard':'guards','hog':'royal-hogs','minion':'minions',
    'royal-hog':'royal-hogs','royal-recruit':'royal-recruits','skeleton':'skeletons',
    'skeleton-dragon':'skeleton-dragons','spear-goblin':'spear-goblins','wall-breaker':'wall-breakers',
    'zappy':'zappies','phoenix-big':'phoenix','phoenix-small':'phoenix','phoenix-egg':'phoenix',
    'rascal-boy':'rascals','rascal-girl':'rascals','royal-guardian':'little-prince',
    'elixir-golem-big':'elixir-golem','elixir-golem-mid':'elixir-golem','elixir-golem-small':'elixir-golem',
    'golemite':'golem','lava-pup':'lava-hound','baby-goblin':'goblins',
}
# These bodies can come from other cards. Do not treat a spawned skeleton as a whole deck slot.
AMBIGUOUS={'skeleton','spear-goblin','minion','goblin','barbarian','bat','hog','archer','musketeer',
           'golemite','lava-pup','phoenix-egg','phoenix-small','royal-guardian','goblin-brawler',
           'elixir-golem-mid','elixir-golem-small','fire-spirit'}
UID={'fireball':182,'arrows':15,'rocket':411,'giant-snowball':452,'barbarian-barrel':43,'the-log':323,
     'goblin-barrel':219,'void':132,'golemite':269,'lava-pup':318,'rascal-boy':405,'rascal-girl':406,
     'phoenix-small':376,'phoenix-egg':374}
TOWER_XY=((9.,3.),(3.5,6.5),(14.5,6.5),(9.,29.),(3.5,25.5),(14.5,25.5))
TOWER_HP=(4824,3052,3052,4824,3052,3052)

def identity(label):
    base=label.removesuffix('-evolution').removesuffix('-hero')
    key=ALIAS.get(base,base)
    return key if key in CARDS else None

def label_form(label):
    return 'evo' if label.endswith('-evolution') else 'hero' if label.endswith('-hero') else 'normal'

def project(x,y):
    return (x*W/18,468.5-(y-16)*25.15)
def unproject(x,y):
    return float(np.clip(x*18/W,0.,17.99)),float(np.clip(16+(468.5-y)/25.15,0.,31.99))

@dataclass(slots=True)
class Unit:
    key:str|None
    enemy:bool
    x:float
    y:float
    score:float
    body:str=''
    form:str='normal'
    hp:float=1.
    vx:float=0.
    vy:float=0.
    age:float=0.
    uid:int=0
    bar_age:float=math.inf
    @property
    def air(self):
        return bool(self.key and CARDS[self.key]['air'] and self.body!='phoenix-egg')
    @property
    def kind(self):
        return CARDS[self.key]['kind'] if self.key else 'troop'
    @property
    def estimate(self):
        if self.body=='golemite':return 850
        if self.body=='lava-pup':return 220
        if self.body=='rascal-girl':return 260
        if self.kind=='spell':return 0
        return max(70,CARDS[self.key]['hp']) if self.key else 650
    def as_dict(self):
        return dict(key=self.key,body=self.body,form=self.form,x=round(self.x,2),y=round(self.y,2),
                    enemy=self.enemy,air=self.air,score=round(self.score,2),age=round(self.age,2),
                    bar=round(self.hp,2) if self.bar_age<=.45 else None)

@dataclass(slots=True)
class Tower:
    present:bool|None=None
    hp:int|None=None
    fraction:float|None=None

@dataclass(slots=True)
class Field:
    bounds:tuple[int,int,int,int]
    units:list[Unit]
    towers:list[Tower]
    anchor_count:int
    unknown:int
    detection_count:int

def tower_location(box):
    if box.label=='king-tower':
        if abs(box.x-284)>55 or min(abs(box.y-110),abs(box.y-777))>71:return None
        return 0 if box.y>420 else 3
    if min(abs(box.x-110),abs(box.x-458))>53 or min(abs(box.y-205),abs(box.y-686))>63:return None
    return int((1 if box.x<284 else 2)+(3 if box.y<420 else 0))

def min_loss(digits,g):
    n,l=digits.read(g)
    return n,l

def hp_text(img,digits,x,y,enemy):
    # Digits above a red tower bar are pale pink. Friendly digits are light
    # blue on the bar. Threshold the opposite channel to suppress the bar.
    tile=img[max(0,y-32):min(H,y+33),x-34:x+35]
    if not tile.size:return None
    b,g,r=cv2.split(tile)
    channel=cv2.min(b,g) if enemy else r
    if not enemy:channel=np.where((b>160)&(cv2.subtract(b,r)>8),channel,0).astype('uint8')
    white=cv2.merge([channel]*3)
    choices=[]
    for threshold in ((164,146,183) if enemy else (125,112,144)):
        chars=glyphs(white,(0,0,white.shape[1],white.shape[0]),10,18,threshold)
        for start in range(len(chars)):
            first=chars[start]
            if first.x<1 or first.x>35:continue
            seq=[first]
            for nxt in chars[start+1:]:
                if len(seq)>=4:break
                if abs(nxt.cy-first.cy)>2.4 or abs(nxt.h-first.h)>3:continue
                if 0<=nxt.x-(seq[-1].x+seq[-1].w)<=4:seq.append(nxt)
            end=seq[-1].x+seq[-1].w
            error=abs((first.x+end)*.5-34)
            if error>6 or (len(seq)<4 and error>3.2) or first.x<1 or end>68:continue
            labels=[min_loss(digits,g) for g in seq]
            if max(l for _,l in labels)>.165 or labels[0][0]==0:continue
            val=int(''.join(str(d) for d,l in labels))
            loss=sum(l for _,l in labels)/len(labels)+error*.007+(4-len(seq))*.013
            if loss<.147 and val<9000:choices.append((loss,val))
    if not choices:return None
    freq=Counter(n for _,n in choices)
    return min(choices,key=lambda v:v[0]-freq[v[1]]*.025)[1]

def bar_fraction(img,x,y,enemy):
    """Read the colored fill independent of the contour OCR. Abstain on busy patches."""
    cut=img[y-23:y+26,x-25:x+48].astype('int16')
    if cut.size==0:return None
    b,g,r=cut.transpose(2,0,1)
    on=((r-g>52)&(b-g>5)&(r>170)&(b<203)) if enemy else ((b>185)&(b-r>80)&(g>99)&(b-g<132))
    fill=on.sum(axis=1)
    rows=np.nonzero(fill>max(4,.77*fill.max()))[0]
    if not len(rows):return None
    row=rows[np.argmin(abs(rows-23))]
    band=on[max(0,row-2):row+3].sum(axis=0)
    pts=np.flatnonzero(band>=2)
    if len(pts)<4 or pts[0]>12:return None
    gaps=np.flatnonzero(np.diff(pts)>6)
    end=pts[gaps[0]] if len(gaps) else pts[-1]
    ratio=(end+1)/72.
    return 1. if ratio>=.961 else round(float(ratio),3)

def tower_readings(img,boxes,digits,scan):
    idxs={}
    for b in boxes:
        if b.label not in TOWERS or b.score<.33:continue
        i=tower_location(b)
        if i is not None and i not in idxs:idxs[i]=b
    towers=[]
    for i in range(6):
        seen=i in idxs
        anchor=idxs.get(i)
        if not scan or i in (0,3):
            towers.append(Tower(present=seen if len(idxs)>=3 else None))
            continue
        x=round(anchor.x) if anchor else (110 if i in (1,4) else 458)
        y=round(anchor.y) if anchor else (205 if i>=3 else 685)
        enemy=i>=3
        number=hp_text(img,digits,x,y+(-76 if enemy else 13),enemy)
        bar=bar_fraction(img,x,y+(-63 if enemy else 10),enemy)
        # A surviving tower's health bar can be legible when its body is obscured.
        if not seen and number is not None and number>=100 and bar is not None: seen=True
        towers.append(Tower(seen if len(idxs)>=3 else None,number,bar))
    return towers,len(idxs)

def enemy_badges(img):
    # Burgundy team plates contain near-white digits. Use these as *unnamed*
    # pressure observations only. Ignore HUDs and tower health marks.
    roi=img[136:800]
    b,g,r=cv2.split(roi)
    mask=(cv2.inRange(roi,(18,0,88),(201,111,255)) &
          (cv2.subtract(r,g)>48).astype('uint8') & (cv2.subtract(r,b)>9).astype('uint8') &
          (cv2.subtract(b,g)>5).astype('uint8'))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    _,_,s,_=cv2.connectedComponentsWithStats(mask)
    s=s[(s[:,3]>=13)&(s[:,3]<=23)&(s[:,2]>=11)&(s[:,2]<69)&(s[:,4]>=98)]
    result=[]
    for x,y,w,h,area in s:
        digits=roi[y+1:y+h-2,x+1:x+min(18,w)]
        white=cv2.inRange(digits,(158,156,201),(255,255,255))
        if not 24<=cv2.countNonZero(white)<=148:continue
        if not 14<=w<=22 and not 32<=w<=67:continue
        if cv2.countNonZero(white[:,:4])<2 and cv2.countNonZero(white[:,4:10])<20:continue
        mid=x+min(w,55)*.5
        result.append((float(mid),float(y+136+h/2)))
    return result

def read_body(box,enemy,prob):
    key=identity(box.label)
    if not key:return None
    stats=CARDS[key]
    projected_y=box.y + box.h*(.34 if stats['kind']!='spell' else 0) + (27 if stats['air'] else 0)
    x,y=unproject(box.x,projected_y)
    return Unit(key,bool(enemy),x,y,float(min(box.score,prob)),box.label,label_form(box.label))

class Arena:
    def __init__(self,digits,secondary=True):
        self.net=Detector()
        self.second=None
        self.adapted=None
        if secondary and self.net.native and (MODEL/'modern.mlpackage').exists():
            try:
                self.second=Detector(MODEL/'modern.onnx')
            except (OSError,RuntimeError) as error:
                logging.warning('Supplementary detector unavailable: %s',error)
        if self.second and (MODEL/'adapted.mlpackage').is_dir():
            try:
                self.adapted=Detector(MODEL/'adapted.onnx')
            except (OSError,RuntimeError,ValueError) as error:
                logging.warning('Fine-tuned detector unavailable: %s',error)
        self.team=Team()
        self.body=Crops()
        self.vitals=Vitals()
        self.digits=digits

    @property
    def labels(self):
        return [name for net in self.detectors for name in net.names]

    @property
    def detectors(self):
        if not self.second:return [self.net]
        return [self.net,self.second]+([self.adapted] if self.adapted else [])

    @property
    def threshold(self):
        return .35 if self.second and self.adapted else (.30 if self.second else .28)

    def detect(self,arena,img,known=((),())):
        pixels=self.net.prepare(arena)
        boxes=self.net.predict(pixels,.055 if self.second else .08)
        def bodies(rows):
            return [b for b in rows if b.label not in TOWERS|IGNORE and identity(b.label)]
        if self.second:
            extra=[net.predict(pixels,.055) for net in self.detectors[1:]]
            raw=[bodies(group) for group in (boxes,*extra)]
            out=fusion.classify(arena,img,raw,self.team,self.body,known,self.threshold)
            # When a unit blocks a tower, accept the other detector's anchor.
            # tower_readings keeps one anchor per location, highest score first.
            boxes=sorted([*boxes,*(b for g in extra for b in g if b.label in TOWERS)],key=lambda b:-b.score)
        else:
            primary=[b for b in boxes if b.label not in TOWERS|IGNORE]
            out=classify_units(img,primary,self.team(arena,primary),self.body)
        return boxes,list(out)

    def read(self,view,hud,scan=True,known=((),())):
        bounds=layout(len(view),hud.tv,hud.clock_y)
        x,y,r,b=bounds
        arena=view[y:b,x:r]
        img=cv2.resize(arena,(W,H),interpolation=cv2.INTER_LINEAR)
        boxes,detections=self.detect(arena,img,known)
        towers,n=tower_readings(img,boxes,self.digits,scan)
        if scan:
            foe,own=king.readings(img,self.digits,view,bounds)
            for i,k in ((0,own),(3,foe)):
                if k:towers[i]=Tower(True,k.hp,k.fraction)
        bodies=[b for b,_ in detections]
        units=[]
        for (box,score),(visible,fill) in zip(detections,self.vitals(img,bodies)):
            prob=max(score,1-score)
            u=read_body(box,score>.5,prob)
            if u and visible>.80 and u.kind!='spell':
                u.bar_age=0.
                u.hp=min(1.,max(.03,fill))
            if u:units.append(u)
        badges=enemy_badges(img)
        unknown=0
        # Match each detected body to at most one plate. A second overlapping
        # plate still indicates a possible threat, even in a dense fight.
        matched=set()
        for x,y in badges:
            # One health plate per body. Count a cluster conservatively.
            candidate=min(((abs(x-b.x)+abs(y-b.y+b.h*.55),j) for j,b in enumerate(bodies)
                     if j not in matched and abs(x-b.x)<max(24,b.w*.60) and b.y-b.h*.98-19<=y<=b.y+b.h*.18),
                     default=None)
            if candidate:
                matched.add(candidate[1]);continue
            if any(abs(x-b.x)<43 and abs(y-b.y)<40 for b in boxes if b.label in TOWERS):continue
            tx,ty=unproject(x,y+50)
            if any(u.enemy and math.hypot(u.x-tx,u.y-ty)<.85 for u in units):continue
            units.append(Unit(None,True,tx,ty,.5,'badge'))
            unknown+=1
        return Field(bounds,units,towers,n,unknown,len(bodies))
