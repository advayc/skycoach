"""Score public HUD labels. Keep development diagnostics out of headline metrics."""
from pathlib import Path
import json,time
import numpy as np
import cv2
from app import ROOT
from app.catalog import CARDS,DEFAULT,split_variant
from app.hud import Hud,Card,read_crop,portrait

def evaluate_tv(reader):
    frames=[]
    for raw in (ROOT/'tests/tv-labels.txt').read_text().splitlines():
        if not raw or raw.startswith('#'):continue
        idx,clock,elixir,*hand=raw.split()
        assert len(hand)==4 and all(k in CARDS or k in ('-','?') for k in hand)
        img=cv2.imread(str(ROOT/'.cache/inputs/tv'/f'{idx}.jpg'))
        t=time.perf_counter()
        o=reader.read(img)
        elapsed=(time.perf_counter()-t)*1000
        predicted=[c.key or '-' for c in o.hand[:4]]
        right=[a==b for a,b in zip(hand,predicted) if a!='?']
        gt_time=60*int(clock.split(':')[0])+int(clock[-2:])
        frames.append(dict(idx=idx,ms=round(elapsed,2),detected=o.valid and o.tv,hand=hand,predicted=predicted,
           correct=sum(right),eligible=len(right),hand_match=all(right),time=gt_time,read_time=o.seconds,
           elixir=int(elixir),read_elixir=o.elixir))
    return frames

def evaluate_crops(reader):
    frames=[]
    for f in sorted((ROOT/'.cache/handtests').rglob('*.jpg')):
        gt=f.parent.name.replace('-evolution','-evo')
        img=cv2.imread(str(f))
        h,w=img.shape[:2]
        x=w/2;y=h*.47
        crop=read_crop(img,x,y,int(w*.78),int(h*.71))
        b=reader.hand.predict([crop])[0]
        pred=reader.hand.names[int(b.argmax())] if b.max()>.36 else 'unknown'
        if pred=='unknown':pred='empty'
        frames.append(dict(file=str(f.relative_to(ROOT/'.cache/handtests')),label=gt,prediction=pred,score=round(float(b.max()),3),
                exact=pred==gt,base=split_variant(gt)[0]==split_variant(pred)[0]))
    return frames

def evaluate_player(reader):
    folder=ROOT/'.cache/hud'
    lookup={c['name'].lower():k for k,c in CARDS.items()}
    frames=[]
    for f in sorted((folder/'labels').glob('*.json'),key=lambda f:int(f.stem)):
        d=json.loads(f.read_text())
        gt=d.get('perception') or {}
        img=cv2.imread(str(folder/'screenshots'/(f.stem+'.png')))
        view,_=portrait(img)
        obs=reader.read(view)
        hand=[lookup.get((k or '').lower()) for k in gt.get('hand',[]) or []]
        predicted=[c.key for c in obs.hand[:4]]
        matches=[x==y for x,y in zip(hand,predicted) if x is not None]
        frames.append(dict(file=f.stem,active=bool(hand),predicted_active=obs.valid,read_hand=predicted,
            label=hand,correct=sum(matches),eligible=len(matches),elixir=gt.get('elixir'),read_elixir=obs.elixir,
            read_clock=obs.seconds))
    return frames

def measure():
    o=Hud()
    tv=evaluate_tv(o)
    crops=evaluate_crops(o)
    before=evaluate_player(o)
    valid=[r for r in before if r['active']]
    report=dict(
        tv=dict(n=len(tv),correct=sum(f['correct'] for f in tv),total=sum(f['eligible'] for f in tv),
            hand_match=sum(f['hand_match'] for f in tv),elixir=sum(f['elixir']==f['read_elixir'] for f in tv),
            clock=sum(f['time']==f['read_time'] for f in tv),detected=sum(f['detected'] for f in tv)),
        hand_crops=dict(n=len(crops),exact=sum(f['exact'] for f in crops),base=sum(f['base'] for f in crops),
            nonempty=sum(f['label']!='empty' for f in crops),
            base_nonempty=sum(f['base'] and f['label']!='empty' for f in crops),
            false_positives=sum(f['label']=='empty' and not f['exact'] for f in crops)),
        player_dev=dict(n=len(valid),detected=sum(f['predicted_active'] for f in valid),
             correct=sum(f['correct'] for f in valid),total=sum(f['eligible'] for f in valid),
             elixir=sum(f['elixir']==f['read_elixir'] for f in valid),negative=len(before)-len(valid),
             false_positives=sum(f['predicted_active'] and not f['active'] for f in before)))
    print(report)
    for r in tv:
        if r['correct']!=r['eligible'] or r['time']!=r['read_time'] or r['elixir']!=r['read_elixir']:print(r)
    (ROOT/'reports/hud.json').write_text(json.dumps({**report,'tv_frames':tv,'crops':crops,'player_dev_frames':before},indent=1)+'\n')
if __name__=='__main__':measure()
