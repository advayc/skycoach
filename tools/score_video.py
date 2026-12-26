"""Check labels for a replay sequence and a separate 54-frame player-view set."""
from pathlib import Path
import cv2,json,collections
import numpy as np
from app import ROOT
from app.hud import Hud,portrait
from app.catalog import PLACEMENTS
from tools.review import frames

ABBR={'g':'goblins','G':'giant','s':'spear-goblins','m':'minions','k':'knight','M':'musketeer','p':'mini-pekka','a':'archers','-':None}
def lines(name):
    for l in (ROOT/'tests'/name).read_text().splitlines():
        if l and l[0]!='#':yield l.split()
def score_tv(path=ROOT/'.cache/media/practice.jsonl'):
    truth=[(int(i),key) for i,key in lines('events87.txt')]
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    observed=[(i,r['last_play']) for i,r in enumerate(rows) if r.get('last_play')]
    remaining=observed.copy();hits=[]
    for i,k in truth:
        delta,j=min(((abs(i-f),j) for j,(f,key) in enumerate(remaining) if k==key),default=(1000,-1))
        if delta<=2:
            frame,_=remaining.pop(j)
            hits.append(dict(key=k,label=i,observed=frame,delta=frame-i))
    invalid=[]
    active=sum(r['active'] for r in rows)
    advice=0
    for i,r in enumerate(rows):
        a=r.get('advice',{})
        if a.get('action')!='play':continue
        advice+=1
        if not (1<=a['slot']<=4 and r['hand'][a['slot']-1]['key']==a['key'] and a['cost']<=r['elixir'] and
                PLACEMENTS[a['key']][int(a['y']),int(a['x'])]):
            invalid.append(i)
    summary=dict(frames=len(rows),active=active,calls=advice,invalid=len(invalid),truth=len(truth),hits=len(hits),predictions=len(observed),
                 tolerance_frames=2,training_clip=True,description='Public TV Royale arena 31, replay 87. Manually reviewed changes in the bottom hand. A development clip.')
    (ROOT/'reports/video.json').write_text(json.dumps(dict(summary=summary,matched=hits,unmatched=remaining,failures=invalid),indent=1)+'\n')
    print('TV replay',summary,flush=True)
    return summary

def score_player():
    hud=Hud()
    cap=cv2.VideoCapture(str(ROOT/'.cache/demo.mp4'))
    assert cap.isOpened()
    fps=cap.get(cv2.CAP_PROP_FPS)
    targets={round(float(t)*fps):(int(t),c,el,hand) for t,c,el,hand in lines('player-labels.txt')}
    hist=[];idx=0
    while cap.grab():
        if idx in targets:
            t,clock,el,hand=targets[idx]
            ok,img=cap.retrieve();assert ok
            img,bounds=portrait(img)
            img=cv2.imdecode(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,92])[1],1)
            res=hud.read(img)
            time=int(clock.split(':')[0])*60+int(clock[-2:])
            pred=[a.key for a in res.hand[:4]]
            truth=[ABBR[k] for k in hand]
            correct=sum(a==b for a,b in zip(pred,truth))
            hist.append(dict(t=t,label=truth,predicted=pred,seconds=time,read_seconds=res.seconds,
                         elixir=int(el) if el!='?' else None,read_elixir=res.elixir,correct=correct))
        idx+=1
    cap.release()
    assert len(hist)==len(targets)
    elixir=[r for r in hist if r['elixir'] is not None]
    summary=dict(frames=len(hist),slots=len(hist)*4,correct=sum(r['correct'] for r in hist),hands=sum(r['correct']==4 for r in hist),
             clocks=sum(r['read_seconds']==r['seconds'] for r in hist),mana_known=len(elixir),
             mana=sum(r['read_elixir']==r['elixir'] for r in elixir),source='cViper971 public demo, 79 to 238 seconds. Whole video seen during development.')
    print('Player',summary)
    for r in hist:
        if r['correct']<4 or r['seconds']!=r['read_seconds'] or r['elixir']!=r['read_elixir']:print(r)
    (ROOT/'reports/player.json').write_text(json.dumps(dict(summary=summary,frames=hist),indent=1)+'\n')
    return summary

if __name__=='__main__':
    score_tv()
    score_player()
