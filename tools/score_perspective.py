"""Independently score publicly recorded player views, including cropped desktop input.

No recording, deck, card labels or future frames are supplied to the reader.
Long gaps are processed as seeks, as they would be in an imported file.
"""
from collections import Counter
from pathlib import Path
import argparse,json
import cv2
from app import ROOT
from app.catalog import CARDS,PLACEMENTS
from app.engine import Session,Models
from app.hud import portrait
from tools.player_samples import TIMES,frame

def labels():
    refs={k:{} for k in TIMES}
    for line in (ROOT/'tests/perspective.txt').read_text().splitlines():
        if not line or line.startswith('#'):continue
        key,sec,time,mana,*cards=line.split()
        assert len(cards)==4 and all(c in CARDS or c in ('-','?') for c in cards)
        assert int(sec) not in refs[key]
        refs[key][int(sec)]=(time,mana,cards)
    for k,vals in refs.items():assert list(vals)==list(TIMES[k])
    return refs

def score(models,source,refs):
    reader=Session(models,None)
    data=[]
    for ix,(time,mana,cards) in refs.items():
        path=frame(source,ix)
        f=cv2.imread(str(path))
        if f is None:raise ValueError(str(path))
        img,_=portrait(f)
        r=models.hud.read(img)
        row=reader.process(f,float(ix))
        active=time!='end'
        label=None if not active else int(time.split(':')[0])*60+int(time[-2:])
        good_time=bool(r.seconds==label and (r.overtime==time.startswith('+')))
        correct_mana=(int(mana)==r.elixir if mana!='?' else None)
        got=[c.key or '-' for c in r.hand[:4]]
        visible=[i for i in range(4) if cards[i] not in ('?','-')]
        scored=[i for i in range(4) if cards[i]!='?']
        match=[i for i in scored if cards[i]==got[i]]
        call=row.get('advice',{})
        offered=call.get('action')=='play'
        checked=offered and mana!='?' and cards[call['slot']-1]!='?'
        accurate=None
        if checked:
            key=call['key']
            exact=cards[call['slot']-1]==key
            enough=int(mana)>=call['cost']
            cell=int(call['y'])*18+int(call['x'])
            accurate=bool(exact and enough and (key=='mirror' or PLACEMENTS[key].flat[cell]))
        data.append(dict(t=ix,truth_time=time,read_seconds=r.seconds,overtime=r.overtime,clock=good_time,
             mana=None if mana=='?' else int(mana),read_elixir=r.elixir,elixir=correct_mana,hand=cards,got=got,
             matches=len(match),slots=len(scored),visible=len(visible),identified=sum(i in match for i in visible),
             eligible=active,active=row['active'],advice=call.get('action'),key=call.get('key'),offered=offered,
             checked=checked,consistent=accurate,reason=row.get('reason')))
    return data

def summary(rows):
    true=[r for r in rows if r['eligible']]
    count=lambda name:sum(r[name] or 0 for r in true)
    complete=[r for r in true if r['slots']==4]
    return dict(frames=len(true),accepted=count('active'),end_frames=len(rows)-len(true),
        end_suppressed=sum(not r['eligible'] and not r['active'] for r in rows),
        clock=count('clock'),mana=count('elixir'),mana_known=sum(r['mana'] is not None for r in true),
        slots=count('slots'),correct=count('matches'),visible=count('visible'),identified=count('identified'),
        complete=len(complete),exact=sum(r['matches']==4 for r in complete),play_frames=count('offered'),
        checked=count('checked'),consistent=count('consistent'))

def main():
    refs=labels()
    m=Models()
    m.warmup()
    rows={}
    results={}
    for name,truth in refs.items():
        rows[name]=score(m,name,truth)
        results[name]=summary(rows[name])
        print(name,results[name],flush=True)
    fresh=[r for k in ('capture','test','desktop') for r in rows[k]]
    report=dict(summary=summary(fresh),parts=results,details=rows,
        protocol='Two public 1080x2400 training-camp clips and one letterboxed desktop sequence, fixed sample times. The separate clip development set is excluded. Labels by eye. Blank slots count, ? is omitted. Advice checks only visible card, cost, and static tile mask. No action-quality grading.')
    print(report['summary'],flush=True)
    (ROOT/'reports/perspective.json').write_text(json.dumps(report,indent=1)+'\n')

if __name__=='__main__':main()

