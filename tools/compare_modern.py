"""Tune on development sheets only. Report roster compatibility separately from recall."""
from collections import Counter
import json,sys
from app import ROOT
from app.arena import Box,read_body,identity
from app.fusion import combine
from app.evidence import owns,reconcile
from tools.candidate_field import LOCATION
from tools.coverage import POOL

def truth(split='dev'):
    ref={}
    for row in (ROOT/f'tests/field-{split}.txt').read_text().splitlines():
        if row.startswith('#') or not row:continue
        i,j,*sides=row.split()
        ref[(i,int(j))]={(s,k) for s,cards in enumerate(sides) for k in cards.split(',') if k!='-'}
    return ref

def observations():
    data=json.loads((POOL/'development-rosters.json').read_text())
    previous={}
    for row in map(json.loads,LOCATION.read_text().splitlines()):
        if not row['file'].startswith('coverage/'):continue
        _,i,file=row['file'].split('/')
        groups=[[(Box(*b[:6]),b[6],b[7] if b[1]<.57 else None,b[8] if b[1]<.57 else 0) for b in group] for group in row['boxes']]
        seen=previous.setdefault(i,[Counter(),Counter()])
        known=[dict(c.most_common(8)) for c in seen]
        for c,keys in zip(seen,row['shown']):c.update(k for k in keys if k)
        yield (i,int(file[:3])),groups,known,data[i]

def single(boxes):
    from dataclasses import replace
    for b,p,key,score in boxes:
        if max(p,1-p)<.62:continue
        if b.score<.28 and not (b.score>=.08 and key==b.label and score>.90):continue
        if key and key!=b.label and score>.92 and identity(key):
            b=replace(b,label=key)
        yield b,p

def bench(obs,labels,models,threshold=.28,use_deck=True,verbose=False):
    sides=0
    support=missing=0
    active=0
    positives=0
    den=0
    fp=Counter()
    raw_recall=0
    for frame,groups,known,decks in obs:
        trial=[groups[k] for k in models]
        paired=single(trial[0]) if len(trial)==1 else combine(trial,known if use_deck else ({},{}),threshold)
        units=[read_body(b,p>.5,max(p,1-p)) for b,p in paired]
        units=list(reconcile([u for u in units if u],*known,[],[1]*6,True))
        pred={(int(u.enemy),u.key) for u in units if u.key and u.kind!='spell'}
        if frame in labels:
            want=labels[frame]
            positives+=len(pred&want)
            raw_recall+=sum(k in {q for _,q in pred} for _,k in want)
            den+=len(want)
            if verbose:print(frame,','.join(('+' if s else '-')+k for s,k in want-pred),'added',','.join(('+' if s else '-')+k for s,k in pred-want))
        active+=bool(pred)
        for team,k in pred:
            if owns(decks[team],k):support+=1
            elif owns(decks[1-team],k):sides+=1
            else:missing+=1;fp[k]+=1
    total=support+missing+sides
    return dict(models=models,threshold=threshold,clear=den,hits=positives,either=raw_recall,compatible=support,
         wrong_team=sides,outside=missing,frames=len(obs),populated=active,percent=round(support*100/max(1,total),1))

if __name__=='__main__':
    obs=list(observations())
    labels=truth()
    runs=[]
    for opts in [[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2]]:
        for th in ([.28] if len(opts)==1 else [.26,.30,.35,.40]):
            r=bench(obs,labels,opts,th)
            runs.append(r)
            print(''.join(str(x+8) for x in opts),th,'correct',r['hits'],'of',r['clear'],'id',r['either'],'compatible',r['compatible'],r['percent'],'%',flush=True)
    (ROOT/'reports/fusion-dev.json').write_text(json.dumps(runs,indent=1)+'\n')
