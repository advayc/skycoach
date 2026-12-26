"""Merge detector proposals for a single frame without using hidden match state."""
from dataclasses import replace
from collections import defaultdict
from .crops import crop

def overlap(a,b):
    dx=abs(a.x-b.x); dy=abs(a.y-b.y)
    w=min(a.w,b.w,(a.w+b.w)*.5-dx)
    h=min(a.h,b.h,(a.h+b.h)*.5-dy)
    if w<=0 or h<=0:return 0.
    return w*h/(a.w*a.h+b.w*b.h-w*h+1.e-6)

def clusters(groups):
    # Match each detector's object once. A second instance of the same class
    # must not merge with the first just because they are in a crowd.
    blocks=[]
    for _,j,b,p,name,conf in sorted(((b.score,j,b,p,n,q) for j,rows in enumerate(groups)
                      for b,p,n,q in rows),key=lambda r:-r[0]):
        best=max(((overlap(b,items[0][1]),i) for i,items in enumerate(blocks)
                  if not any(prev[0]==j for prev in items)),default=(0,-1))
        if best[0]>=.40:
            blocks[best[1]].append((j,b,p,name,conf))
        else:blocks.append([(j,b,p,name,conf)])
    return blocks

def combine(groups,known=((),()),threshold=.30):
    from .arena import identity
    from .evidence import owns
    for items in clusters(groups):
        top=items[0][1]
        scores=defaultdict(list)
        appearance={}
        total=side=0.
        for j,b,p,n,q in items:
            key=identity(b.label)
            if key:scores[key].append((b.score,b.label))
            if n and identity(n):
                k=identity(n)
                if k not in appearance or appearance[k][0]<q:appearance[k]=(q,n)
            total+=b.score;side+=b.score*p
        if not total:continue
        side/=total
        ranking=[]
        for key,values in scores.items():
            best,label=max(values)
            conf,alt=appearance.get(key,(0,None))
            support=sum(v for v,l in values)-best
            score=best+min(.27,support*.57)
            if conf>.55:score+=min(.22,(conf-.55)*.45)
            compatible=[owns(d,key) for d in known]
            if any(compatible):
                score+=.065
                if compatible[int(side>.5)]:score+=.035
            elif all(len(d)==8 for d in known):
                score-=.20
            ranking.append((score,label,best,conf))
        if not ranking:continue
        # A high-confidence crop can repair a handoff between lookalike cards.
        if appearance:
            (conf,label),key=max((v,k) for k,v in appearance.items())
            if conf>.91 and key not in scores and top.score<.54:
                ranking.append((top.score+.16,label,top.score,conf))
        score,label,raw,conf=max(ranking)
        if score<threshold or (raw<.10 and conf<.85):continue
        key=identity(label)
        ours,theirs=[owns(d,key) for d in known]
        if ours and not theirs and len(known[1])==8:side=min(side,.11)
        elif theirs and not ours and len(known[0])==8:side=max(side,.89)
        if max(side,1-side)<.61:
            if score<.45 or ours==theirs:continue
            side=.70 if theirs else .30
        yield replace(top,label=label,score=min(.99,score)),side

def classify(arena,image,raw,team,body,known,threshold=.30):
    flat=[b for boxes in raw for b in boxes]
    side=team(arena,flat)
    use=[i for i,b in enumerate(flat) if b.score<.57]
    extra=dict(zip(use,body.classify([crop(image,flat[i]) for i in use])))
    groups=[]
    i=0
    for boxes in raw:
        group=[]
        for b in boxes:
            group.append((b,float(side[i]),*extra.get(i,(None,0.))))
            i+=1
        groups.append(group)
    return combine(groups,known,threshold)
