"""Separate replay-pattern context from the tactical decision.

The network estimates the card deployed next within four seconds of the
observed enemy play. It never replaces the policy's action, cost or tile.
A prediction for a card outside the current hand is suppressed.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from . import MODEL
from .advice import AREA,OFFENSE,RESET,SWARM,SPLASH,TANK_KILLERS,hit
from .catalog import CARDS,label,read
from .runtime import session,softmax

class ReplyRanker:
    def __init__(self):
        meta=read(MODEL/'replies.json')
        self.index={k:i for i,k in enumerate(meta['keys'])}
        self.temperature=meta['temperature']
        self.net=session(MODEL/'replies.onnx',1)
    def inputs(self,foe,me,deck):
        clock=foe.times[-1]
        ids=np.zeros((1,18),np.int64)
        ages=np.full((1,10),1200.,np.float32)
        for offset,side,n in ((0,foe,4),(4,me,6)):
            for i,(k,t) in enumerate(zip(side.history[::-1][:n],side.times[::-1][:n])):
                ids[0,i+offset]=self.index.get(k,0)
                ages[0,i+offset]=np.clip((clock-t)*20,0.,1200.)
        ages[0,0]=clock*20.
        ids[0,10:]=[self.index[k] for k in deck]
        return dict(ids=ids,ages=ages)
    def predict(self,foe,me,deck):
        values=self.inputs(foe,me,deck)
        raw=self.net.run(None,values)[0][0]
        return softmax(raw/self.temperature)

class ReplyWindow:
    def __init__(self,model):
        self.model=model
        self.stamp=None
        self.guess=None
    def update(self,tracker,s):
        me,foe=tracker.me,tracker.foe
        if not foe.times or len(s.deck)!=8 or not (0<=s.elapsed-foe.times[-1]<4):return None
        if me.since>=foe.since or not 0<=foe.times[-1]<=300:return None
        if me.times and me.times[-1]>foe.times[-1]:return None
        if 'barbarian-king' in s.deck or 'barbarian-king' in foe.history:return None
        deck=tuple(sorted(s.deck))
        if any(key not in self.model.index for key in deck):return None
        stamp=len(foe.history),len(me.history),deck
        if stamp!=self.stamp:
            self.stamp=stamp
            p=self.model.predict(foe,me,deck)
            j=int(p[:8].argmax())
            self.guess=(deck[j],float(p[j]),float(p[-1]))
        key,score,none=self.guess
        # Never present a weak second choice just because the best is absent.
        if score<.25 or score<none or not any(c.key==key and c.score>=.65 for c in s.hand[:4]):return None
        cost=s.cost(key)
        if not cost or key=='mirror':return None
        return dict(key=key,after=foe.history[-1],probability=round(score,3),cost=cost)

def reserve(call,s,target,supported,replies,prediction,stats):
    """Explain what to preserve during a hold, with no implied knowledge of a hidden hand."""
    if call.action!='wait' or call.origin!='policy' or supported:return call
    if target and target.key and target.score>=.53 and target.age<=.2 and replies and target.key==replies['after']:
        card=replies['key']
        cost=replies['cost']
        if card in OFFENSE or (card in AREA and target.key not in SWARM|RESET):return call
        if not hit(card,target) or s.elixir+.8<cost:return call
        if s.elixir<cost:
            reason=f'{label(target.key)} is approaching. Save {cost} elixir for {label(card)} if the lane stays exposed.'
        else:
            reason=f'Keep {label(card)} available for {label(target.key)}. Check the lane before committing {cost} elixir.'
        return replace(call,reason=reason)
    if target or not prediction or call.title!='Hold elixir':return call
    first=prediction[0]
    if first['probability']<.55:return call
    threat=first['key']
    c=CARDS.get(threat)
    if not c or c['kind']!='troop' or c['policy']==1:return call
    possible=[]
    for hand in s.hand[:4]:
        k=hand.key
        if not k or hand.score<.65 or k in OFFENSE or k in ('clone','mirror','rage'):continue
        if k in AREA and threat not in SWARM|RESET:continue
        card=CARDS[k]
        if card['target_buildings'] or (c['air'] and not card['hits_air']):continue
        ratio=stats.association(threat,k)
        if not ratio or ratio['rate']<.115:continue
        # Require either an appropriate defensive role or frequent deployment.
        suited=(k in SPLASH|AREA and threat in SWARM or k in TANK_KILLERS and c['hp']>1300
                or k in ('zap','electro-wizard') and threat in RESET or ratio['rate']>.18)
        if suited:possible.append((ratio['rate'],k))
    if not possible:return call
    _,k=max(possible)
    return replace(call,reason=f'If they play {label(threat)} next, keep {s.cost(k)} elixir for {label(k)}. Wait for the reveal.')

