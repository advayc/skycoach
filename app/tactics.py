"""Policy adapters shared by the local coach and delayed-action tests.

No ability readiness signal or internal unit HP is available to the app. Use
only visible bodies, approximate bar fill and recent spending. Ability cues
are always conditional and do not assert that the button can be tapped.
"""
from __future__ import annotations
from dataclasses import replace
from collections import Counter
import math
import numpy as np
from .advice import (AREA, Call, Recommender, SHORT, explain, hit, label, lane,
                     near_target, potential_ability, sealed, text_tile, threat, wait)
from .catalog import CARDS
from .features import encode,placements
from .policy import best_tile

class Readiness:
    """Conservative availability estimates. A new sighting needs confirmation."""
    def __init__(self):
        self.seen={}
        self.last={}
        self.used={}
        self.mana=None

    def update(self,s,now,played=False):
        visible=[]
        for u in s.units:
            if u.enemy or not u.key or u.score<.48 or u.age>.31:continue
            k=u.key
            c=CARDS[k]
            if not c['ability'] or k not in s.deck:continue
            if c['rarity']!='champion' and s.form(k)!='hero' and u.form!='hero':continue
            if k in visible:continue
            if now-self.last.get(k,-600)>2.5:
                self.seen[k]=now
                if now-self.last.get(k,-600)>5:self.used.pop(k,None)
            self.last[k]=now
            visible.append(k)
        visible.sort(key=lambda k:self.seen[k])
        # A matching spend with a stable hand may be ability activation. Do
        # not offer it again immediately when the hand is obscured.
        if self.mana is not None and not played and all(c.key for c in s.hand[:4]):
            spent=math.floor(self.mana)-math.floor(s.elixir)
            matching=[k for k in visible if CARDS[k]['ability']==spent]
            if spent>0 and len(matching)==1:self.used[matching[0]]=now
        self.mana=s.elixir
        s.ability=[(k,CARDS[k]['ability'],now-self.seen[k]>=.4 and now-self.used.get(k,-600)>13.)
                   for k in visible[:2]]
        return s

def lethal(s,key):
    card=CARDS[key]
    if key not in ('zap','fireball','giant-snowball','arrows','rocket','lightning','freeze'):return None
    # No exact level from a single frame. Require a margin on a repeatedly
    # read, low-health princess tower and never claim a guaranteed finish.
    damage=card.get('tower_damage',0)
    options=[(s.readings[i],i) for i in (4,5) if s.readings[i] and
             s.readings[i]<=damage*.80 and .001<=s.towers[i]<.12]
    if not options:return None
    hp,i=min(options)
    return (3.5 if i==4 else 14.5,25.5,hp)

def finish(s):
    candidates=[]
    for i,c in enumerate(s.hand[:4]):
        if not c.key or c.score<.72:continue
        k=c.key
        value=lethal(s,k)
        if not value or s.cost(k)>s.elixir:continue
        x,y,hp=value
        if not placements(k,s)[int(y),int(x)]:continue
        candidates.append((s.cost(k),i,k,x,y,hp))
    if not candidates:return None
    cost,i,k,x,y,hp=min(candidates)
    return Call('play',label(k),f'The {lane(x)} tower reads {hp} HP. Check your spell damage for the finish.',
                f'{SHORT.get(k,label(k))}. {lane(x)} tower.',i+1,k,x,y,text_tile(x,y,True),'play','finish',cost)

def power(s,idx,chance):
    if idx>=len(s.ability):return sealed(s)
    k,cost,estimated=s.ability[idx]
    if not estimated or s.elixir<cost:return sealed(s)
    name=label(k)
    trigger={'golden-knight':'Dash','electro-wizard':'Surging Strikes'}.get(k,name+' ability')
    why=potential_ability(replace(s,units=sorted(s.units,key=lambda u:u.key!=k)))
    if k=='golden-knight':why='Check dash range to the first ground target. Chain through defenders toward the tower.'
    if k=='electro-wizard':why='Use the stun when the beams can catch two targets. Keep enough elixir for defense.'
    if not why or not why.startswith('Check '+name) and k not in ('electro-wizard','golden-knight'):
        why=f'{name} is visible. Check that the ability is ready and has a target before spending.'
    return Call('ability',trigger+' if ready',why,trigger+' if ready.',idx+5,k,
                urgency='ability',origin='ability',cost=cost,chance=chance)

class Tactical(Recommender):
    """Estimate the board at reaction time before ranking the available cards."""
    def __init__(self,policy,stats,lead=.35,rescue=False):
        super().__init__(policy,stats)
        self.lead=lead
        self.rescue=rescue
        self.ready=Readiness()
        self.asked={}
        self.clock=-10.
        self.last_rescue=-10.

    def observe(self,s,now,played=False):
        self.clock=now
        self.ready.update(s,now,played)
        for i,(key,cost,ok) in enumerate(s.ability):
            if now-self.asked.get(key,-100)<4.:s.ability[i]=(key,cost,False)
        if not self.lead:return s
        units=[]
        for u in s.units:
            if u.kind!='troop' or u.age>.2 or u.score<.40:units.append(u);continue
            # Short, bounded lookahead. Do not extrapolate a charge through a tower.
            f=self.lead
            x=max(.25,min(17.75,u.x+max(-.70,min(.70,u.vx*f))))
            y=max(.25,min(31.75,u.y+max(-.80,min(.80,u.vy*f))))
            units.append(replace(u,x=x,y=y))
        return replace(s,units=units)

    def choose(self,s,now=None,played=False):
        s=self.observe(s,now if now is not None else s.elapsed,played)
        return super().choose(s)

    def select(self,s,obs,scores):
        self.current=round(float(scores[1:].sum()),5)
        self.override=False
        if s.elapsed<4.5 or s.elapsed>=300:return 0
        p=self.current
        self.hazard=1.-(1.-self.hazard)*(1.-p)
        if p>=.18 or self.hazard>=.57:
            self.hazard=0.
            return int(np.argmax(scores[1:]))+1
        if self.rescue and self.clock-self.last_rescue>=3.5:
            target,danger,supported=threat(s)
            if target and not supported and target.key and danger>.86 and target.hp>.30 and target.score>.62 and target.y<12 and target.age<.21:
                hazard=self.hazard
                self.hazard=0.
                k=super().select(s,obs,scores)
                if self.override:
                    self.last_rescue=self.clock
                    return k
                self.hazard=hazard
        return 0

    def resolve(self,s,obs,choice,tiles):
        if s.elapsed>=300:return wait('Match over','Review the last exchange on the timeline.')
        end=finish(s)
        if end:return end
        if choice>=5:
            result=power(s,choice-5,self.current)
            if result.key:self.asked[result.key]=self.clock
            return result
        return super().resolve(s,obs,choice,tiles)
