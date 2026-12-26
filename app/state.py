"""Causal tracking. Only changes actually observed in footage enter the history."""
from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass,field,replace
import math
import numpy as np

from .arena import TOWER_HP,AMBIGUOUS,Unit,Field
from .catalog import CARDS,DEFAULT,FORMS,price,valid_deck
from .hud import Card,Readout
from .evidence import reconcile

def regen(seconds):
    return .356 if seconds<120 else .714 if seconds<240 else 1.074

def clock_label(remaining,ot):
    return ('+' if ot else '')+f'{remaining//60}:{remaining%60:02d}'

@dataclass
class State:
    elapsed:float
    elixir:float
    hand:list[Card]
    deck:dict[str,str]
    units:list[Unit]
    towers:list[float]
    readings:list[int|None]
    foe_elixir:float=6.
    foe_seen:dict[str,str]=field(default_factory=dict)
    foe_last:dict[str,float]=field(default_factory=dict)
    foe_history:list[str]=field(default_factory=list)
    foe_counts:Counter=field(default_factory=Counter)
    counts:Counter=field(default_factory=Counter)
    last:str|None=None
    last_position:tuple[float,float]|None=None
    ability:list[tuple[str,int,bool]]=field(default_factory=list)
    inferred:bool=False
    @property
    def elapsed_text(self):
        ot=self.elapsed>=180
        return clock_label(max(0,round((300 if ot else 180)-self.elapsed)),ot)
    @property
    def phase(self):return 1 if self.elapsed<120 else 2 if self.elapsed<240 else 3
    def cost(self,key):
        return price(key,self.elixir,self.last)
    def form(self,key):
        return self.deck.get(key,'normal')

class Cycle:
    """Independent data for each player. A missing crop never counts as a play."""
    def __init__(self):
        self.hand=[Card() for _ in range(5)]
        self.at=[-1e4]*5
        self.memory=[Card() for _ in range(5)]
        self.votes=Counter()
        self.variants={}
        self.form_votes=Counter()
        self.shown={}
        self.played=Counter()
        self.history=[]
        self.times=[]
        self.match_time=None
        self.last={}
        self.since=-100.
        self.prev_elixir=None
        self.suspect={}
        self.previews=deque(maxlen=24)
        self.spent=-100.
        self.pending={}
    def reveal(self,key,variant='normal',weight=1.):
        if not key:return
        self.votes[key]+=weight
        card=CARDS.get(key,{})
        if (variant not in FORMS or (variant=='hero' and not card.get('hero'))
                or (variant=='evo' and not card.get('cycles'))):
            # A form the card cannot have is a misread, not evidence.
            variant='normal'
        self.variants.setdefault(key,'normal')
        if variant!='normal':
            # A power form stays once confirmed, but one weak portrait is not enough.
            self.form_votes[key,variant]+=weight
            if self.form_votes[key,variant]>=.8:self.variants[key]=variant
        best={k for k,score in self.votes.most_common(8) if score>=.8}
        self.shown={k:f for k,f in self.variants.items() if k in best}
    def play(self,key,t):
        if not key or (self.history and self.history[-1]==key and t-self.since<2.5):return False
        self.played[key]+=1
        self.history.append(key)
        self.times.append(self.match_time if self.match_time is not None else t)
        self.since=t
        self.last[key]=t
        return True

    def update(self,cards,elixir,t):
        changed=[]
        slots=[c.key for c in cards[:4] if c.key]
        old_next=self.memory[4].key
        if self.prev_elixir is not None and elixir is not None and elixir<self.prev_elixir:
            self.spent=t
        if old_next:self.previews.append((old_next,t))
        recently_next={k for k,at in self.previews if t-at<1.2}
        unstable=sum(not k.key or k.score<.36 for k in cards[:4])
        for i,c in enumerate(cards):
            if not c.key or c.score<.36:
                self.hand[i]=Card()
                continue
            old=self.memory[i]
            if i<4 and old.key and old.key!=c.key and old.key not in slots and t-self.at[i]<2.25:
                # The incoming preview flies across other cards. A partial
                # hand can briefly put the new portrait in an adjacent slot.
                # Require the same slot twice if another slot is hidden.
                if unstable and self.pending.get(i)!=(old.key,c.key):
                    self.pending[i]=(old.key,c.key)
                    self.hand[i]=Card()
                    continue
                # Replacement by the previous preview is evidence even if elixir OCR skipped.
                # One elixir drop explains at most one play.
                if c.key in recently_next or (t-self.spent<.8 and self.spent>self.since):
                    changed.append(old.key)
            self.pending.pop(i,None)
            self.at[i]=t
            self.memory[i]=c
            self.hand[i]=c
            self.reveal(c.key,c.form,c.score)
        played=len(changed)==1 and self.play(changed[0],t)
        if elixir is not None:self.prev_elixir=elixir
        return changed[0] if played else None

    def observe_board(self,units,t):
        discovered=[]
        kinds=Counter(u.key for u in units if u.enemy and u.key and u.age<.02 and u.score>=.5)
        for u in units:
            if not (u.enemy and u.key and u.score>=.51 and u.age<.02):continue
            raw=u.body.removesuffix('-evolution')
            key=u.key
            if raw in AMBIGUOUS:
                # A lone minion could also be from a horde. Require group evidence.
                if raw=='minion' and kinds[key]>=3:key='minion-horde' if kinds[key]>=5 else 'minions'
                elif raw=='archer' and kinds[key]>=2:key='archers'
                elif raw=='musketeer' and kinds[key]>=3:key='three-musketeers'
                elif raw=='skeleton' and kinds[key]>=7:key='skeleton-army'
                else:continue
            count,when=self.suspect.get(key,(0,-500))
            if t-when>.85:count=0
            if t>when: count+=1
            self.suspect[key]=count,t
            if count<2 and u.score<.87:continue
            self.reveal(key,u.form,.42 if count>1 else .8)
            # Do not invent a new enemy play every frame or for every member of a group.
            if count in (1,2) and t-self.last.get(key,-500)>6 and key not in discovered:
                self.play(key,t)
                discovered.append(key)
        return discovered

class Health:
    def __init__(self):
        self.f=[1.]*6
        self.hp=[None]*6
        self.max_hp=[None]*6
        self.missing=[0]*6
        self.q=[deque(maxlen=3) for _ in range(6)]
    def king(self,i,tower):
        # Inactive kings have no HP label. A missing crown can be an emote
        # or an occlusion, and must never mark a king destroyed.
        hp,share=tower.hp,tower.fraction
        if not tower.present or not hp:return
        if self.hp[i] is not None and hp>self.hp[i]+5:
            self.q[i].clear()
            return
        self.q[i].append(hp)
        if self.q[i].count(hp)<2:return
        self.hp[i]=hp
        if share is not None and share>=.94 and hp>=3500:
            self.max_hp[i]=max(self.max_hp[i] or 0,hp)
        if self.max_hp[i]:
            self.f[i]=min(1.,hp/self.max_hp[i])
        elif share is not None:
            self.f[i]=max(.01,min(1.,share))
    def update(self,obs:Field):
        for i,tower in enumerate(obs.towers):
            if i in (0,3):
                self.king(i,tower)
                continue
            if tower.present is False:
                self.missing[i]+=1
                if self.missing[i]>=5:
                    self.f[i]=0.;self.hp[i]=0
                continue
            if not tower.present:continue
            self.missing[i]=0
            hp=tower.hp
            bar=tower.fraction
            if hp is None and bar is None:continue
            if self.f[i]==0:self.f[i]=1.;self.hp[i]=None
            other=i+1 if i in (1,4) else i-1
            # Reject missing leading digits and pasted emote text inconsistent with the bar.
            # Check before learning the maximum so one misread cannot poison it.
            if hp is not None and bar is not None and (hp<1250*bar-85 or hp>7000*bar+450):
                hp=None
            if bar is not None and bar>=.94 and hp is not None and hp>1200:
                self.max_hp[i]=max(hp,self.max_hp[i] or 0)
            mx=self.max_hp[i] or self.max_hp[other]
            if hp is not None:
                if mx and hp>mx*1.02:
                    hp=None
                if mx and bar is not None and hp and abs(hp/mx-bar)>.24:
                    if not (hp<1000 and bar<.48):hp=None
            if hp and self.hp[i] and hp>self.hp[i]+5 and self.hp[i]>.35*(mx or TOWER_HP[i]):
                self.q[i].clear()
            if hp is not None:self.q[i].append(hp)
            if self.q[i]:
                val,hits=Counter(self.q[i]).most_common(1)[0]
                if hits>=2:self.hp[i]=val
            if mx and self.hp[i]:self.f[i]=min(1.,self.hp[i]/mx)
            elif bar is not None:self.f[i]=max(.01,bar)
            elif self.hp[i]:self.f[i]=min(1.,self.hp[i]/TOWER_HP[i])

class Tracker:
    def __init__(self,deck=DEFAULT):
        self.expected=valid_deck(deck['cards'],deck['forms']) if deck else {}
        self.auto=not bool(self.expected)
        self.me=Cycle()
        self.foe=Cycle()
        self.health=Health()
        self.foe_elixir=6.
        self.units=[]
        self.last_time=None
        self.last_elapsed=None
        self.next_uid=1
        self.last_position=None
        self.last_real_clock=-1e5
        self.last_mana=-1e5
        self.last_elixir=None
        self.last_anchor=-1e5
        self.last_play=None
        self.last_step=None
    def associate(self,units,dt):
        new=[]
        used=set()
        for u in sorted(units,key=lambda u:-u.score):
            dist,i=min(((math.hypot(old.x-u.x,old.y-u.y),i) for i,old in enumerate(self.units)
                        if i not in used and old.enemy==u.enemy and u.key==old.key),default=(100,-1))
            if dist<1.65+min(1.1,dt*2.3):
                old=self.units[i]
                used.add(i)
                u.uid=old.uid
                if old.bar_age+dt<=.45 and u.form==old.form and dist<1.1:
                    if math.isfinite(u.bar_age):
                        u.hp=.78*u.hp+.22*old.hp
                    else:
                        u.hp=old.hp
                        u.bar_age=old.bar_age+dt
                if dt>.03:
                    u.vx=.48*old.vx+.52*max(-3.,min(3.,(u.x-old.x)/(dt+old.age)))
                    u.vy=.48*old.vy+.52*max(-3.,min(3.,(u.y-old.y)/(dt+old.age)))
            else:
                u.uid=self.next_uid;self.next_uid+=1
            new.append(u)
        for i,u in enumerate(self.units):
            if i in used or u.kind=='spell' or u.age+dt>.42 or u.score<.55:continue
            if any(v.enemy==u.enemy and math.hypot(v.x-u.x,v.y-u.y)<.9 for v in new):continue
            new.append(replace(u,age=u.age+dt,score=u.score*.78,bar_age=u.bar_age+dt))
        self.units=new[:100]

    def update(self,hud:Readout,field:Field,t):
        self.last_time=t
        if hud.seconds is not None:
            elapsed=(300 if hud.overtime else 180)-hud.seconds
            # Allow the clock to advance by the real time since the last accepted reading.
            since=t-self.last_real_clock
            # TV Royale can be recorded at 4x. Two consecutive source frames
            # a little over a second apart may straddle five clock ticks.
            limit=max(4.,since*4.+1.1 if hud.tv else since*1.25+2.)
            if self.last_elapsed is None or self.last_elapsed-.5<=elapsed<=self.last_elapsed+limit:
                self.last_elapsed=float(min(300,elapsed))
                self.last_real_clock=t
        if self.last_elapsed is None or t-self.last_real_clock>2.:return None
        elapsed=self.last_elapsed
        if field.anchor_count>=3:self.last_anchor=t
        if t-self.last_anchor>.45:return None
        if hud.elixir is not None:
            self.last_mana=t
            self.last_elixir=min(10.,hud.elixir+hud.fraction)
        if self.last_elixir is None or t-self.last_mana>.29:return None
        # Frames rejected above still pass match time. Age units and regenerate
        # enemy elixir across the whole gap, not just the last frame interval.
        dt=max(0.,t-self.last_step) if self.last_step is not None else 0.
        self.last_step=t
        self.health.update(field)
        self.me.match_time=self.foe.match_time=elapsed
        self.last_play=self.me.update(hud.hand,hud.elixir,t)
        if not self.auto:
            unexpected=set(self.me.shown)-set(self.expected)
            # A lifted or changing portrait may be wrong even at high confidence.
            # Require corroboration before abandoning the selected roster.
            if len(unexpected)>=2 or any(self.me.votes[k]>=1.5 for k in unexpected):
                self.auto=True
        current=dict(self.me.shown if self.auto else self.expected)
        for k,v in self.me.variants.items():
            if v!='normal' and k in current:current[k]=v
        if hud.tv:
            if hud.enemy_hand:self.foe.update(hud.enemy_hand,hud.enemy_elixir,t)
            if hud.enemy_elixir is not None:self.foe_elixir=float(hud.enemy_elixir)
        corrected=reconcile(field.units,current,self.foe.shown,self.units,self.health.f,hud.tv)
        self.associate(list(corrected),dt)
        if self.last_play:
            self.last_position=None
        if self.me.history and self.last_position is None and t-self.me.since<1.5:
            unit=next((u for u in self.units if not u.enemy and u.key==self.me.history[-1] and u.age==0),None)
            if unit:self.last_position=(unit.x,unit.y)
        if not hud.tv:
            cost=sum(max(0,price(c) or 0) for c in self.foe.observe_board(self.units,t))
            self.foe_elixir=max(0.,min(10.,self.foe_elixir+regen(elapsed)*dt)-cost)
        # The camera cannot prove readiness from a portrait alone. Suggestions for
        # visible champion bodies are conditional, never fake enabled buttons.
        return State(elapsed,self.last_elixir,self.me.hand.copy(),current,self.units,self.health.f.copy(),
                     self.health.hp.copy(),self.foe_elixir,self.foe.shown.copy(),{k:elapsed-(t-at) for k,at in self.foe.last.items()},
                     self.foe.history.copy(),self.foe.played.copy(),self.me.played.copy(),
                     self.me.history[-1] if self.me.history else None,self.last_position,inferred=self.auto)
