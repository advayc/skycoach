"""Encode observations from pixels in Plan C Entity V2's public feature space.

Unavailable attributes stay at the model's padding/default value. Never replace
the current hand with a preferred deck or apply a play before seeing it.
"""
from __future__ import annotations
import math
import numpy as np

from .catalog import CARDS,FORMS,PLACEMENTS
from .arena import TOWER_XY,TOWER_HP,UID
from .policy import features
from .state import State,regen

def charge(key,form,count):
    if form=='hero':return (1.,1.)
    if form!='evo':return (0.,0.)
    cycle=CARDS[key]['cycles'] or 2
    k=count%(cycle+1)
    return (float(k==cycle),k/cycle)

def placements(key,state):
    if key=='mirror':
        if not state.cost('mirror'):return None
        key=state.last
    if key not in PLACEMENTS:return None
    mask=PLACEMENTS[key]
    # Occupied building footprints. The intact-tower template stays conservative
    # after destruction, even if a pocket might be available.
    if CARDS[key]['kind']=='building' or key=='miner':
        others=[u for u in state.units if u.kind=='building']
        if others:
            mask=mask.copy()
            for u in others:
                x,y=int(u.x),int(u.y)
                d=1 if key=='miner' else 2
                mask[max(0,y-d):y+d+1,max(0,x-d):x+d+1]=False
    return mask

def encode(s:State):
    n=min(128,len(s.units)+sum(h>0 for h in s.towers))
    o=features(max(1,n))
    a=o['scal']
    a[0]=s.elixir/10.
    a[s.phase]=1
    a[4]=s.elapsed>=180
    a[5]=max(0.,1-s.elapsed/180 if s.elapsed<180 else (300-s.elapsed)/120)
    a[6:12]=s.towers
    a[12]=int(s.towers[0]<.999 or min(s.towers[1:3])<=0)
    a[13]=int(s.towers[3]<.999 or min(s.towers[4:])<=0)
    a[14]=s.foe_elixir/10.
    o['tstate'][...]=sum(1<<i for i,slot in enumerate((4,5,1,2)) if s.towers[slot]<=0)
    o['card_mask'][0]=True
    for i,c in enumerate(s.hand[:5]):
        if not c.key:continue
        key=c.key
        variant=c.form if c.form!='normal' else s.form(key)
        o['hand_id'][i]=CARDS[key]['policy']
        o['hand_form'][i]=FORMS[variant]
        cost=s.cost(key)
        allowed=bool(i<4 and c.score>=.5 and cost is not None and s.elixir>=cost)
        if allowed:
            mask=placements(key,s)
            allowed=mask is not None and bool(mask.any())
        if i<4:o['card_mask'][1+i]=allowed
        o['hand_num'][i]=((cost or 0)/10,allowed,min(1.,max(0.,(cost or 0)-s.elixir)/regen(s.elapsed)/10.))
        o['hand_ext'][i]=charge(key,variant,s.counts[key])
        if c.form=='evo':o['hand_ext'][i]=(1.,1.)
    for i,(key,f) in enumerate(list(s.deck.items())[:8]):
        o['deck_id'][i]=CARDS[key]['policy'];o['deck_form'][i]=FORMS[f]
    for i,(key,f) in enumerate(list(s.foe_seen.items())[:8]):
        o['opp_id'][i]=CARDS[key]['policy'];o['opp_form'][i]=FORMS[f]
        o['opp_num'][i]=(1.,key in s.foe_history[-4:],min(1.,max(0,s.elapsed-s.foe_last.get(key,-50))/30))
        o['opp_ext'][i]=charge(key,f,s.foe_counts[key])
    if s.last:
        o['last_id'][0]=CARDS[s.last]['policy']
        if s.last_position:
            x,y=s.last_position
            o['last_num'][:]=x/18,y/32
    for i,(key,cost,ready) in enumerate(s.ability[:2]):
        can=ready and cost<=s.elixir
        o['ab_id'][i]=CARDS[key]['policy']
        o['ab_num'][i]=(can,cost/10.)
        o['ab_ext'][i]=(ready,0,1)
        o['card_mask'][5+i]=can
    j=0
    def entity(uid,x,y,vx,vy,hp,mx,radius,flying,enemy,kind,ability=False):
        nonlocal j
        if j>=128:return
        o['ent_id'][j,0]=uid
        num=o['ent_num'][j]
        num[:11]=(1.,x/18.,y/32.,vx/2.,vy/2.,hp,math.log1p(hp*mx)/10.,0.,radius/5.,flying,enemy)
        num[11+kind]=1.
        num[17]=ability
        j+=1
    for i,hp in enumerate(s.towers):
        if hp<=0:continue
        king=i%3==0
        mx=s.readings[i]/hp if s.readings[i] and hp>.20 else TOWER_HP[i]
        entity(310 if king else 383,*TOWER_XY[i],0.,0.,hp,mx,0.,False,i>=3,3 if king else 2)
    for u in s.units:
        c=CARDS.get(u.key,{})
        kind={'building':1,'troop':0,'spell':4}[u.kind]
        uid=UID.get(u.body,c.get('uid',1))
        if u.form!='normal':uid=c.get(u.form+'_uid') or uid
        radius=(c.get('radius') or 2.) if kind==4 else (1.5 if kind==1 else .54)
        entity(uid,u.x,u.y,u.vx,u.vy,u.hp if kind!=4 else 0,u.estimate,radius,u.air,u.enemy,kind,
               any(v[0]==u.key and v[2] and not u.enemy for v in s.ability))
    return o
