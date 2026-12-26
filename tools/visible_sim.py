"""Controlled test of the actual coaching logic with simplified observations.

A simulator can supply public unit identities and coordinates perfectly. Here
we discard remaining HP, statuses, projectile paths, card access masks, motion
precision, private state, ability readiness, and pending commands. No images
are involved and the score is not an end-to-end win rate.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import math,numpy as np
from app.arena import Unit
from app.catalog import CARDS,ROWS,DEFAULT,DECKS
from app.state import State
from app.hud import Card
from app.anticipation import Anticipation
from app.advice import Recommender
from app.features import encode

def name_map():
    out={}
    for key,card in CARDS.items():
        for field,mode in [('uid','normal'),('evo_uid','evo'),('hero_uid','hero')]:
            ix=card[field]
            if not ix or ix==1:continue
            if ix not in out or key in ('minions','goblins','skeletons','musketeer','barbarians','bats','evolved-archers'):
                out[ix]=(key,mode)
    return out
TAGS=name_map()
STATS=None

def picture(s,detailed=False):
    o=s.obs
    me=s.a
    sec=min(299.8,s.tick/20.)
    hand=[Card(ROWS.get(k),'normal',1.) for k in s.hand]
    key=next((k for k,c in CARDS.items() if c['policy']==o['hand_id'][4]),None)
    hand.append(Card(key,'normal',1.))
    deck=DECKS[s.m.home]
    forms=dict(zip(deck['cards'],deck['forms']))
    foe={ROWS[k]:v or 'normal' for k,v in me.trk.seen if k in ROWS}
    units=[]
    for ids,vars in zip(o['ent_id'],o['ent_num']):
        if vars[0]==0:break
        ty=int(vars[11:17].argmax())
        if ty not in [0,1]:continue
        k,f=TAGS.get(int(ids[0]),(None,'normal'))
        if not k:continue
        units.append(Unit(k,bool(vars[10]),round(float(vars[1])*18*4)/4,round(float(vars[2])*32*4)/4,.95,
            body=k,form=f,hp=max(.05,round(float(vars[5])*5)/5) if detailed else 1.,
            vx=round(float(vars[3])*4)/2,vy=round(float(vars[4])*4)/2))
    last,cell=me.last
    return State(sec,float(o['scal'][0])*10,hand,forms,units,[round(float(h),2) for h in o['scal'][6:12]],
        [None]*6,float(o['scal'][-1])*10,foe,{ROWS[k]:v/20. for k,v in me.trk.last_tick.items() if k in ROWS},
        [ROWS[k] for k in me.trk.history if k in ROWS],
        Counter({ROWS[k]:n for k,n in me.trk.counts.items() if k in ROWS}),
        Counter({ROWS[k]:n for k,n in me.plays.items() if k in ROWS}),ROWS.get(last),
        (cell%18+.5,cell//18+.5) if cell is not None and cell>=0 else None)

def prepare(seat):
    global STATS
    if STATS is None:STATS=Anticipation()
    if not hasattr(seat,'coach'):
        seat.coach=Recommender(None,STATS)
        seat.queue=None
        seat.category=Counter()
        seat.last_action=-99
    seat.s=picture(seat)
    seat.pix=encode(seat.s)
    return seat.pix

def pick(seat,scores):
    choice=seat.coach.select(seat.s,seat.pix,scores)
    # A just submitted card remains visible in the simulator's hand for
    # one full second including the pending tick. Wait until the next
    # quarter-second decision, without inspecting the simulator's private queue.
    if seat.queue is not None or seat.tick<90 or seat.tick-seat.last_action<25:return 0
    return choice

def resolve(seat,choice,tiles):
    if not choice and not seat.queue:return 0
    if seat.queue:
        tick,call=seat.queue
        if seat.tick<tick:return 0
        seat.queue=None
    else:
        call=seat.coach.resolve(seat.s,seat.pix,choice,tiles)
        if call.action!='play':
            seat.category['hold']+=1
            return 0
        if seat.mode=='delay':
            seat.queue=(seat.tick+10,call)
            return 0
    action=1+(call.slot-1)*576+seat.a.seat_tile_of_cell(call.cell)
    if not seat.mask[action] or ROWS.get(seat.hand[call.slot-1])!=call.key:
        seat.closed+=1
        return 0
    seat.a.last_given=('play',seat.hand[call.slot-1],call.cell,None)
    seat.category[call.origin]+=1
    seat.last_action=seat.tick
    seat.actions+=1
    return int(action)
