"""Controlled tests of the revised, delayed coach. No connection to a game.

Give it names, quantized public movement, tower ratios and approximate visible
bar fractions. Do not use the available-action mask until *after* committing
to a suggestion. The simulator applies or rejects that exact choice 10 ticks
later. No knowledge of execution success is given to the coach ahead of time.
"""
from collections import Counter
from app.catalog import ROWS,CARDS
from app.anticipation import Anticipation
from app.tactics import Tactical
from app.features import encode
from app.hud import Card
from tools.visible_sim import picture

MODES=('revised','projection','rescue')
STATS=None

def prepare(seat):
    global STATS
    if STATS is None:STATS=Anticipation()
    if not hasattr(seat,'agent'):
        seat.agent=Tactical(None,STATS,lead=0. if seat.mode=='revised' else .35,rescue=seat.mode=='rescue')
        seat.category=Counter()
        seat.queue=None
        seat.given=None
        seat.next_turn=0
    snap=picture(seat,detailed=True)
    if seat.given:
        t,call=seat.given
        if seat.tick-t<21 and call.slot<=4 and snap.hand[call.slot-1].key==call.key:
            # A visible pending slot is blank until it comes back. A player
            # who chose a card also knows its cost. No simulator pending header.
            snap.hand[call.slot-1]=Card()
            snap.elixir=max(0.,snap.elixir-call.cost)
        else:seat.given=None
    seat.s=seat.agent.observe(snap,seat.tick/20.,bool(seat.given))
    seat.pix=encode(seat.s)
    return seat.pix

def pick(seat,scores):
    choice=seat.agent.select(seat.s,seat.pix,scores)
    if seat.queue or seat.tick<seat.next_turn or seat.tick<90:return 0
    return choice

def refuse(seat,key):
    seat.closed+=1
    seat.category[key]+=1
    return 0

def resolve(seat,choice,tiles):
    if not choice and not seat.queue:return 0
    if seat.queue:
        t,call=seat.queue
        if seat.tick<t:return 0
        seat.queue=None
    else:
        call=seat.agent.resolve(seat.s,seat.pix,choice,tiles)
        if call.action=='wait':
            seat.category['hold']+=1
            return 0
        seat.queue=(seat.tick+10,call)
        return 0
    if call.action=='ability':
        tag=next((a for a in seat.abil if ROWS.get(a[4])==call.key),None)
        if tag is None:return refuse(seat,'ability_absent')
        _,k,uid,_,card,_,_=tag
        action=seat.a.S.L.first_ability+k
        if not seat.mask[action]:return refuse(seat,'ability_locked')
        seat.a.last_given=('ability',card,-1,uid)
        seat.agent.ready.used[call.key]=seat.tick/20.
        seat.abilities+=1
        seat.next_turn=seat.tick+10
    else:
        action=1+(call.slot-1)*576+seat.a.seat_tile_of_cell(call.cell)
        if ROWS.get(seat.hand[call.slot-1])!=call.key:return refuse(seat,'slot_changed')
        if not seat.mask[action]:
            return refuse(seat,'input_closed' if not seat.mask[1:2305].any() else 'tile_closed')
        seat.a.last_given=('play',seat.hand[call.slot-1],call.cell,None)
        seat.given=seat.tick,call
        seat.next_turn=seat.tick+15
        seat.actions+=1
    seat.category[call.origin]+=1
    seat.agent.hazard=0.
    return int(action)
