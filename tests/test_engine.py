"""Session boundaries and display-time checks. No models or video fixture required."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from app.advice import Call,wait,potential_ability
from app.arena import Field,Tower,Unit,H,W,project,unproject
from app.catalog import DEFAULT
from app.engine import Session
from app.hud import Card,Readout,portrait
from app.state import Health,Tracker,State
from app.replies import ReplyWindow,reserve
from app.fusion import combine,clusters
from app.detector import Box

def cards(*ids):
    return [Card(k,'normal',.95) for k in ids]

def hand():
    return cards('bandit','fireball','zap','minions','royal-ghost')

def state(**extra):
    s=State(35,6,hand(),dict(zip(DEFAULT['cards'],DEFAULT['forms'])),[],[1.]*6,[None]*6)
    return replace(s,**extra)

def field():
    return Field((35,75,505,825),[],[Tower(True) for _ in range(6)],6,0,0)

def reading(sec=145,elixir=6,ot=False,tv=False):
    return Readout(tv,sec,ot,elixir,920,53,hand())

def engine():
    scene=SimpleNamespace(frame=reading(),arena=field())
    models=SimpleNamespace(policy=None,hud=SimpleNamespace(read=lambda *a:scene.frame),
        arena=SimpleNamespace(read=lambda *a,**kw:scene.arena),
        stats=SimpleNamespace(forecast=lambda *a:[]),turns=SimpleNamespace(forecast=lambda *a:[]),replies=None)
    return scene,Session(models)

def reader():
    scene,r=engine()
    r.decide=lambda *a:wait('Hold','Testing clock')
    return scene,r

def move():
    return Call('play','Bandit','Contest the bridge.',key='bandit',slot=1,cost=3,x=3.5,y=13.5)

BLANK=np.zeros((960,540,3),np.uint8)

def test_action_dropped_between_inferences_on_card_or_spend():
    scene,r=engine()
    r.advisor.choose=lambda *a:move()
    value=r.decide(state(),0)
    assert value.action=='play'
    assert r.decide(state(elixir=2.99),.08).action=='wait' and r.held is None
    assert r.decide(state(),.24).action=='play'
    s=state()
    s.hand[0]=Card('zap','normal',.99)
    assert r.decide(s,.25).action=='wait'
    assert not r.applicable(state(),replace(move(),slot=5))
    assert not r.applicable(state(),replace(move(),cost=2))
    s.hand[0]=Card('bandit','normal',.49)
    assert not r.applicable(s,move())

def test_previous_cue_expires_even_when_new_model_says_hold():
    _,r=engine()
    r.advisor.choose=lambda *a:move()
    assert r.decide(state(),0).action=='play'
    r.advisor.choose=lambda *a:wait('Hold','Check next card')
    assert r.decide(state(),.25).action=='play'
    assert r.decide(state(),1.25).action=='wait'
    assert r.held is None

def test_played_card_flushes_held_cue_without_waiting_for_policy():
    _,r=engine()
    r.advisor.choose=lambda *a:move()
    assert r.decide(state(),0).action=='play'
    r.tracker.last_play='minions'
    assert r.decide(state(),.05).action=='wait'
    assert r.changed and r.held is None

def test_area_spell_needs_same_live_target():
    _,r=engine()
    shot=Call('play','Fireball','Cast',key='fireball',slot=2,cost=4,x=6.5,y=9.5)
    foe=Unit('wizard',True,6.5,10,.8)
    assert r.applicable(state(units=[foe]),shot)
    for u in [replace(foe,enemy=False),replace(foe,age=.46),replace(foe,x=14.5),replace(foe,key=None)]:
        assert not r.applicable(state(units=[u]),shot)

def test_power_cannot_survive_spending_or_disappearing_champion():
    _,r=engine()
    hint=Call('ability','Dash','If ready',key='golden-knight',slot=5,cost=1)
    troop=Unit('golden-knight',False,9,14,.9)
    s=state(units=[troop,Unit('goblins',True,9,15,.9),Unit('skeletons',True,8,15,.9)])
    assert potential_ability(s) is None
    s.ability=[('golden-knight',1,True)]
    assert 'Dash' in potential_ability(s)
    r.cue_elixir=s.elixir
    r.held=hint
    assert r.applicable(s,hint)
    assert not r.applicable(replace(s,elixir=5),hint)
    assert not r.applicable(replace(s,units=[]),hint)
    r.advisor.ready.used[hint.key]=0.
    r.advisor.clock=4.
    assert not r.applicable(s,hint)

def test_seeks_and_layout_changes_clear_match_history():
    scene,r=reader()
    assert r.process(BLANK,12)['active']
    for t,tv in ((11,False),(15,False),(15.2,True)):
        previous=r.tracker
        scene.frame=reading(tv=tv)
        assert r.process(BLANK,t)['active']
        assert r.tracker is not previous

def test_single_bad_clock_suppresses_call_and_requires_confirmed_new_match():
    scene,r=reader()
    assert r.process(BLANK,0)['clock']=='2:25'
    old=r.tracker
    scene.frame=reading(170)
    assert not r.process(BLANK,.15)['active']
    assert r.last_state is None and r.held is None
    assert r.tracker is old
    assert r.process(BLANK,.32)['clock']=='2:50'
    assert r.tracker is not old

def test_flashing_red_clock_is_not_an_overtime_jump():
    scene,r=reader()
    scene.frame=reading(10)
    assert r.process(BLANK,0)['clock']=='0:10'
    scene.frame=reading(9,ot=True)
    assert r.process(BLANK,.3)['clock']=='0:09'
    scene.frame=reading(0,ot=True)
    assert not r.process(BLANK,1.2)['active']

def test_overtime_and_speedup_continuity():
    scene,r=reader()
    scene.frame=reading(3,tv=True)
    assert r.process(BLANK,0)['clock']=='0:03'
    tr=r.tracker
    scene.frame=reading(118,ot=True,tv=True)
    assert r.process(BLANK,1.05)['clock']=='+1:58'
    assert r.tracker is tr
    scene.frame=reading(114,ot=False,tv=True)
    assert r.process(BLANK,2.10)['clock']=='+1:54'

def test_no_elixir_no_cue_even_if_hand_was_visible():
    scene,r=reader()
    assert r.process(BLANK,0)['active']
    scene.frame=reading(elixir=None)
    res=r.process(BLANK,.1)
    assert not res['active'] and 'advice' not in res and r.last_state is None
    scene.frame=reading()
    scene.arena.anchor_count=2
    assert not r.process(BLANK,.2)['active']

def test_rejects_invalid_timestamps_and_frames():
    _,r=reader()
    for n in [float('nan'),float('inf'),-1]:
        with pytest.raises(ValueError):r.process(BLANK,n)
    with pytest.raises(ValueError):r.jpeg(b'not an image',0)
    with pytest.raises(ValueError):portrait(BLANK[:150])

def test_transforms_map_back_to_source():
    img=np.zeros((900,1500,3),np.uint8)
    img[:,540:960]=120
    view,bounds=portrait(img)
    assert bounds==(540,0,420,900) and view.shape[1]==540
    for x,y in [(1.,1.),(8.5,15.5),(17.,31.)]:
        assert unproject(*project(x,y))==pytest.approx((x,y))

def test_lone_out_of_deck_portrait_does_not_discard_preset():
    t=Tracker()
    read=reading()
    read.hand[1]=Card('giant','normal',.995)
    assert not t.update(read,field(),0.).inferred
    assert t.update(read,field(),.2).inferred

def test_activated_kings_require_two_votes_and_survive_occlusion():
    h=Health()
    f=field()
    f.towers[0]=Tower(True,7000,1.)
    f.towers[3]=Tower(True,3510,.5)
    h.update(f)
    assert h.hp[0] is None and h.hp[3] is None
    h.update(f)
    assert h.hp[0]==7000 and h.hp[3]==3510 and h.f[3]==.5
    f.towers[0]=Tower(True,4200,.58)
    f.towers[3]=Tower(False)
    for _ in range(8):h.update(f)
    assert h.f[0]==.6 and h.hp[3]==3510
    f.towers[0]=Tower(True,8200,.96)
    for _ in range(4):h.update(f)
    assert h.hp[0]==4200 and h.f[0]==.6

def test_fusion_keeps_multiple_units_per_side_and_discards_weak_solo():
    def box(x,conf):return (Box('archer',conf,x,230.,31.,38.),.98,None,0.)
    a,b=box(115,.7),box(119,.8)
    mirrored=box(115,.65)
    groups=[[a,b,box(330,.08)],[mirrored]]
    assert len(list(combine(groups)))==2
    assert sorted(map(len,clusters(groups)))==[1,1,2]

def test_observed_reply_never_leaks_into_future_turns():
    t=Tracker()
    t.foe.match_time=35.
    assert t.foe.play('balloon',5.)
    predictions=[]
    def predict(foe,me,deck):
        predictions.append(tuple(foe.history))
        p=np.zeros(9)
        p[deck.index('minions')]=.72
        p[8]=.10
        return p
    window=ReplyWindow(SimpleNamespace(predict=predict,index=set(DEFAULT['cards'])))
    s=state()
    guess=window.update(t,s)
    assert guess['key']=='minions'
    assert window.update(t,s)==guess and len(predictions)==1
    enemy=Unit('balloon',True,3,13,.85)
    hold=wait('Hold elixir','Wait.')
    tip=reserve(hold,s,enemy,False,guess,[],None)
    assert 'Minions' in tip.reason and tip.action=='wait' and not tip.voice
    assert reserve(hold,s,enemy,True,guess,[],None)==hold
    assert window.update(t,replace(s,elapsed=39)) is None
    assert window.update(t,replace(s,deck={})) is None
    s.hand[3]=Card()
    assert window.update(t,s) is None
    t.me.play('bandit',6.)
    assert window.update(t,state()) is None

