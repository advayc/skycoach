"""One independent tracking session per video or mirrored window."""
from __future__ import annotations
from time import perf_counter
import math
import cv2
import numpy as np

from .advice import AREA,hit,near_target,potential_ability,sealed,threat
from .tactics import Tactical, lethal
from .features import placements
from .turns import NextPlay, TurnWindow
from .replies import ReplyRanker, ReplyWindow, reserve
from .anticipation import Anticipation
from .arena import Arena,project,W,H
from .detector import Box
from .crops import crop
from .catalog import DEFAULT,CARDS,label
from .hud import Hud,portrait,centers
from .state import Tracker
from .policy import Policy,features,initial

class Models:
    def __init__(self):
        self.hud=Hud()
        self.arena=Arena(self.hud.digits)
        self.policy=Policy(threads=2)
        self.stats=Anticipation()
        self.turns=NextPlay()
        self.replies=ReplyRanker()

    @property
    def backend(self):return self.arena.net.backend
    def warmup(self):
        blank=np.zeros((H,W,3),np.uint8)
        self.arena.detect(blank,blank)
        # A blank arena has no detections, so explicitly prime all three crop
        # readers. Keep this state apart from every subsequent user session.
        center=Box('knight',1.,W/2,H/2,40,54)
        self.arena.team(blank,[center])
        self.arena.body.classify([crop(blank,center)])
        self.arena.vitals(blank,[center])
        self.hud.read(np.zeros((960,540,3),np.uint8))
        self.stats.forecast(('pekka','battle-ram'))
        self.turns.net.run(None,{'ids':np.zeros((1,24),np.int64),'ages':np.zeros((1,3),np.float32)})
        self.replies.net.run(None,{'ids':np.zeros((1,18),np.int64),'ages':np.zeros((1,10),np.float32)})
        first=features(6)
        first['ent_num'][:,0]=1.
        first['card_mask'][:2]=True
        first['hand_id'][0]=CARDS['knight']['policy']
        scores=self.policy.decide([first],initial())
        self.policy.positions(scores,[1])

def duration(t):return round((perf_counter()-t)*1000,2)

class Session:
    def __init__(self,models:Models,deck=DEFAULT):
        self.models=models
        self.deck=deck
        self.reset()
    def reset(self):
        self.tracker=Tracker(self.deck)
        self.advisor=Tactical(self.models.policy,self.models.stats)
        self.turns=TurnWindow(self.models.turns)
        self.replies=ReplyWindow(self.models.replies)
        self.last_frame=-100.
        self.last_scan=-100.
        self.last_learn=-100.
        self.held=None
        self.held_at=-100.
        self.cue_elixir=0.
        self.tv=None
        self.missing=0
        self.last_state=None
        self.last_advice=None
        self.started=0.
        self.last_read_time=None
        self.reset_count=0
        self.changed=False

    def invalid(self,t,message,elapsed,phase='search'):
        self.missing+=1
        self.held=None
        self.last_advice=None
        self.last_state=None
        if self.missing>5 and self.tracker.last_time is not None and t-self.tracker.last_time>2.:
            self.reset()
        return dict(active=False,reason=message,phase=phase,t=round(t,3),ms=duration(elapsed))

    def applicable(self,s,call):
        """Recheck retained cues against the latest pixels, even between policy steps."""
        if not call.key or call.cost is None or s.elixir<call.cost:return False
        if call.action=='ability':
            if self.held is call and int(s.elixir)<int(self.cue_elixir):return False
            if self.advisor.clock-self.advisor.ready.used.get(call.key,-600)<=13.:return False
            return any(not u.enemy and u.key==call.key and u.age<=.21 and u.score>=.48 for u in s.units)
        if not 1<=call.slot<=4:return False
        card=s.hand[call.slot-1]
        if card.key!=call.key or card.score<.5 or s.cost(card.key)!=call.cost:return False
        mask=placements(card.key,s)
        if mask is None or call.cell is None or not mask.flat[call.cell]:return False
        key=s.last if card.key=='mirror' else card.key
        if call.origin=='finish':
            goal=lethal(s,key)
            return bool(goal and goal[:2]==(call.x,call.y))
        if key in AREA:
            return any(u.enemy and u.key and u.age<.3 and hit(key,u) and near_target(key,call.cell,u)
                       for u in s.units)
        if key in ('clone','rage'):
            return any(not u.enemy and u.age<.3 and near_target(key,call.cell,u) for u in s.units)
        return True

    def decide(self,s,t):
        if self.tracker.last_play:
            self.held=None
            self.changed=True
            self.advisor.hazard=0.
        if self.held:
            c=self.held
            if t-self.held_at>1.18 or not self.applicable(s,c):
                self.held=None
        if t-self.last_learn>=.22 or self.last_advice is None:
            self.last_learn=t
            proposed=self.advisor.choose(s,t,self.changed)
            self.changed=False
            if proposed.action in ('play','ability') and self.applicable(s,proposed):
                urgent=proposed.origin=='finish' or (proposed.urgency=='defend' and self.held and self.held.urgency!='defend')
                if not self.held or urgent or t-self.held_at>.75:
                    self.held=proposed
                    self.cue_elixir=s.elixir if proposed.action=='ability' else 0.
                    self.held_at=t
            self.last_advice=proposed
        if self.held:
            return self.held
        if self.last_advice and self.last_advice.action!='wait':return sealed(s)
        return self.last_advice or sealed(s)

    def process(self,frame,t):
        start=perf_counter()
        if not math.isfinite(t) or t<0:raise ValueError('Invalid timestamp.')
        if t<self.last_frame-.01 or t-self.last_frame>2.2:self.reset()
        self.last_frame=t
        view,(left,top,width,height)=portrait(frame)
        read=self.models.hud.read(view,self.tv)
        hud_ms=duration(start)
        if not read.valid:
            return self.invalid(t,'Show the full battle, including the clock and hand.',start)
        if self.tv is not None and self.tv!=read.tv:
            self.reset()
            self.last_frame=t
        self.tv=read.tv
        if read.seconds is not None:
            prev=self.tracker.last_elapsed
            since=t-self.tracker.last_real_clock
            jump=max(7.,min(11.,since*4.+1.1)) if read.tv else 7.
            # During the last ten seconds the regular timer can flash with a
            # red background that resembles the overtime clock. If only one
            # phase is continuous with this session, use that phase.
            if prev is not None and read.seconds<=120:
                regulation=180-read.seconds
                extra=300-read.seconds
                if -2<=regulation-prev<=jump:read.overtime=False
                elif -2<=extra-prev<=jump:read.overtime=True
            current=(300 if read.overtime else 180)-read.seconds
            if prev is not None and (current<prev-2 or current>prev+jump):
                self.reset_count+=1
                if self.reset_count>=2:
                    self.reset()
                    self.tv=read.tv
                    self.last_frame=t
                else:return self.invalid(t,'Checking the match clock…',start)
            else:self.reset_count=0
        when=perf_counter()
        scan=t-self.last_scan>.65
        known=(self.tracker.me.shown,self.tracker.foe.shown if read.tv else ())
        field=self.models.arena.read(view,read,scan=scan,known=known)
        if scan:self.last_scan=t
        field_ms=duration(when)
        when=perf_counter()
        s=self.tracker.update(read,field,t)
        if s is None or read.seconds==0 or read.elixir is None or field.anchor_count<3:
            return self.invalid(t,'Checking towers, time and elixir…',start,phase='calibrating')
        self.missing=0
        self.last_state=s
        call=self.decide(s,t)
        target,danger,supported=threat(s)
        forecast=self.models.stats.forecast(tuple(sorted(s.foe_seen)))
        predicted=self.turns.update(self.tracker,s.elapsed)
        reply=self.replies.update(self.tracker,s)
        call=reserve(call,s,target,supported,reply,predicted,self.models.stats)
        ability=None
        if call.action!='ability' and call.origin!='ability' and s.ability:
            ability=potential_ability(s)
        suggestion=call.as_dict()
        association=None
        if call.action=='play' and call.focus and call.focus in self.tracker.foe.last and t-self.tracker.foe.last[call.focus]<5:
            association=self.models.stats.association(call.focus,call.key)
        h,w=frame.shape[:2]
        view_box=[left/w,top/h,width/w,height/h]
        a,b,c,d=field.bounds
        def norm(px,py):return [round((left+(a+(c-a)*px/W)*width/540)/w,5),
                                round((top+(b+(d-b)*py/H)*height/len(view))/h,5)]
        point=norm(*project(call.x,call.y)) if call.x is not None else None
        hand_boxes=[
            [round((left+(cx-cw/2)*width/540)/w,5),round((top+(cy-ch/2)*height/len(view))/h,5),
             round(cw*width/(540*w),5),round(ch*height/(len(view)*h),5)]
            for cx,cy,cw,ch in centers(read.tv,read.bar)
        ]
        markers=[]
        for u in s.units:
            if u.age>.35:continue
            markers.append({**u.as_dict(),'point':norm(*project(u.x,u.y))})
        limited=[]
        if not all(c.key for c in s.hand[:4]):limited.append('Partial hand')
        if any(u.key is None for u in s.units):limited.append('Unidentified troop')
        if any(c.key and CARDS[c.key]['policy']==1 for c in s.hand):limited.append('Untrained card')
        if not s.deck:limited.append('Detecting deck')
        policy_ms=duration(when)
        return dict(active=True, t=round(t,3),tv=read.tv,clock=s.elapsed_text,seconds=round(s.elapsed,2),
            elixir=round(s.elixir,2),phase=s.phase,hand=[c.as_dict() for c in s.hand],
            deck=s.deck,inferred=s.inferred,enemy_deck=s.foe_seen,enemy_elixir=read.enemy_elixir if read.tv else None,
            sightings=s.foe_history[-4:],forecast=forecast,next_play=predicted,reply=reply,towers=[round(n,3) for n in s.towers],hp=s.readings,
            advice=suggestion,ability=ability,point=point,frame=view_box,hand_boxes=hand_boxes,actors=markers,danger=round(danger,2),
            last_play=self.tracker.last_play,limitations=limited,association=association,
            parts=dict(hud=hud_ms,field=field_ms,decision=policy_ms),ms=duration(start))

    def jpeg(self,data,t):
        start=perf_counter()
        frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if frame is None or max(frame.shape)>4096:raise ValueError('Unsupported frame.')
        ms=duration(start)
        row=self.process(frame,t)
        row['decode_ms']=ms
        row['ms']=duration(start)
        return row
