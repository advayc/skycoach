"""Measure how much visual approximations change Plan C's output on the same turns."""
import argparse,json,math
from collections import Counter,defaultdict
import numpy as np
from app.features import encode
from app.catalog import CARDS,ROWS,DECKS
from app.policy import Policy,initial
from app import ROOT
from tools.simulate import (Match,Seat,VectorBattle,LadderConfig,INSTALL,TABLES,load_static,
                            setup,act)
from tools.visible_sim import picture

def variants(seat):
    teacher=seat.obs
    simple=encode(picture(seat))
    def patch(*keys):
        return {k:teacher[k] if k in keys else v for k,v in simple.items() if k!="ent_combat"}
    ready=['ab_id','ab_num','ab_ext','card_mask']
    entities=['ent_id','ent_num','ent_ext']
    return {'teacher':teacher, 'simple':simple,'input':patch('card_mask','hand_num','hand_ext','pend_id','pend_num'),
            'ability':patch(*ready),'units':patch(*entities),
            'both':patch(*ready,*entities),
            'head':patch(*ready,'hand_num','hand_id','hand_ext','hand_form','deck_id','deck_form','pend_id','pend_num'),
            'opponent':patch('opp_num','opp_id','opp_form','opp_ext','scal')}

def run(seed,home,other,limit):
    net=Policy(threads=1);opp=Policy(ROOT/'.cache/kplan',threads=1)
    observations=[]
    with VectorBattle(1,1,install=INSTALL,tables=TABLES,config=LadderConfig(decision_ticks=5,level=11,tower_level=11)) as v:
        st=load_static(v)
        m=Match(seed,home,other,0,13,'kylmaro','timed')
        a=Seat(st,m); b=Seat(st,m,True)
        v.reset([m.seed],*[x for z in zip(setup(m.home,m.level),setup(m.away,m.level)) for x in z])
        states=None
        for tick in range(limit):
            v.actions[:]=0
            a.prepare(v,0)
            diff=variants(a)
            if states is None:states=initial(len(diff))
            decision=net.decide(list(diff.values()),states)
            states=decision.history
            sel=a.pick(decision,0)
            pos=None
            if 1<=sel<=4:pos=net.positions(decision,[sel],[0])[0]
            sim_action=a.resolve(sel,pos)
            v.actions[0,a.p]=sim_action
            if tick>=18:
                scores=decision.scores
                interesting=sel>0 and sel<=4
                observations.append((scores,interesting,sel))
                if interesting or (sel==0 and 1-scores[1,0]>.55):
                    names=[ROWS.get(k) for k in a.hand]
                    def top(prob):
                        act=int(np.argmax(prob[1:]))+1
                        return names[act-1] if act<=4 else 'ability'
                    print(tick,round(10*a.obs['scal'][0],1),sel,top(scores[0]),top(scores[1]),np.round(1-scores[:,0],2),flush=True)
            act(v,[(0,b)],opp)
            v.step()
            if v.dones[0]:break
    probs=np.stack([x[0] for x in observations])
    acts=np.array([x[1] for x in observations])
    summary={}
    for j,name in enumerate(diff):
        dist=np.abs(probs[:,j]-probs[:,0]).sum(-1)*.5
        change=np.argmax(probs[:,j,1:],-1)==np.argmax(probs[:,0,1:],-1)
        summary[name]=dict(turns=int(len(probs)),mean=float(dist.mean().round(4)),
            action_rate=float((1-probs[:,j,0]).mean().round(4)),plays=int(acts.sum()),agreement=int(change[acts].sum()),
            play_dist=float(dist[acts].mean().round(4)), false_spikes=int(((1-probs[:,j,0]>.4)&(probs[:,0,0]>.98)).sum()))
    print(json.dumps(summary,indent=1))
    (ROOT/'.cache'/f'diagnosis-{seed}.json').write_text(json.dumps(summary,indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=100701)
    p.add_argument('--home',type=int,default=0)
    p.add_argument('--other',type=int,default=16)
    p.add_argument('--limit',type=int,default=1100)
    run(**vars(p.parse_args()))
