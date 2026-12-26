"""Local recurrent card selection and conditional placement. No simulator imports."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import MODEL
from .runtime import session,softmax

FEATURES = {
    'scal':(15,), 'hand_id':(5,), 'hand_form':(5,), 'hand_num':(5,3),
    'deck_id':(8,), 'deck_form':(8,), 'opp_id':(8,), 'opp_form':(8,),
    'opp_num':(8,3), 'ab_id':(2,), 'ab_num':(2,2), 'pend_id':(2,),
    'pend_num':(2,3), 'last_id':(1,), 'last_num':(2,), 'card_mask':(7,),
    'tstate':(), 'ab_ext':(2,3), 'hand_ext':(5,2), 'opp_ext':(8,2),
    'opp_cycle':(8,5)
}
ENTITY_SIZE = {'ent_id':1, 'ent_num':18, 'ent_ext':11, 'ent_combat':30}

def dtype(key):
    if key=='card_mask': return np.bool_
    if key.endswith('_id') or key=='tstate':return np.int16
    return np.int8 if key.endswith('_form') else np.float32

def features(count):
    shapes = {**FEATURES,**{k:(count,n) for k,n in ENTITY_SIZE.items()}}
    return {k:np.zeros(shape,dtype=dtype(k)) for k,shape in shapes.items()}

def initial(batch=1):
    return np.zeros((2,batch,768),np.float32)

def pack(items):
    """Pad to this batch's actual number of entities, not the simulator's 128."""
    if len(items)==1:
        o=items[0]
        n=max(1,int(np.count_nonzero(o['ent_num'][:,0])))
        values={k:np.asarray(v,dtype=dtype(k))[None] for k,v in o.items() if k in FEATURES}
        for k,m in ENTITY_SIZE.items():
            values[k]=o[k][None,:n].astype(dtype(k),copy=False) if k in o else np.zeros((1,n,m),dtype(k))
        if 'opp_cycle' not in values:values['opp_cycle']=np.zeros((1,8,5),np.float32)
        return values
    b=len(items)
    counts=[max(1,int(np.count_nonzero(o['ent_num'][:,0]))) for o in items]
    out={k:np.stack([o[k] for o in items]).astype(dtype(k),copy=False) if k in items[0] else np.zeros((b,*shape),dtype=dtype(k)) for k,shape in FEATURES.items()}
    for k,m in ENTITY_SIZE.items():
        a=np.zeros((b,max(counts),m),dtype=dtype(k))
        for i,(n,o) in enumerate(zip(counts,items)):
            if k in o:a[i,:n]=o[k][:n]
        out[k]=a
    return out

@dataclass
class Scores:
    scores:np.ndarray
    history:np.ndarray
    memory:np.ndarray
    meta:np.ndarray
    hand:np.ndarray

    def best(self,i=0):
        return int(1+np.argmax(self.scores[i,1:]))
    def chance(self,i=0):
        return float(self.scores[i,1:].sum())

class Policy:
    def __init__(self,prefix:Path=MODEL/'planc',threads:int=2):
        self.action=session(Path(f'{prefix}-action.onnx'),threads)
        self.place=session(Path(f'{prefix}-place.onnx'),threads)

    def decide(self, observations, history):
        o=pack(observations)
        logits,h,c,memory,meta,hand=self.action.run(None,{'h':history[0],'c':history[1],**o})
        # Explicitly zero illegal options even for model exports without a mask head.
        scores=softmax(np.where(o['card_mask'],logits,-np.inf))
        return Scores(scores,np.stack([h,c]),memory,meta,hand)

    def positions(self, r, choices, rows=None):
        if rows is None:rows=slice(None)
        feed=dict(nh=r.history[0,rows], memory=r.memory[rows], meta=r.meta[rows],
                  hand=r.hand[rows], choice=np.asarray(choices,dtype=np.int64))
        return self.place.run(None,feed)[0]

def best_tile(scores,legal):
    allowed=np.asarray(legal).reshape(-1).astype(bool)
    if not allowed.any():return None
    return int(np.argmax(np.where(allowed,scores.reshape(-1),-np.inf)))
