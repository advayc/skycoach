"""Calibrated statistical context for partial decks, independent of the action head."""
from functools import lru_cache
import numpy as np
from . import DATA,MODEL
from .catalog import read
from .runtime import session

class Anticipation:
    def __init__(self):
        self.net=session(MODEL/'anticipation.onnx',1)
        self.keys=read(MODEL/'anticipation.json')
        self.idx={k:i for i,k in enumerate(self.keys)}
        with np.load(DATA/'transitions.npz') as z:
            assert z['keys'].tolist()==self.keys
            self.replies=z['replies']
            self.opportunities=z['opportunities']

    @lru_cache(maxsize=512)
    def forecast(self,observed:tuple[str,...]):
        if not 1<=len(observed)<8:return []
        if 'barbarian-king' in observed:return []
        x=np.zeros((1,len(self.keys)),np.float32)
        for k in observed:
            if k in self.idx:x[0,self.idx[k]]=1.
        pred=self.net.run(None,{'observed':x})[0][0]
        p=1/(1+np.exp(-np.clip(pred,-30,30)))
        hidden=np.nonzero((p>=.25)&(x[0]==0))[0]
        hidden=sorted(hidden,key=lambda i:-p[i])
        return [dict(key=self.keys[i],probability=round(float(p[i]),3)) for i in hidden[:min(3,8-len(observed))] if i]

    def association(self,enemy,play):
        if not (play and enemy and play in self.idx and enemy in self.idx):return None
        a,b=self.idx[enemy],self.idx[play]
        total=int(self.opportunities[a,b]); n=int(self.replies[a,b])
        if total<200 or n<20:return None
        return dict(enemy=enemy,play=play,after=n,opportunities=total,rate=round(n/total,4))
