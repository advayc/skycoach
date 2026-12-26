"""Build next-card examples indexed by the predicted player's most recent play.

There is one example after each same-side card event except the final one.
History uses no future membership. Hidden deck contents never enter the tensors.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from tools.replay_data import STORAGE,KEYS
ME=12
OTHER=4
SEEN=8
COLS=ME+OTHER+SEEN
def examples(z,side):
    p=z['plays']
    match=np.repeat(np.arange(len(z['group'])),np.diff(z['offsets']))
    ix=np.flatnonzero(p[:,1]==side)
    other=np.flatnonzero(p[:,1]!=side)
    mid=match[ix]
    keep=np.flatnonzero(mid[:-1]==mid[1:])
    at=ix[keep]
    times=p[at,0].astype('int32')
    targets=ix[keep+1]
    y=p[targets,2]
    dt=p[targets,0]-times
    def context(where,indices):
        rows=where[np.maximum(indices,0)]
        valid=(indices>=0)&(match[rows]==match[at,None])
        cards=p[rows,2]*valid
        delay=np.where(valid,times[:,None]-p[rows,0],1200)
        return cards,delay
    self_hist,self_wait=context(ix,keep[:,None]-np.arange(ME))
    other_hist,other_wait=context(other,np.searchsorted(other,at)[:,None]-np.arange(1,OTHER+1))
    # The first-occurrence table lets a vectorized query exclude cards whose
    # first play is later than the conditioning event. Drop unused cards too.
    first=np.full((len(z['group']),len(KEYS)),len(p),dtype=np.int32)
    np.minimum.at(first,(mid,p[ix,2]),ix)
    order=first.argsort(axis=1)[:,:SEEN]
    observed=order[match[at]]
    index=np.take_along_axis(first,order,axis=1)[match[at]]
    seen=observed*(index<=at[:,None])
    tokens=np.column_stack((self_hist,other_hist,seen)).astype('uint8')
    ages=np.column_stack((times,self_wait[:,1],other_wait[:,0])).astype('int16')
    assert (tokens[:,0]==p[at,2]).all()
    assert (tokens.max()<len(KEYS)) and (dt>=0).all()
    assert (tokens[:,ME+OTHER:]>0).sum(1).min()>=1
    return dict(x=tokens,ages=ages,y=y.astype('uint8'),group=z['group'][match[at]],time=dt.astype('int16'))
def build():
    dst=STORAGE/'turns'
    dst.mkdir(exist_ok=True)
    n=0
    for f in sorted(STORAGE.glob('part-*.npz')):
        path=dst/f.name
        if path.exists():continue
        z=dict(np.load(f))
        pairs=[examples(z,s) for s in (0,1)]
        table={k:np.concatenate([s[k] for s in pairs]) for k in pairs[0]}
        n+=len(table['y'])
        np.savez(path,**table)
        print(f.stem,n,flush=True)
if __name__=='__main__':build()
