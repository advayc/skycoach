"""Build causal human responses to observed enemy cards from grouped replay logs.

One training row per enemy deployment. The candidates are the known eight
cards in the responding player's deck, independent of their current hand.
A response means the next friendly deployment strictly after the trigger and
no more than 80 ticks (four seconds) later. The response itself, actual outcome,
hidden enemy cards, and any further plays are never included in the features.
"""
from __future__ import annotations
import numpy as np
from tools.replay_data import STORAGE,KEYS

OURS=6
THEIRS=4
SIZE=THEIRS+OURS
END=SIZE+8

def pairs(z,foe):
    p=z['plays']
    matches=np.repeat(np.arange(len(z['group']),dtype=np.int32),np.diff(z['offsets']))
    # Separate match clocks before searching, including exact tick ties.
    time=(matches.astype(np.int64)<<16)+p[:,0]
    assert np.all(np.diff(time)>=0)
    enemy=np.flatnonzero(p[:,1]==foe)
    own=np.flatnonzero(p[:,1]!=foe)
    ix=np.searchsorted(time[own],time[enemy])
    equal=(ix<len(own))&(time[own[ix.clip(0,len(own)-1)]]==time[enemy])
    pos=np.flatnonzero(~equal)
    at=enemy[pos]
    previous=ix[pos]
    m=matches[at]
    clock=time[at]
    def block(indices,j):
        n=indices[j.clip(0,len(indices)-1)]
        valid=(j>=0)&(matches[n]==m[:,None])
        elapsed=np.where(valid,clock[:,None]-time[n],1200)
        assert elapsed.min()>=0
        return np.where(valid,p[n,2],0),np.minimum(1200,elapsed)
    foe_ids,foe_dt=block(enemy,pos[:,None]-np.arange(THEIRS))
    own_ids,own_dt=block(own,previous[:,None]-np.arange(1,OURS+1))
    deck=z['decks'][m,1-foe]
    # Deck order isn't used by the encoder. Sorting also prevents leakage if
    # a log producer happens to serialize the deck in order of first use.
    deck=np.sort(deck,axis=1)
    nxt=own[previous.clip(0,len(own)-1)]
    delay=time[nxt]-clock
    early=(previous<len(own))&(matches[nxt]==m)&(delay>0)&(delay<=80)
    answer=(deck==p[nxt,2,None])
    assert answer[early].sum(1).min()==1
    target=np.where(early,answer.argmax(1),8)
    tokens=np.column_stack([foe_ids,own_ids,deck])
    ages=np.column_stack([p[at,0],foe_dt[:,1:],own_dt])
    assert tokens.shape[1]==END and ages.shape[1]==SIZE
    assert tokens.max()<len(KEYS)
    return dict(x=tokens.astype('uint8'),ages=ages.astype('int16'),y=target.astype('uint8'),group=z['group'][m])
def build():
    dst=STORAGE/'replies'
    dst.mkdir(parents=True,exist_ok=True)
    n=0
    files=sorted(STORAGE.glob('part-*.npz'))
    if len(files)!=32:raise RuntimeError('Run tools.replay_data first.')
    for f in files:
        path=dst/f.name
        if path.is_file():continue
        z=dict(np.load(f))
        parts=[pairs(z,s) for s in (0,1)]
        data={key:np.concatenate([d[key] for d in parts]) for key in parts[0]}
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,**data)
        tmp.replace(path)
        n+=len(data['y'])
        print(f.name,n,round(float(np.mean(data['y']==8)),3),flush=True)
if __name__=='__main__':build()
