"""Collect unobstructed full-tower placement legality from the pinned headless engine."""
from tools.catalog import INSTALL,TABLES,DATA,load
import numpy as np
from crforge_env import VectorBattle
cards=load(DATA/'cards.json')
if __name__=='__main__':
    names=[c['row'] for c in cards.values()]
    keys={v['row']:k for k,v in cards.items()}
    masks={}
    faults=[]
    with VectorBattle(32,3,tables=TABLES,install=INSTALL) as v:
        opponent=names[:8]
        for trial in range(16):
            if len(masks)==len(cards)-1:break
            need=[n for n in names if keys[n] not in masks and n!='Mirror']
            decks=[]
            for i in range(32):
                selected=[need[i%len(need)]]
                selected+=list(n for n in opponent if n not in selected)[:7]
                decks.append(selected)
            v.reset(list(range(trial*32,trial*32+32)),decks,opponent)
            for _ in range(55):
                v.actions[:]=0;v.step()
            if need==['Elixir Collector']:
                # Collector is deliberately kept out of opening hands. Cycle until it appears.
                for _ in range(4):
                    for i in range(32):
                        hand=[str(v.vocabulary[int(n)]) if n>=0 else "" for n in v.observations[i,0][7:11]]
                        if "Elixir Collector" in hand:continue
                        legal=np.where(v.masks[i,0,1:2305])[0]
                        if len(legal): v.actions[i,0]=1+int(legal[0])
                    v.step()
                    for _ in range(34):
                        v.actions[:]=0
                        v.step()
            for i,deck in enumerate(decks):
                # A tower loss expands the allowed region in that lane.
                if np.any(v.observations[i,0,36:48:2]<=0):continue
                for j,n in enumerate(v.observations[i,0][7:11]):
                    if n<0:continue
                    key=keys[str(v.vocabulary[n])]
                    m=v.masks[i,0][1+j*576:1+(j+1)*576]
                    if m.any() and key!='mirror' and key not in masks:
                        shape=m.copy().reshape(32,18).astype(bool)
                        masks[key]=shape
            print(len(masks),flush=True)
        missing=[k for k in cards if k not in masks]
        print(missing)
        for name in missing:
            if name=='mirror':continue
            raise ValueError(name)
        np.savez_compressed(DATA/'placements.npz',**masks)
        for k in ['pekka','cannon','zap','the-log','barbarian-barrel','royal-delivery','miner','fireball','goblin-barrel','goblin-drill']:
            print(k,masks[k].sum(),np.where(masks[k].any(1))[0][[0,-1]])
