"""Create grouped splits and compact, anonymized card sequences, never player identifiers."""
from __future__ import annotations
import hashlib,time
import numpy as np
import pyarrow.parquet as pq
import orjson
from app import ROOT
from app.catalog import CARDS

STORAGE=ROOT/'.cache/il'
KEYS=['',*sorted(CARDS)]
IDS={k:i for i,k in enumerate(KEYS)}
def index(k):
    return IDS.get(k.replace('-ev1','').replace('-hero',''),0)

def parse():
    start=time.monotonic()
    seen=set()
    shards=sorted((STORAGE/'replays').glob('part-*.parquet'))
    assert len(shards)==32
    for ix,shard in enumerate(shards):
        out=STORAGE/(shard.stem+'.npz')
        if out.exists():
            with np.load(out,allow_pickle=False) as old:seen.update(old['digest'].tolist())
            continue
        records=[];plays=[];offsets=[0]; groups=[];decks=[];results=[];events=0;dropped=0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256,columns=['replay_tag','payload_json'],use_threads=False):
            for tag,raw in zip(*[c.to_pylist() for c in batch.columns]):
                key=int.from_bytes(hashlib.blake2b(tag.encode(),digest_size=8).digest(),'big')
                if key in seen:continue
                seen.add(key)
                match=orjson.loads(raw)
                deck=[[index(c['card_key']) for c in match['battle'][s]['players'][0]['deck']] for s in ('team','opponent')]
                if any(len(set(d))!=8 or 0 in d for d in deck):
                    dropped+=1
                    continue
                records.append(key)
                groups.append(key%20)
                decks.append(deck)
                results.append({'victory':1,'defeat':-1,'draw':0}.get(match['battle']['result'],0))
                seq=[]
                for e in match['events']:
                    events+=1
                    if e['kind']!='play_card':continue
                    k=index(e['card_key'])
                    side=int(e['side']=='opponent')
                    if not k or k not in deck[side]:continue
                    pt=e.get('coordinates',{}).get('grid_cell_floor',{}) or {}
                    seq.append((int(e['replay_tick_20hz']),side,k,int(pt.get('x',-1)),int(pt.get('y',-1))))
                seq.sort(key=lambda row:row[0])
                plays.extend(seq)
                offsets.append(len(plays))
        np.savez(out,digest=np.uint64(records),group=np.uint8(groups),decks=np.uint8(decks),results=np.int8(results),
                 plays=np.int16(plays),offsets=np.int32(offsets),events=events,dropped=dropped)
        print(ix,len(seen),events,dropped,round(time.monotonic()-start,1),flush=True)

def compact():
    """Use the order of first actual appearance, keeping unplayed cards as hidden labels."""
    revealed=[];decks=[];groups=[];events=0;dropped=0;used=0;wins=[]
    n=len(KEYS)
    opportunities=np.zeros((n,n),np.int64)
    replies=np.zeros_like(opportunities)
    for path in sorted(STORAGE.glob('part-*.npz')):
        z=dict(np.load(path))
        events+=int(z['events']); dropped+=int(z['dropped']);used+=len(z['plays'])
        o=z['offsets']; p=z['plays']
        starts=[];answer=[]
        for i,d in enumerate(z['decks']):
            match=p[o[i]:o[i+1]]
            for s in [0,1]:
                seq=match[match[:,1]==s]
                other=match[match[:,1]!=s]
                unique=list(dict.fromkeys(seq[:,2].tolist()))
                revealed.append(unique+[0]*(8-len(unique)))
                groups.append(z['group'][i])
                decks.append(d[s])
                wins.append(z['results'][i]*(-1 if s else 1))
                if z['group'][i]<3 or not len(other) or not len(seq):continue
                # Opponent play -> next friendly card within four seconds. This is
                # descriptive timing, not an assertion that a card is the best defense.
                j=np.searchsorted(seq[:,0],other[:,0],side='right')
                valid=j<len(seq)
                ids=j[valid]
                look=other[valid]
                inst=seq[ids]
                early=inst[:,0]-look[:,0]<=80
                starts.append(other[:,2:3].astype('int32')*n+d[s][None])
                answer.append(look[early,2].astype('int32')*n+inst[early,2])
        for pieces,arr in [(starts,opportunities),(answer,replies)]:
            arr+=np.bincount(np.concatenate(pieces).reshape(-1),minlength=n*n).reshape(n,n)
    np.savez(STORAGE/'sequences.npz',first=np.uint8(revealed),decks=np.uint8(decks),group=np.uint8(groups),
             results=np.int8(wins),events=events,used=used,dropped=dropped,
             opportunities=opportunities,replies=replies,keys=np.array(KEYS))
    print('Battles',len(decks)//2,'events',events,'eligible plays',used,'dropped',dropped,flush=True)
if __name__=='__main__':
    parse()
    compact()
