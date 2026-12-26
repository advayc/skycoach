"""Test deck coverage using unedited, public replay videos and their deck sidecars.

The sidecars come from the corpus' own deck reader. They are silver labels and
cannot tell us whether a specific *slot* or card form was correct. The selection
algorithm sees only the manifest. It favors rare cards, not easy frames.
"""
from __future__ import annotations
import argparse, json, subprocess, random, shutil
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from tools.phone_video import TARGET, INDICES, CACHE, download, SHA
from app import ROOT
from app.catalog import CARDS, DEFAULT
from app.hud import Hud,portrait
from app.state import Cycle

POOL=ROOT/'.cache/coverage'
SEED=214748
N=64

def decks(row):
    return tuple([k.replace('_','-') for k in row['decks']['player'+str(s)] if k] for s in (0,1))

def select():
    manifest=CACHE/'alpha.jsonl'
    download(manifest,'manifest.jsonl')
    rows=list(map(json.loads,manifest.read_text().splitlines()))
    pool={}
    for i,r in enumerate(rows):
        if i in INDICES or r['speed_multiplier']!=4 or not r['has_deck_png']:continue
        sides=decks(r)
        if not all(len(s)==8 and len(set(s))==8 and set(s)<=set(CARDS) for s in sides):continue
        pool[i]=set(sides[0])|set(sides[1])
    order=list(pool)
    random.Random(SEED).shuffle(order)
    freq=Counter(k for i in pool for k in pool[i])
    remaining=set(freq)
    chosen=[]
    while remaining:
        def score(i):
            overlap=sorted(pool[i]&remaining)
            return len(overlap)+sum(3/(1+freq[k])**.5 for k in overlap)
        best=max(order,key=score)
        if not pool[best]&remaining:raise RuntimeError(remaining)
        chosen.append(best)
        remaining-=pool[best]
        order.remove(best)
    # Test diverse ordinary matchups in addition to the coverage-driven sample.
    selected=dict(coverage=chosen, random=order[:6])
    excluded=set(chosen)|set(order[:6])|set(INDICES)
    focus=set(DEFAULT['cards'])
    train=sorted([i for i in order if i not in excluded],key=lambda i:-max(len(set(d)&focus) for d in decks(rows[i])))
    selected['development']=train[:5]+[i for i in order[-6:] if i not in train[:5]]
    return rows,selected

def fetch(row,idx):
    POOL.mkdir(parents=True,exist_ok=True)
    dest=POOL/str(idx)
    files=sorted(dest.glob('*.jpg'))
    if len(files)==N:return
    stem='replays/'+row['shard']+'/'+row['stem']
    meta=POOL/f'{idx}.json'
    download(meta,stem+'.json')
    data=json.loads(meta.read_text())
    path=POOL/f'{idx}.mp4'
    download(path,stem+'.mp4')
    probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,duration','-of','json',str(path)])
    stream=json.loads(probe)['streams'][0]
    start=max(8.,float(data.get('speed_change_at_s') or 0)+.6)
    end=min(float(stream['duration']),float(data.get('battle_end_s') or 999))-1.
    if end<start+6. or abs(stream['width']/stream['height']-.45)>.02:
        raise ValueError((idx,start,end,stream))
    dest.mkdir(exist_ok=True)
    fps=N/(end-start)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-threads','2','-ss',str(start),'-i',str(path),
        '-map','0:v:0','-an','-vf',f'fps={fps:.8f},scale=540:1200:flags=lanczos',
        '-filter_threads','1','-threads','1','-frames:v',str(N),'-q:v','2',str(dest/'%03d.jpg')],check=True)
    if len(list(dest.glob('*.jpg')))!=N:raise RuntimeError('Incomplete sample: '+str(idx))
    (dest/'at.json').write_text(json.dumps(dict(start=start,end=end,frames=N,source=stem)))
    # Keep only sampled footage and metadata in this research cache.
    path.unlink()

def grade(reader,row,idx):
    cycles=[Cycle(),Cycle()]
    counts=[Counter(),Counter()]
    scans=0
    for j,path in enumerate(sorted((POOL/str(idx)).glob('*.jpg'))):
        view,_=portrait(cv2.imread(str(path)))
        hdr=reader.read(view)
        if not hdr.valid or not hdr.tv:continue
        scans+=1
        for i,(hand,elixir) in enumerate([(hdr.hand,hdr.elixir),(hdr.enemy_hand,hdr.enemy_elixir)]):
            if not hand:continue
            cycles[i].update(hand,elixir,j)
            counts[i].update(c.key for c in hand[:4] if c.key and c.score>.5)
    out=[]
    for i,cards in enumerate(decks(row)):
        got=list(cycles[i].shown)
        hits=sorted(set(got)&set(cards))
        out.append(dict(match=idx,side=i,expected=cards,seen=got,hits=len(hits),
                        missing=sorted(set(cards)-set(hits)),wrong=sorted(set(got)-set(hits)),
                        likely=sum(counts[i][k] for k in cards),slots=counts[i].total(),frames=scans))
    return out

def report(rows,subset):
    reader=Hud()
    res=[]
    for i in subset:
        if len(list((POOL/str(i)).glob('*.jpg')))!=N:raise ValueError(str(i)+' is missing')
        res.extend(grade(reader,rows[i],i))
        print(i,[s['hits'] for s in res[-2:]],flush=True)
    truth={k for r in res for k in r['expected']}
    identified={k for r in res for k in r['expected'] if k in r['seen']}
    overall=dict(videos=len(subset),frames=N*len(subset),sides=len(res),slots=sum(r['slots'] for r in res),
        in_deck=sum(r['likely'] for r in res),matched=sum(r['hits'] for r in res),expected=8*len(res),
        exact=sum(r['hits']==8 for r in res),unique=len(truth),recovered=len(identified),unknown=sorted(truth-identified))
    return dict(summary=overall,sides=res)

def main(args):
    rows,sets=select()
    print(sets,flush=True)
    if args.fetch:
        for key in args.parts:
            for i in sets[key]:
                try:fetch(rows[i],i)
                except Exception as e:print(i,repr(e),flush=True);continue
                print('Cached',key,i,flush=True)
    if args.score:
        for key in args.parts:
            report_data=report(rows,sets[key])
            print(key,report_data['summary'],flush=True)
            path=ROOT/'reports'/('decks-'+key+'.json')
            path.write_text(json.dumps(dict(sha=SHA,seed=SEED,**report_data),indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--score',action='store_true')
    p.add_argument('--parts',nargs='+',default=['development','coverage','random'])
    main(p.parse_args())
