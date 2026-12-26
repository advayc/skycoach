"""Run the same local coaching session headlessly against a folder or movie."""
from pathlib import Path
import argparse,json,time,collections
import cv2
import numpy as np
from app.engine import Models,Session
from app.catalog import DEFAULT

def frames(path,hz):
    if path.is_dir():
        for ix,f in enumerate(sorted(path.glob('*.jpg'))):
            yield ix/hz,f.read_bytes()
    else:
        cap=cv2.VideoCapture(str(path))
        rate=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or rate<=0: raise ValueError('Unreadable recording')
        ix=0
        while cap.grab():
            if ix%max(1,round(rate/hz))==0:
                ok,img=cap.retrieve()
                if ok:
                    h,w=img.shape[:2]
                    if w>h:img=img[:,w//2-round(h*9/32):w//2+round(h*9/32)]
                    yield ix/rate,cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()
            ix+=1
        cap.release()

def review(path,hz,out,limit=None):
    models=Models()
    models.warmup()
    sess=Session(models)
    counts=collections.Counter()
    lat=[]; part=[]; calls=[]; seen=[]; prev=None
    at=-100; prev_card=None
    illegal=0
    with open(out,'w') as file:
        for ix,(t,b) in enumerate(frames(path,hz)):
            if limit and ix>=limit:break
            row=sess.jpeg(b,t)
            file.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            counts['frames']+=1
            if not row['active']:
                counts['inactive']+=1
                continue
            counts['active']+=1
            act=row['advice']
            if act['action']=='play':
                if act['cost']>row['elixir'] or act['key']!=row['hand'][act['slot']-1]['key']:illegal+=1
                if prev_card!=act['key'] or t-at>=3:
                    calls.append((ix,row['clock'],act['key'],act['where'],act['origin'],round(row['elixir'],1)))
                    at=t;prev_card=act['key']
                counts[act['origin']]+=1
            if row['last_play']:seen.append((ix,row['last_play']))
            if ix%100==0:print(ix,row['clock'],row['elixir'],list(row['deck']),list(row['enemy_deck']),act['title'],flush=True)
            part.append(list(row['parts'].values()))
            lat.append(row['ms'])
    print(counts,illegal,'violations')
    print('latency',np.percentile(lat,[50,95,99]),np.percentile(part,[50,95],axis=0)) if lat else None
    print('calls',len(calls),calls[:16]);print('plays',len(seen),seen[:26])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--hz',type=float,default=5.)
    p.add_argument('--out',default='.cache/analysis.jsonl')
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    review(**vars(args))
