"""Score field presence from actual JPEG input, including HUD and state gating.

The engine receives only elapsed media time and the source pixels. Sidecar
decks are never input. Missing or rejected frames count as misses. The
reference omits unclear troops, so this is recall at selected frames only.
"""
import argparse,json
from collections import Counter
from app import ROOT
from app.engine import Session,Models
from app.detector import Detector
from app.evidence import owns
from tools.coverage import POOL,N,select,decks
from tools.compare_modern import truth
from tools.field_labels import FRAMES

def collect(models,subset,refs,rows,tag):
    samples=[]
    observed=compatible=available=actions=violations=unseen=0
    for idx in subset:
        path=POOL/str(idx)
        meta=json.loads((path/'at.json').read_text())
        dt=(meta['end']-meta['start'])/N
        labels=decks(rows[idx])
        reader=Session(models,None)
        files=sorted(path.glob('*.jpg'))
        if len(files)!=N:raise ValueError('Need all samples for '+str(idx))
        for j,f in enumerate(files,1):
            row=reader.jpeg(f.read_bytes(),dt*(j-.5))
            detections=set()
            if row['active']:
                available+=1
                s=reader.last_state
                unseen+=sum(u.key is None and u.age==0 for u in s.units)
                detections={(int(u.enemy),u.key) for u in s.units if u.key and u.kind!='spell' and u.age==0.}
                observed+=len(detections)
                compatible+=sum(owns(labels[side],key) for side,key in detections)
                call=row['advice']
                if call['action']=='play':
                    actions+=1
                    if (call['key']!=row['hand'][call['slot']-1]['key'] or not call['cost']<=row['elixir']):violations+=1
            if j not in FRAMES:continue
            want=refs[(str(idx),j)]
            samples.append(dict(match=idx,frame=j,active=row['active'],reference=sorted(want),predicted=sorted(detections),
                            both=len(detections&want),type_only=sum(k in {q for _,q in detections} for _,k in want)))
        print(tag,idx,sum(x['both'] for x in samples),'/',sum(len(x['reference']) for x in samples),flush=True)
    summary=dict(method=tag,backend=models.backend,threshold=models.arena.threshold,
      adapted=models.arena.adapted in models.arena.detectors,passes=len(models.arena.detectors),replays=len(subset),frames=len(subset)*N,active=available,
      play_frames=actions,hand_cost_conflicts=violations,annotated=len(samples),strong=sum(len(x['reference']) for x in samples),
      correct=sum(x['both'] for x in samples),correct_type=sum(x['type_only'] for x in samples),
      detections=observed,roster_possible=compatible,unknown=unseen)
    print(summary,flush=True)
    return dict(summary=summary,examples=samples)

def main(dev=False):
    rows,parts=select()
    refs=truth('dev' if dev else 'test')
    subset=parts['development'] if dev else parts['coverage']+parts['random']
    assert len(refs)==len(subset)*3
    models=Models()
    models.warmup()
    secondary=models.arena.second
    if not secondary:
        raise RuntimeError('Core ML dual detector needed for this comparison')
    models.arena.second=None
    data={'single':collect(models,subset,refs,rows,'single')}
    models.arena.second=secondary
    data['coach']=collect(models,subset,refs,rows,'coach')
    target='modern-dev' if dev else 'modern'
    (ROOT/'reports'/f'{target}.json').write_text(json.dumps(data,indent=1)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true')
    main(**vars(ap.parse_args()))
