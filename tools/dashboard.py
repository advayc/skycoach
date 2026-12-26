"""Condense reproducible per-match records for the local Benchmarks screen."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from app import ROOT
from app.catalog import read,CARDS,DECKS
REPORTS=ROOT/'reports'
SERIES=('coach-13','coach-mixed','public-state','ablation-13','coach-control','coach-final','coach-final-mixed')

def paired(before,after):
    """Only compare complete paired games. Resample by matchup, keeping seats together."""
    def index(rows):
        out={}
        for r in rows:
            key=tuple(r[k] for k in ('opponent','level','deck','other','seed','seat'))
            if key in out:raise ValueError('Duplicated simulation row')
            out[key]=r
        return out
    a,b=index(before),index(after)
    output=[]
    for opponent in ('scripted','kylmaro'):
        keys=sorted(k for k in a.keys()&b.keys() if k[0]==opponent)
        by_pair=defaultdict(list)
        for k in keys:
            if a[k]['result'] not in ('win','loss','draw') or b[k]['result'] not in ('win','loss','draw'):continue
            by_pair[k[:-1]].append(k)
        matched=[g for g in by_pair.values() if {k[-1] for k in g}=={0,1}]
        if len(matched)!=20:continue
        games=[k for group in matched for k in group]
        diff=lambda k:int(b[k]['result']=='win')-int(a[k]['result']=='win')
        delta=np.array([np.mean([diff(k) for k in pair]) for pair in matched])
        resampled=np.random.default_rng(39581).choice(delta,(20000,len(matched)),replace=True).mean(1)
        ci=np.round(np.percentile(resampled,[2.5,97.5]),4).tolist()
        output.append(dict(opponent=opponent,n=len(games),pairs=len(matched),delta=round(float(delta.mean()),4),ci=ci,
          control=sum(a[k]['result']=='win' for k in games),coach=sum(b[k]['result']=='win' for k in games),
          gained=sum(diff(k)>0 for k in games),lost=sum(diff(k)<0 for k in games)))
    return output

def deck_validation():
    data=[read(REPORTS/f'decks-{key}.json') for key in ['coverage','random']]
    totals={k:sum(t['summary'][k] for t in data) for k in ('videos','frames','sides','slots','in_deck','matched','expected','exact')}
    sets=[{k for t in data for side in t['sides'] for k in side[col]} for col in ('expected','seen')]
    return dict(**totals,unique=len(sets[0]),recovered=len(sets[0]&sets[1]),missing=sorted(set(CARDS)-sets[0]))

def summarize(path):
    modes=defaultdict(list)
    if not path.is_file():return []
    for game in read(path):
        modes[(game['mode'],game['opponent'],game['level'])].append(game)
    results=[]
    for (mode,opp,level),rows in modes.items():
        count=Counter(r['result'] for r in rows)
        by_match=defaultdict(list)
        for r in rows:by_match[(r['seed'],r['other'],r['deck'])].append(r)
        rates=[]
        for pair in by_match.values():
            if len(pair)==2 and {g['seat'] for g in pair}=={0,1}:
                rates.append(np.mean([g['result']=='win' for g in pair]))
        ci=None
        if len(rates)>=5 and 2*len(rates)==len(rows):
            rng=np.random.default_rng(719)
            samples=rng.choice(rates,size=(10000,len(rates))).mean(1)
            ci=np.round(np.percentile(samples,[2.5,97.5]),4).tolist()
        total=lambda key: sum(r.get(key,0) for r in rows)
        results.append(dict(mode=mode,opponent=opp,level=level,n=len(rows),wins=count['win'],
                            losses=count['loss'],draws=count['draw'],faults=count['fault']+count['unfinished'],
                            pairs=len(rates),ci=ci,decisions=total('decisions'),played=total('plays'),
                            blocked=total('closed'),abilities=total('abilities'),illegal=total('illegal'),
                            unmodelled=total('not_modelled'),refused=total('refused'),decks=len({r['deck'] for r in rows})))
    return results

def finished(name):
    """The provenance record of a complete series whose report holds every game, or None."""
    meta,report=REPORTS/(name+'.meta.json'),REPORTS/(name+'.json')
    if not (meta.is_file() and report.is_file()):return None
    m=read(meta)
    games=m.get('games')
    if not m.get('finished') or not games or m.get('complete')!=games or len(read(report))!=games:return None
    return m

def comparable(a,b):
    """Paired series must share every setting except the coaching mode, and the simulator."""
    strip=lambda m:{k:v for k,v in (m.get('settings') or {}).items() if k!='modes'}
    same=lambda field:a.get(field)==b.get(field)
    return strip(a)==strip(b) and all(map(same,('engine','inputs','packages','python','java','machine')))

def build():
    hud=read(REPORTS/'hud.json')
    field=read(REPORTS/'field.json')
    ant=read(REPORTS/'anticipation.json')
    result=dict(hud={k:hud[k] for k in ['tv','hand_crops','player_dev']},
        field=dict(frames=field['frames'],**field['overall']),
        forecast={k:{f:x[f] for f in ['sides','hits','popular_hits']} for k,x in ant['heldout'].items()},
        replays={k:ant[k] for k in ['train','dev','test','events','deck_overlap']},
        counts=dict(cards=len(CARDS),evo=sum(bool(c['cycles']) for c in CARDS.values()),hero=sum(c['hero'] for c in CARDS.values()),
            policy=sum(c['policy']!=1 for c in CARDS.values()),presets=len(DECKS)))
    result['sim']={k:summarize(REPORTS/(k+'.json')) for k in SERIES}
    # A partially written run, or one without a finished provenance record, is never a headline statistic.
    result['provenance']={}
    records={}
    for k in ('coach-control','coach-final','coach-final-mixed'):
        result['sim'][k]=[s for s in result['sim'][k] if s['n']==40 and s['pairs']==20]
        m=finished(k)
        if m:
            records[k]=m
            git=m.get('git') or {}
            result['provenance'][k]=dict(commit=(git.get('commit') or '')[:7],dirty=git.get('dirty'),
                finished=m['finished'],seconds=m.get('seconds'),engine=m.get('engine'),games=m['games'])
        else:result['sim'][k]=[]
    a,b=records.get('coach-control'),records.get('coach-final')
    if a and b and comparable(a,b):
        result['paired']=paired(read(REPORTS/'coach-control.json'),read(REPORTS/'coach-final.json'))
    result['decks']=deck_validation()
    result['vitals']=read(REPORTS/'vitals.json')['test']
    for task in ('turns','replies'):
        if not (REPORTS/f'{task}.json').is_file():continue
        record=read(REPORTS/f'{task}.json')
        result[task]={k:record[k] for k in ('train','dev','test','heldout')}
    if (REPORTS/'modern.json').is_file():
        result['modern']={k:v['summary'] for k,v in read(REPORTS/'modern.json').items()}
    for name in ('latency','video','player','strategy','phone','perspective','king','accelerator'):
        if (REPORTS/(name+'.json')).is_file():
            obj=read(REPORTS/(name+'.json'))
            result[name]=obj.get('summary',obj)
    return result

if __name__=='__main__':
    report=build()
    path=REPORTS/'dashboard.json'
    path.write_text(json.dumps(report,indent=1)+'\n')
    print('Wrote',path,report['counts'])
    for k,rows in report['sim'].items():
        for s in rows:print(k,s['mode'],s['opponent'],s['wins'],'/',s['n'],'blocked',s['blocked'])
