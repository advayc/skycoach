"""Measure agreement with published answers on an old, small screenshot set.

The label author sometimes recommends saving for a future card. Treat those
as written. We score the action only, without grading a placement or claiming
that any particular decision is optimal. HUD examples were used in development.
"""
from pathlib import Path
import json

from app import ROOT
from app.catalog import CARDS, DEFAULT
from app.engine import Models, Session

SOURCE=ROOT/'.cache/hud'

def norm(text):
    return (text or '').strip().lower().replace('.','').replace(' ','-')

def grade(src=SOURCE):
    models=Models()
    models.warmup()
    details=[]
    for f in sorted((src/'labels').glob('*.json'),key=lambda x:int(x.stem)):
        example=json.loads(f.read_text())
        decision=example.get('decision') or {}
        perception=example.get('perception') or {}
        primary=norm((decision.get('primary') or {}).get('card'))
        alternatives=[norm(a.get('card')) for a in decision.get('alternatives') or []
                      if a.get('validity') in ('acceptable','optimal')]
        accepted=set([primary,*alternatives])-{''}
        data=(src/'screenshots'/f.with_suffix('.png').name).read_bytes()
        r=Session(models,DEFAULT).jpeg(data,0.)
        action=r.get('advice') or {}
        predicted=(action.get('key') or 'wait') if r['active'] else ''
        row=dict(id=int(f.stem),primary=primary,acceptable=sorted(accepted),observed=predicted,
                 matched=bool(accepted and predicted in accepted),active=r['active'],
                 label_elixir=perception.get('elixir'),read_elixir=r.get('elixir'),
                 label_cost=CARDS.get(primary,{}).get('cost'),
                 hand=[c['key'] for c in r.get('hand',[])[:4]],threats=[u['key'] for u in r.get('actors',[]) if u['enemy']],
                 note=r.get('reason') or action.get('reason'),position=action.get('where'))
        print(row['id'],row['observed'] or '—','/'.join(row['acceptable']),row['matched'],row['threats'],flush=True)
        details.append(row)
    tasks=[r for r in details if r['primary']]
    off=[r for r in details if not r['primary']]
    if not tasks:raise ValueError('Missing labels. Run the dataset setup first.')
    count=len(tasks)
    positives=sum(r['matched'] for r in tasks)
    summary=dict(screens=count,primary=sum(r['observed']==r['primary'] for r in tasks),accepted=positives,
        active=sum(r['active'] for r in tasks),wait=sum('wait' in r['acceptable'] for r in tasks),
        unaffordable=sum((r['label_cost'] or 0)>r['label_elixir'] for r in tasks),negative=len(off),
        negative_suppressed=sum(not r['active'] for r in off),
        scope='houseworthe/claude-royale eval. Development only. Single frames, no history. Primary or named acceptable/optimal alternative. Card choice only, no placement score.')
    return dict(summary=summary,frames=details)

if __name__=='__main__':
    data=grade()
    print(data['summary'])
    (ROOT/'reports/strategy.json').write_text(json.dumps(data,indent=1)+'\n')
