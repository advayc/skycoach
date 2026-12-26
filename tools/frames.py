"""Read label files without executing dataset code or pickle caches. Use whole match splits."""
import json,re
from pathlib import Path

from app.detector import Box,IGNORE,TOWERS

KATA=Path('.cache/kat')
HOLDOUT=('OYASSU_20210528_episodes/2','WTY_20240306','WTY_20240227_miners','WTY_20240308/3','WTY_20240412/dagger1_cannoneer0_4')
DEV=('OYASSU_20210528_episodes/5','WTY_20240304','WTY_20240308/1')
def paths(split):
    for f in sorted(KATA.rglob("*.json")):
        name=str(f.relative_to(KATA))
        subset='test' if name.startswith(HOLDOUT) else 'dev' if name.startswith(DEV) else 'train'
        if subset==split and f.with_suffix('.jpg').exists():yield f
def labels(f):
    d=json.loads(f.read_text())
    for box in d['shapes']:
        m=re.fullmatch(r'([a-z0-9-]+?)([01])(?:_.*)?',box['label'])
        if not m: continue
        name,team=m.groups()
        if name in TOWERS or name in IGNORE or name in {'bar','text','emote','selected'} or 'bar-' in name or name.endswith('-bar'):continue
        x0,y0=box['points'][0]
        x1,y1=box['points'][1]
        if abs(x1-x0)<3 or abs(y1-y0)<3:continue
        yield Box(name,1.,(x0+x1)/2,(y0+y1)/2,abs(x1-x0),abs(y1-y0)),int(team)
def iou(a,b):
    x1,y1,x2,y2=a.bounds
    X1,Y1,X2,Y2=b.bounds
    area=max(0,min(x2,X2)-max(x1,X1))*max(0,min(y2,Y2)-max(y1,Y1))
    return area/(a.w*a.h+b.w*b.h-area+1e-8)
