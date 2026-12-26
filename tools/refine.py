"""Choose conservative second-stage classifier thresholds on development matches."""
import json
from collections import Counter
from itertools import product
from pathlib import Path
import cv2
from app.crops import Crops,crop
from app.arena import TOWERS,IGNORE,identity
from app.detector import Detector
from app.team import Team
from tools.frames import paths,labels,iou

def prepare(split):
    net=Detector()
    team=Team()
    body=Crops()
    bag=[]
    for f in paths(split):
        image=cv2.imread(str(f.with_suffix('.jpg')))
        gt=list(labels(f))
        boxes=[b for b in net(image,.075) if b.label not in TOWERS|IGNORE]
        side=team(image,boxes)
        names=body.classify([crop(image,b) for b in boxes])
        choices=[]
        for b,score,(name,c) in zip(boxes,side,names):
            if max(score,1-score)<.62:continue
            overlap=[(iou(a,b),i) for i,(a,s) in enumerate(gt) if s==int(score>.5)]
            valid=[(gt[i][0].label,i) for z,i in sorted(overlap,reverse=True) if z>=.5]
            choices.append((b.label,b.score,name,c,valid))
        bag.append((len(gt),choices))
    return bag

def test(data,cut,agree,override):
    truth=total=correct=0
    for n,boxes in data:
        used=set()
        truth+=n
        for label,score,name,confidence,valid in boxes:
            if score<.28 and (score<cut or label!=name or confidence<agree):continue
            if score<.57 and confidence>override:label=name
            if not identity(label):continue
            total+=1
            j=next((i for k,i in valid if label==k and i not in used),None)
            if j is not None:correct+=1;used.add(j)
    return dict(cut=cut,agree=agree,override=override,labels=truth,preds=total,hits=correct,precision=round(correct/total,5),side_f1=round(2*correct/(total+truth),5))

if __name__=='__main__':
    data=prepare('dev')
    baseline=test(data,.28,.90,1.)
    options=[test(data,*k) for k in product((.08,.12,.16,.20,.24),(.45,.65,.8,.9,.95),(.92,.97,1.))]
    options.sort(key=lambda r:r['side_f1'],reverse=True)
    print('Dev frames',len(data),'baseline',baseline,'best',options[:3])
    print('within 1 point precision',next((r for r in options if r['precision']>=baseline['precision']-.01),baseline))
    Path('reports/refine-dev.json').write_text(json.dumps(dict(baseline=baseline,choices=options),indent=1)+'\n')
