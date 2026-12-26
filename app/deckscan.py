"""Read all eight slots from one player-provided portrait collection screenshot."""
import cv2
import numpy as np
from .catalog import CARDS,split_variant,valid_deck
from .hud import portrait,read_crop

def scan(data,reader):
    if len(data)>2_600_000 or not data.startswith(b'\xff\xd8'):
        raise ValueError('Choose a smaller screenshot in portrait orientation.')
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape[0]<image.shape[1]*1.55:
        raise ValueError('Use an uncropped portrait screenshot of the deck screen.')
    view,_=portrait(image)
    # View width is 540. Search the two rows together, requiring one consistent
    # four-column grid. A second scale vote avoids choosing a tiny detail.
    slots=[73,203,332,462]
    rows=[]
    base=.338*len(view)
    for dy in range(-55,61,8):
        for step in (192,210,226):
            rows.append([read_crop(view,x,base+dy+step*i,w,h)
                         for i in range(2) for x in slots for w,h in ((86,97),(101,110))])
    probs=[]
    for i in range(0,len(rows),6):
        probs.append(reader.predict([a for r in rows[i:i+6] for a in r]))
    scores=np.concatenate(probs).reshape(len(rows),8,2,-1).mean(2)
    # Reject the empty class and repeated cards before ranking candidates.
    keys=[split_variant(n) for n in reader.names]
    best=None
    for row in scores:
        idx=row.argmax(1)
        conf=row.max(1)
        names=[keys[i] for i in idx]
        cards=[k for k,f in names]
        if min(idx)==0 or len(set(cards))!=8 or min(conf)<.53 or conf.mean()<.77:continue
        quality=float(.7*conf.mean()+.3*conf.min())
        if best is None or quality>best[0]:
            forms=[f for k,f in names]
            valid_deck(cards,forms)
            best=quality,dict(cards=cards,forms=forms,scores=np.round(conf.astype('float64'),3).tolist())
    if not best:
        raise ValueError('I could not read eight distinct cards. Show both rows without overlays, or edit the deck manually.')
    return best[1]
