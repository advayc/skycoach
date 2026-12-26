"""Second opinion on ambiguous detections and units with new hero portraits."""
import cv2
import numpy as np
from . import MODEL
from .runtime import session,softmax
from .catalog import read

SIZE=64
def pad(img):
    h,w=img.shape[:2]
    if not w or not h:return np.zeros((SIZE,SIZE,3),np.uint8)
    factor=SIZE/max(h,w)
    nh,nw=max(1,round(h*factor)),max(1,round(w*factor))
    thumb=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(thumb,(SIZE-nh)//2,(SIZE-nh+1)//2,(SIZE-nw)//2,(SIZE-nw+1)//2,
                               cv2.BORDER_CONSTANT,value=0)
def crop(arena,box):
    x,y,r,b=map(round,box.bounds)
    return pad(arena[max(0,y):max(0,b),max(0,x):max(0,r)])

class Crops:
    def __init__(self):
        self.net=session(MODEL/'bodies.onnx',1)
        self.names=read(MODEL/'bodies.json')
    def classify(self,crops):
        if not len(crops):return []
        x=np.stack(crops).astype('float32').transpose(0,3,1,2)
        prob=softmax(self.net.run(None,{'bgr':(x-127.5)/127.5})[0]/1.15)
        return [(self.names[i],float(p[i])) for p,i in zip(prob,prob.argmax(1))]

def classify_units(image,boxes,side,body):
    """Keep the detector's strong predictions. Require agreement for rescues."""
    from dataclasses import replace
    from .arena import identity
    candidates=[(box,float(p)) for box,p in zip(boxes,side) if max(p,1-p)>=.62]
    pending=[(i,crop(image,b)) for i,(b,_) in enumerate(candidates) if b.score<.57]
    extra=dict(zip((i for i,_ in pending),body.classify([c for _,c in pending])))
    for i,(b,p) in enumerate(candidates):
        name,score=extra.get(i,(None,0.))
        if b.score<.28:
            if b.score<.08 or name!=b.label or score<.90:continue
            b=replace(b,score=min(.62,.52*score+.48*b.score))
        if name and name!=b.label and score>.92 and identity(name):
            b=replace(b,label=name)
        if identity(b.label):yield b,p
