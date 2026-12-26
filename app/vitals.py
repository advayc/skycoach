"""Estimate remaining health only when a readable troop bar is present."""
import cv2
import numpy as np
from .runtime import session
from . import MODEL

def patch(img,b):
    # Canonical 568 wide, units centered horizontally below the badge.
    cx,cy=round(b.x),round(b.y-b.h*.50-6)
    return cv2.resize(cv2.getRectSubPix(img,(92,54),(cx,cy)),(64,40),interpolation=cv2.INTER_LINEAR)

class Vitals:
    def __init__(self):
        self.net=session(MODEL/'vitals.onnx',1)

    def __call__(self,img,boxes):
        if not boxes:return []
        x=np.stack([patch(img,b) for b in boxes]).transpose(0,3,1,2).astype('float32')
        values=self.net.run(None,{'bgr':(x-127.5)/127.5})[0]
        return [(float(row[0]),float(row[1])) for row in values]
