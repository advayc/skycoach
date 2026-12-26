"""Estimate friendly/enemy from unit art, team colors and the level badge together."""
import cv2
import numpy as np

from . import MODEL
from .detector import Box,H,W
from .runtime import session,softmax

def context(img,box:Box):
    # Keep a little of the area above each target for health bars and level numbers.
    x0,y0,x1,y1=box.bounds
    px,py=box.w*.17+4,box.h*.18+14
    sx=img.shape[1]/W;sy=img.shape[0]/H
    roi=img[max(0,int((y0-py)*sy)):int((y1+4)*sy),max(0,int((x0-px)*sx)):int((x1+px)*sx)]
    if not roi.size:return np.zeros((48,40,3),np.uint8)
    return cv2.resize(roi,(40,48),interpolation=cv2.INTER_LINEAR)

class Team:
    def __init__(self):
        self.net=session(MODEL/'team.onnx',1)
    def __call__(self,img,boxes):
        if not len(boxes):return []
        x=np.stack([context(img,b) for b in boxes]).transpose(0,3,1,2)
        y=self.net.run(None,{"bgr":(x.astype('float32')-127.5)/127.5})[0]
        return softmax(y/1.25)[:,1]
