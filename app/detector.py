"""Detector boxes use top-left arena coordinates in the original 568 × 896 label space."""
from dataclasses import dataclass
import json,sys,os,logging
from pathlib import Path

import cv2
import numpy as np

from . import MODEL
from .runtime import session

W,H=568,896
TOWERS={'king-tower','queen-tower','cannoneer-tower','dagger-duchess-tower'}
IGNORE={'clock','elixir','axe','bomb','dirt','goblin-ball','skeleton-king-skill'}
@dataclass(slots=True)
class Box:
    label:str
    score:float
    x:float
    y:float
    w:float
    h:float
    @property
    def bounds(self):
        return self.x-self.w/2,self.y-self.h/2,self.x+self.w/2,self.y+self.h/2

class Detector:
    def __init__(self,model:Path=MODEL/'field.onnx',threads=3,providers=None):
        self.names=json.loads(model.with_suffix('.json').read_text())
        self.backend = "ONNX CPU"
        self.native = None
        if sys.platform=="darwin" and providers is None and model.with_suffix('.mlpackage').exists() and not os.getenv("SKY_CPU"):
            try:
                from .coreml import NativeDetector
                self.native = NativeDetector(model.with_suffix('.mlpackage'))
                self.h,self.w=800,512
                self.backend = "Core ML"
                return
            except (OSError, RuntimeError) as error:
                logging.warning("Falling back to CPU detector: %s",error)
        if not model.is_file():
            raise FileNotFoundError(model)
        self.net=session(model,threads,providers)
        self.name=self.net.get_inputs()[0].name
        self.h,self.w=self.net.get_inputs()[0].shape[-2:]

    def prepare(self,arena:np.ndarray):
        return cv2.dnn.blobFromImage(arena,1/255.,(self.w,self.h),swapRB=True)

    def __call__(self,arena:np.ndarray,threshold:float=.30):
        return self.predict(self.prepare(arena),threshold)

    def predict(self,blob,threshold):
        if blob.shape!=(1,3,self.h,self.w):raise ValueError('Unexpected field model input size.')
        if self.native:
            pred=self.native(blob)
            scores=pred[4]
        else:
            pred=self.net.run(None,{self.name:blob})[0][0]
            scores=pred[4:].max(axis=0)
        active=np.where(scores>=threshold)[0]
        if not len(active):return []
        scores=scores[active]
        xywh=pred[:4,active].T.copy()
        xywh[:,[0,2]]*=W/self.w
        xywh[:,[1,3]]*=H/self.h
        labels=pred[5,active].astype(int) if self.native else pred[4:,active].argmax(axis=0)
        boxes=xywh.copy()
        boxes[:,:2]-=boxes[:,2:]*.5
        selected=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),threshold,.46,top_k=260)
        return [Box(self.names[labels[i]],float(scores[i]),*map(float,xywh[i])) for i in selected]
