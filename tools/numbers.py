"""Build numeric templates from a manually transcribed calibration segment."""
import cv2
import numpy as np
from app import MODEL,ROOT
from app.digits import glyphs

def main():
    spans=[(0,'249 248 247 246 245 243 242 241 240 239 238 237 236 235 234 233'),
           (500,'102 101 100 059 058 057 056 055 053 052 051 050'),
           (930,'130 129 128 127 125 124 124 122 121 120 119 118')]
    data=[]
    for start,times in spans:
        for j,expected in enumerate(times.split()):
            img=cv2.imread(str(ROOT/'.cache/frames'/f'{start+5*j:04}.jpg'))
            for threshold in [149,180,214]:
                chars=glyphs(img,(451,145,530,174),threshold=threshold)
                if len(chars)!=3:continue
                for ch,d in zip(chars,expected):
                    data.append((ch.bits,int(d),ch.w/ch.h))
    bits,targets,sizes=zip(*data)
    np.savez_compressed(MODEL/'numbers.npz',images=np.stack(bits),targets=np.array(targets),ratios=np.float32(sizes))
    print('Numeric references by digit:',np.bincount(targets))
if __name__=='__main__':main()
