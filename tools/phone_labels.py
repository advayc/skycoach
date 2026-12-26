"""Fixed frames with time, four slots and numeral for manual reading, no prediction."""
from tools.phone_video import TARGET,INDICES
import json,cv2,numpy as np
def collect(index):
    path=TARGET/f'{index}.mp4'
    meta=json.loads(path.with_suffix('.json').read_text())
    cap=cv2.VideoCapture(str(path))
    ratio=cap.get(7)/meta['duration_s']
    shots=np.linspace(8.6,meta['battle_end_s']-2,16)
    target=set(np.rint(shots*ratio).astype(int))
    ix=0
    while cap.grab():
        if ix in target:
            ok,frame=cap.retrieve()
            if ok:yield ix,frame
        ix+=1
    cap.release()
def sheet():
    blocks=[]
    for index in INDICES:
        rows=[]
        for seq,(ix,frame) in enumerate(collect(index)):
            img=cv2.resize(frame,(540,1200),interpolation=cv2.INTER_AREA)
            clk=cv2.resize(img[154:229,433:],(78,55),interpolation=cv2.INTER_AREA)
            hand=cv2.resize(img[1067:1199,10:360],(202,76),interpolation=cv2.INTER_AREA)
            line=np.zeros((80,288,3),np.uint8)
            line[:55,:78]=clk;line[:76,86:]=hand
            cv2.putText(line,str(seq),(18,73),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            rows.append(line)
            cv2.imwrite(str(TARGET/f'label-{index}-{seq}.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,94])
        blocks.append(np.vstack(rows))
    cv2.imwrite(str(TARGET/'check.jpg'),np.hstack(blocks))
if __name__=='__main__':sheet()
