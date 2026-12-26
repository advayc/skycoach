"""Public player-perspective inputs. Every frame is decoded locally and kept out of Git."""
from pathlib import Path
import hashlib,json,subprocess,argparse
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from app import ROOT
from app.hud import portrait

EXTRA=ROOT/'.cache/extra'
SOURCE='https://raw.githubusercontent.com/Keschler/cr-bot/61e539a1d6d0a21e8a64443ea020413f19520b9d/data/video_clips/'
DESKTOP='https://raw.githubusercontent.com/rohin19/Clash-Quant/422b21ec8c0fbe158213c94a6a45e77f370855b6/clash-vision/data/frames/'
MEDIA={
'capture':'1642d94f188fa66c8094e61134dced2378ee666268d4f3228e11a4146a46eab9',
'clip':'bcfc1f1bef518e207d623a7e29a577abfe7dfd67cc1b705320d227b3281263ab',
'test':'b75355a44f776e012f144a3db3aee59b656d9c083b6e833ad02e46ee91ef5c48'}
# All sample times fixed before inference. Use clip for development only.
TIMES={'capture':range(2,42,2),'clip':range(1,30,2),'test':range(2,43,2),'desktop':range(21,195,4)}

def download(url,target,digest=None):
    if not target.is_file():
        temp=target.with_suffix('.partial')
        subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fsSL','--retry','3','--max-time','240',url,'-o',str(temp)],check=True)
        temp.replace(target)
    if digest:
        with target.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(target)

def frame(group,t):
    return EXTRA/group/f'{t:03}.jpg'

def get(group):
    (EXTRA/group).mkdir(exist_ok=True,parents=True)
    times=TIMES[group]
    if group=='desktop':
        def pull(t):download(DESKTOP+f'frame_{t:03}000ms.jpg',frame(group,t))
        with ThreadPoolExecutor(3) as pool:list(pool.map(pull,times))
    else:
        path=EXTRA/f'{group}.mp4'
        download(SOURCE+path.name,path,MEDIA[group])
        if all(frame(group,t).is_file() for t in times):return
        # Use the timestamps rather than the nominal frame rate on VFR captures.
        tmp=EXTRA/group/'sample-%03d.jpg'
        graph='setpts=PTS-STARTPTS,fps=fps=1:start_time=0:round=up,scale=540:1200:flags=area'
        subprocess.run(['ffmpeg','-v','error','-y','-nostdin','-threads','2','-i',str(path),
            '-filter_threads','1','-vf',graph,'-an','-q:v','2','-start_number','0','-threads','1',str(tmp)],check=True)
        for t in times:(EXTRA/group/f'sample-{t:03}.jpg').replace(frame(group,t))
        for p in (EXTRA/group).glob('sample-*.jpg'):p.unlink()

def sheets(group):
    for start in range(0,len(TIMES[group]),12):
        frames=[]
        for time in TIMES[group][start:start+12]:
            img=portrait(cv2.imread(str(frame(group,time))))[0]
            if img is None:raise RuntimeError(time)
            # Clock and four cards in the same row. Ground truth before evaluation.
            roi=np.zeros((210,518,3),np.uint8)
            roi[:,160:]=cv2.resize(img[-245:],(358,210),interpolation=cv2.INTER_AREA)
            roi[:112,:160]=cv2.resize(img[:159,-188:],(160,112),interpolation=cv2.INTER_AREA)
            cv2.putText(roi,str(time),(34,168),cv2.FONT_HERSHEY_SIMPLEX,1.,(255,255,255),2)
            frames.append(roi)
        while len(frames)%3:frames.append(roi*0)
        result=np.vstack([np.hstack(frames[i:i+3]) for i in range(0,len(frames),3)])
        cv2.imwrite(str(EXTRA/(group+str(start)+'.jpg')),result,[cv2.IMWRITE_JPEG_QUALITY,96])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--groups',nargs='+',default=list(TIMES))
    a=p.parse_args()
    cv2.setNumThreads(1)
    for group in a.groups:
        get(group)
        sheets(group)
        print(group,len(TIMES[group]),flush=True)

