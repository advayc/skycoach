"""Predeclared 720 × 1600 TV tests. Each file stays in the local research cache."""
from pathlib import Path
import hashlib,json,subprocess
import cv2
from app import ROOT
CACHE=ROOT/'.cache/research'
TARGET=ROOT/'.cache/phone-tv'
SHA='cfcf165fa6fb0499aa75b49fc5936efec556ca61'
BASE='https://huggingface.co/datasets/josefbednar/alphaclash-replays/resolve/'+SHA+'/'
INDICES=[790,2865,4438]
def download(file,name):
    if file.exists():return
    tmp=file.with_suffix('.download')
    subprocess.run(['curl','-fSsL','--max-time','360','--retry','3',BASE+name,'-o',str(tmp)],check=True)
    tmp.replace(file)

def fetch(indices):
    cards=set(k.replace('-','_') for k in json.loads((ROOT/'data/decks.json').read_text())[0]['cards'])
    CACHE.mkdir(exist_ok=True,parents=True)
    TARGET.mkdir(exist_ok=True,parents=True)
    manifest=CACHE/'alpha.jsonl'
    download(manifest,'manifest.jsonl')
    rows=[json.loads(x) for x in manifest.read_text().splitlines()]
    for i in indices:
        x=rows[i]
        overlap=max(len(set(d)&cards) for d in x['decks'].values())
        name='replays/'+x['shard']+'/'+x['stem']
        for ext in ('.json','.mp4'):
            path=TARGET/(str(i)+ext)
            download(path,name+ext)
        label=json.loads((TARGET/f'{i}.json').read_text())
        print(i,overlap,label.get('battle_start_s'),label.get('battle_end_s'),label.get('duration_s'),flush=True)
        cap=cv2.VideoCapture(str(path))
        for s in (12,22,32):
            cap.set(cv2.CAP_PROP_POS_MSEC,s*1000)
            ok,frame=cap.read()
            if ok:cv2.imwrite(str(TARGET/f'{i}-{s}.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,97])
        cap.release()
if __name__=='__main__':fetch(INDICES)
