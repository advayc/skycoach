"""Cache decoded image observations for local, read-only video tests."""
from pathlib import Path
import json,subprocess,sys
import cv2
import numpy as np
import pyarrow.parquet as pq
from app import ROOT

REV='f3a750881e008e0daf237afd45736231b51a955a'
SOURCE='https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays/resolve/'+REV+'/'
def prepare(idx):
    manifest=ROOT/'.cache/research/tv31.json'
    if idx==87:
        name='arena_31/9c44ce10-9c78-4523-a704-70b088323bd7'
    else:
        name=json.loads(manifest.read_text())[idx]['path']
    path=ROOT/'.cache/research'/('tv_game.pq' if idx==0 else f'tv-{idx}.pq')
    if not path.is_file():
        tmp=path.with_suffix('.tmp')
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','600',SOURCE+name+'/frames.parquet','-o',str(tmp)],check=True)
        tmp.replace(path)
    cv2.setNumThreads(1)
    dest=ROOT/'.cache'/('frames' if idx==0 else f'frames{idx}')
    dest.mkdir(exist_ok=True,parents=True)
    count=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16,use_threads=False):
        for d in batch.to_pylist():
            frame=dest/f'{count:04}.jpg'
            if not frame.exists():
                a=cv2.imdecode(np.frombuffer(d['image']['bytes'],np.uint8),1)
                assert a.shape==(960,540,3)
                assert cv2.imwrite(str(frame),a,[cv2.IMWRITE_JPEG_QUALITY,94])
            count+=1
        if count%240==0:print(count,flush=True)
    print(idx,name,count,flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:prepare(int(a))
