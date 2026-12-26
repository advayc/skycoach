"""Index training frames only. Keep JPEGs compressed to limit working set."""
import json, re, hashlib
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from tools.frames import paths
from tools.fine_data import DST,sources
from app import MODEL,ROOT

NAMES=json.loads((MODEL/'bodies.json').read_text())[:-1]
INDEX=DST/'index.json'

def prepare():
    DST.mkdir(parents=True,exist_ok=True)
    index={'labels':NAMES,'synthetic':[],'real':[]}
    tmp=DST/'records.part'
    with tmp.open('wb') as data:
        for shard in sources():
            stream=pq.ParquetFile(shard)
            names=json.loads(stream.schema_arrow.metadata[b'huggingface'])['info']['features']['objects']['feature']['category']['names']
            if names!=NAMES:raise ValueError('Category order changed.')
            for batch in stream.iter_batches(batch_size=16,use_threads=False):
                for item in batch.to_pylist():
                    key=item['backdrop_video'].rsplit('_m',1)[0]
                    if int.from_bytes(hashlib.blake2b(key.encode(),digest_size=4).digest(),'big')%20 < 5:continue
                    js=item['image']['bytes']
                    obj=item['objects']
                    boxes=[[c,*[round(v,2) for v in b]] for c,b in zip(obj['category'],obj['bbox']) if b[0]<b[2] and b[1]<b[3]]
                    index['synthetic'].append([data.tell(),len(js),boxes])
                    data.write(js)
            print(shard.name,len(index['synthetic']),flush=True)
    tmp.replace(DST/'records')
    for path in paths('train'):
        ann=json.loads(path.read_text())
        if (ann['imageWidth'],ann['imageHeight'])!=(568,896): continue
        boxes=[]
        for b in ann['shapes']:
            m=re.fullmatch(r'([a-z0-9-]+?)([01])(?:_.*)?',b['label'])
            if not m or m[1] not in NAMES:continue
            (x0,y0),(x1,y1)=b['points'][:2]
            if min(abs(x1-x0),abs(y1-y0))<3:continue
            boxes.append([NAMES.index(m[1]),min(x0,x1),min(y0,y1),max(x0,x1),max(y0,y1)])
        index['real'].append([str(path.with_suffix('.jpg')),0,boxes])
    for name in ['real','synthetic']:
        if not index[name]:
            raise RuntimeError('No '+name+' training images. See tools.restore --adapt.')
        cnt=np.bincount([box[0] for p,sz,lst in index[name] for box in lst],minlength=len(NAMES))
        print(name,len(index[name]),'classes',sum(cnt>0),'boxes',sum(cnt))
    INDEX.write_text(json.dumps(index,separators=(',',':')))

if __name__=='__main__':prepare()
