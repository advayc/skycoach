"""Local training-only parquet cache. The app contains no training samples."""
from pathlib import Path
import json,hashlib,subprocess
import pyarrow.parquet as pq
from app import ROOT
BASE='https://huggingface.co/datasets/SudhishNeel/clash-royale-detection/resolve/964b5346ec62f6c9cf813e48910d1743a6a37a1c/'
FILES=json.loads((ROOT/'tools/fine_data.json').read_text())
DST=ROOT/'.cache/fine'
def sources():
    DST.mkdir(parents=True,exist_ok=True)
    for row in FILES:
        f=DST/Path(row['path']).name
        if not f.is_file():
            temp=f.with_suffix('.download')
            subprocess.run(['curl','--fail','--location','--silent','--show-error','--max-time','900','--retry','3',BASE+row['path'],'-o',str(temp)],check=True)
            temp.replace(f)
        with f.open('rb') as io:
            if f.stat().st_size!=row['size'] or hashlib.file_digest(io,'sha256').hexdigest()!=row['sha256']:
                raise ValueError(f.name+' failed verification.')
        yield f
if __name__=='__main__':
    for p in sources():
        q=pq.ParquetFile(p)
        a=next(q.iter_batches(batch_size=1,use_threads=False)).to_pylist()[0]
        print(p.name,q.metadata.num_rows,a.keys(),str(a['objects'])[:200],flush=True)
