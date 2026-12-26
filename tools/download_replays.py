"""Fetch only the public anonymized replay shards. Each one is hash checked."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,subprocess
from app import ROOT

SOURCE='https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/90273c9116825a50c9f4bea0b643368cb77bff56/'
dest=ROOT/'.cache/il'

def acquire(name,sha=None):
    p=dest/name
    p.parent.mkdir(exist_ok=True,parents=True)
    if name.startswith('/') or '..' in name: raise ValueError(name)
    if not p.is_file() or (sha and hashlib.sha256(p.read_bytes()).hexdigest()!=sha):
        tmp=p.with_suffix('.temp')
        subprocess.run(['curl','-fsSL','--retry','4','--max-time','180',SOURCE+name,'-o',str(tmp)],check=True)
        if sha:assert hashlib.sha256(tmp.read_bytes()).hexdigest()==sha
        tmp.replace(p)
    print(name,p.stat().st_size,flush=True)
    return p
def item(line):
    sha,name=line.split()
    if name.startswith('replays/'):acquire(name,sha)
if __name__=='__main__':
    sums=acquire('SHA256SUMS')
    with ThreadPoolExecutor(3) as pool:list(pool.map(item,sums.read_text().splitlines()))
