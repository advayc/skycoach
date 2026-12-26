"""Prepare local third-party runtime files from pinned, verified upstream sources.

Nothing in the app calls this module. Only run it during initial setup or when
reproducing an experiment. It never uploads a frame. Run from the project root.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from app import ROOT,MODEL

CACHE=ROOT/'.cache'
WEIGHTS=CACHE/'research'
MEDIA=CACHE/'media'
YOLO='https://huggingface.co/SudhishNeel/clash-royale-detector/resolve/5cebaf527242a6a848c79ba697d5568d3f403276/'
PLAN='https://github.com/kylmaroclash/kylmaro-ai/releases/download/models/'
GAME='https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays/resolve/f3a750881e008e0daf237afd45736231b51a955a/'
PHONE='https://huggingface.co/datasets/josefbednar/alphaclash-replays/resolve/cfcf165fa6fb0499aa75b49fc5936efec556ca61/'
NAMES='https://huggingface.co/datasets/WYINGE/Clash-Royale-Cards-Data/resolve/d1bcae165dfb549dd58de2612ed8c15d73e3bae6/'
FILES={
'kata-frames.tar.gz':('https://codeload.github.com/wty-yy/Clash-Royale-Detection-Dataset/tar.gz/31b4151fedb1b914e99c3c122c16dca61cb2b905','5cd5af650643f4fddf0164d71906c3d7333828c8dfaad47194eeb00ac0db2862'),
'y8.pt':(YOLO+'v8/best.pt','af0046fcd640965f0527e798615824928bf6e7360fe1d17b09e51b0492391cfa'),
'y9.pt':(YOLO+'v9/best.pt','279dc72f39760fc791bb58b3c4dc9a70cd7f72090c5d17b2226ba3a98da49138'),
'y10.pt':(YOLO+'v10/best.pt','d0e19e806a834719a4e51f7405641048549e3c2871887306e51b21dde37b3ae2'),
'planc.pt':(PLAN+'PlanC-EntityV2-106780410.pt','a0d98905dcdb51c50def569b33c96351b5f7ce6d17078ef439e19d7ac75ac0b3'),
'kplan.pt':(PLAN+'Kylmaro-PlanC-u280.pt','bae7ce0d1844835ef3d23a3d1c50fb1904f0fe83687a3a8293a01549ec49d676'),
'tv-87.pq':(GAME+'arena_31/9c44ce10-9c78-4523-a704-70b088323bd7/frames.parquet','7d348d499477ebf657d66c860ac62b208e03cda99264652cef3049f08dd17d2c'),
'790.mp4':(PHONE+'replays/shard-0001/20260731-073356_0100010101010101.mp4','1d34169c50090a64f18f227ff670e6da48261df41ecf08cb2f608cbdc663abcb'),
# Card names and IDs for tools.catalog (CC BY-NC-SA 4.0, see licenses/Clash-Royale-Cards-Data.txt).
'api_cards.json':(NAMES+'clash_royale_cards_1.json','9204bce0db1e7b18a32b97bb1573c1ddce5d31dfd9ab8acb4df3a2a4eda80c4b'),
}
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(name):
    url,digest=FILES[name]
    target=(CACHE/'phone-tv' if name.endswith('.mp4') else WEIGHTS)/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file() and sha(target)==digest:return target
    tmp=target.with_suffix('.download')
    print('Fetching',name,flush=True)
    subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fSsL','--retry','3','--max-time','900','-o',str(tmp),url],check=True)
    if sha(tmp)!=digest:raise ValueError('Unexpected digest for '+name)
    tmp.replace(target)
    return target

def module(name,*args):
    subprocess.run([sys.executable,'-m','tools.'+name,*map(str,args)],cwd=ROOT,check=True)

def load_games(parts=('part2',)):
    """Extract only training/evaluation images and annotations, never dataset code."""
    dest={'part2':CACHE/'kat','card_classification':CACHE/'handtests'}
    with tarfile.open(fetch('kata-frames.tar.gz'),'r|gz') as archive:
        for entry in archive:
            rel=Path(entry.name).parts
            if not entry.isfile() or len(rel)<4 or rel[1]!='images' or rel[2] not in parts:continue
            if '..' in rel or Path(entry.name).is_absolute():raise ValueError('Invalid image archive')
            path=dest[rel[2]].joinpath(*rel[3:])
            if path.suffix.lower() not in {'.jpg','.jpeg','.png','.json'}:continue
            if path.is_file() and path.stat().st_size==entry.size:continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(entry) as incoming, path.open('wb') as out:
                shutil.copyfileobj(incoming,out)

def adapt():
    """Reproduce the Mac-only tuned detector without redistributing a checkpoint."""
    if sys.platform!='darwin':raise RuntimeError('The tuned export requires macOS.')
    dst=MODEL/'adapted.mlpackage'
    if dst.is_dir() and (MODEL/'adapted.json').is_file():return
    root=CACHE/'fine'
    ck=root/'adapt-02400.pt'
    if not ck.is_file():
        if not (root/'index.json').is_file() or not (root/'records').is_file():
            load_games()
            module('fine_index')
        module('train_field')
    package=ck.with_suffix('.800.mlpackage')
    if not package.is_dir() or not package.with_suffix('.json').is_file():module('train_field','--export',ck)
    shutil.copy2(package.with_suffix('.json'),MODEL/'adapted.json')
    shutil.copytree(package,dst,dirs_exist_ok=True)

def policy(tag):
    prefix='planc' if tag=='entityv2' else 'kplan'
    suffixes=['-action.onnx','-place.onnx']
    dest=MODEL if prefix=='planc' else CACHE
    if all((dest/(prefix+s)).exists() for s in suffixes):return
    fetch(prefix+'.pt')
    module('export_policy',tag)
    if dest!=CACHE:
        for s in suffixes:shutil.copy2(CACHE/(prefix+s),dest/(prefix+s))

def detector(source,key,cpu):
    pt=fetch(source+'.pt')
    prepared=pt.with_suffix('.800.onnx')
    if cpu and not (MODEL/(key+'.onnx')).is_file():
        from tools.export_detector import convert
        convert(pt,800)
        shutil.copy2(prepared,MODEL/(key+'.onnx'))
        shutil.copy2(prepared.with_suffix('.json'),MODEL/(key+'.json'))
    if sys.platform=='darwin' and not (MODEL/(key+'.mlpackage')).is_dir():
        model=pt.with_suffix('.800.mlpackage')
        if not model.exists():module('export_apple',pt,model)
        shutil.copytree(model,MODEL/(key+'.mlpackage'))

def examples(force=False):
    if not shutil.which('ffmpeg'):raise RuntimeError('Install FFmpeg to prepare the bundled replay examples.')
    MEDIA.mkdir(parents=True,exist_ok=True)
    for clip,n,hz in [('practice',1022,5),('bridge',924,4)]:
        mp4=MEDIA/(clip+'.mp4')
        rows=mp4.with_suffix('.jsonl')
        if not mp4.is_file():
            if clip=='practice':
                fetch('tv-87.pq')
                module('tv_data',87)
                script='demo'
            else:
                fetch('790.mp4')
                script='bridge_sample'
            subprocess.run(['bash','tools/'+script+'.sh'],cwd=ROOT,check=True)
        if not force and rows.is_file() and len(rows.read_text().splitlines())==n:continue
        tmp=rows.with_suffix('.partial')
        module('review',mp4,'--out',tmp,'--hz',hz)
        if len(tmp.read_text().splitlines())!=n:raise RuntimeError('Unexpected frame count for '+clip)
        tmp.replace(rows)

def main(args):
    os.chdir(ROOT)
    MODEL.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    if args.verify_cache:
        for key in FILES:
            print(key,fetch(key).relative_to(ROOT))
        return
    if args.sim_only:
        policy('entityv2')
        policy('u280')
        print('Ready for simulation: models/planc-*.onnx and .cache/kplan-*.onnx.')
        return
    policy('entityv2')
    detector('y8','field',True)
    if sys.platform=='darwin':
        detector('y10','modern',False)
        subprocess.run(['bash','tools/compile_bridge.sh'],check=True)
    if args.simulator:
        fetch('planc.pt')
        policy('u280')
    if args.adapt:adapt()
    if args.examples:examples(args.adapt or args.rescan)
    from app.engine import Models
    models=Models()
    models.warmup()
    print('Ready.',models.backend,'with',len(set(models.arena.labels)),'proposal labels.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--examples',action='store_true',help='Prepare both public, silent local practice replays')
    parser.add_argument('--rescan',action='store_true',help='Rebuild the example timelines with the installed reader')
    parser.add_argument('--adapt',action='store_true',help='Train and export the tuned field detector locally (additional ~1.45 GB download and 2,400 steps)')
    parser.add_argument('--simulator',action='store_true',help='Also restore the comparison policy for the simulator')
    parser.add_argument('--sim-only',action='store_true',help='Restore only the coach and opponent policies the headless simulator needs')
    parser.add_argument('--verify-cache',action='store_true',help='Fetch and check all pinned third-party inputs without conversion')
    main(parser.parse_args())
