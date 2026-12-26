"""Warm, sequential Mac benchmarks on actual recording frames.

Time from encoding the frame to receiving and parsing the same numbered
reply. The actual HTTP/WebSocket path, JPEG decoder, visual reader, tracker,
decision scheduler and placement head all run. No prerecorded answers. The
policy need not run on each visual refresh. The separate reference detector
comparison uses the identical base network and input, alternating order.
"""
from __future__ import annotations
from contextlib import contextmanager
from time import perf_counter
from pathlib import Path
import argparse, json, os, platform, struct, subprocess, sys
import cv2, numpy as np
from websockets.sync.client import connect
from app import ROOT
from app.hud import layout,portrait,Hud
from app.detector import Detector

def distribution(values):
    xs=np.asarray(values)
    if len(xs)==0:raise ValueError("Empty sample")
    return dict(n=len(xs),mean=round(float(xs.mean()),2),**{k:round(float(n),2) for k,n in zip(('p50','p95','p99','max'),np.percentile(xs,[50,95,99,100]))})

def images(count,warm,fps):
    # Interleave two distinct UI scales in blocks, so each match retains history.
    first=(count+warm+1)//2
    clips=[('bridge',29.,first),('practice',118.,count+warm-first)]
    for name,at,n in clips:
        cap=cv2.VideoCapture(str(ROOT/f'.cache/media/{name}.mp4'))
        if not cap.isOpened():raise ValueError('Missing local examples. Use tools.restore --examples')
        src=cap.get(cv2.CAP_PROP_FPS)
        start=round(at*src)
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        frame=-1
        for i in range(n):
            dest=round(i*src/fps)
            while frame<dest:
                if not cap.grab():raise ValueError('Unexpected video end')
                frame+=1
                if frame==dest:
                    ok,mat=cap.retrieve()
                    if not ok:raise ValueError('Could not decode recording')
            yield name,i==0,i/fps,mat
        cap.release()

@contextmanager
def service(endpoint):
    if endpoint:
        yield endpoint.rstrip('/')
        return
    app=subprocess.Popen([sys.executable,'-u','-m','app.server','--parent',str(os.getpid())],
      stdout=subprocess.PIPE,cwd=ROOT,text=True)
    try:
        for line in app.stdout:
            if line.startswith('SKYCOACH '):
                yield line.split()[1].rstrip('/')
                return
        raise RuntimeError('Server failed to start')
    finally:
        app.terminate()
        try:app.wait(15)
        except subprocess.TimeoutExpired:
            app.kill()
            app.wait()

def pipeline(count,warm,url,hz):
    rows=[]
    with service(url) as origin:
        assert origin.startswith('http://127.0.0.1:')
        with connect(origin.replace('http:','ws:')+'/read',origin=origin,compression=None,
                     open_timeout=120,close_timeout=3,ping_timeout=None,proxy=None) as ws:
            ready=json.loads(ws.recv(timeout=180))
            assert ready['type']=='ready'
            print('Backend',ready['backend'],flush=True)
            for i,(name,start,t,frame) in enumerate(images(count,warm,hz)):
                if start:
                    ws.send(json.dumps({'type':'reset','deck':None}))
                    assert json.loads(ws.recv(timeout=30))['type']=='reset'
                a=perf_counter()
                ok,data=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,92])
                if not ok:raise RuntimeError('JPEG encoding failed')
                packet=struct.pack('<Id',i,t)+data.tobytes()
                b=perf_counter()
                ws.send(packet)
                row=json.loads(ws.recv(timeout=30))
                c=perf_counter()
                if row.get('token')!=i or row.get('type')!='read':raise RuntimeError(str(row)[:200])
                if i<warm:continue
                rows.append(dict(total=(c-a)*1000,encode=(b-a)*1000,roundtrip=(c-b)*1000,
                    decode=row['decode_ms'],server=row['ms'],**row.get('parts',{}),clip=name,
                    active=row['active'],action=row.get('advice',{}).get('action'),time=t))
                if len(rows)%100==0:print(len(rows),'of',count,distribution([x['total'] for x in rows]),flush=True)
    stages={k:distribution([x[k] for x in rows if k in x]) for k in ('encode','decode','hud','field','decision','server','roundtrip','total')}
    result=dict(**stages['total'],hz=hz,backend=ready['backend'],warmup=warm,
        parts=stages,active=sum(r['active'] for r in rows),played=sum(r['action']=='play' for r in rows),
        over_budget=sum(r['total']>540 for r in rows),throughput=round(1000/stages['total']['mean'],2),
        sources={name:distribution([x['total'] for x in rows if x['clip']==name]) for name in ('practice','bridge')},
        description='Sequential reads at 12 Hz of media time, JPEG encode to parsed WebSocket reply. Video/phone acquisition, video decoding, rendering and speech are outside the timer. Source frames can repeat when video frame rate is lower.')
    return result,rows

def paired(n):
    hud=Hud()
    base=Detector(providers=['CPUExecutionProvider'])
    fast=Detector()
    if not fast.native:return None
    cpu=[]; native=[]; seen=0
    for i,(name,start,t,frame) in enumerate(images(n,12,3)):
        view,_=portrait(frame)
        ui=hud.read(view)
        x,y,x1,y1=layout(len(view),ui.tv,ui.clock_y)
        arena=view[y:y1,x:x1]
        pair=[(base,cpu),(fast,native)]
        counts=[]
        if i%2:pair.reverse()
        for model,bucket in pair:
            a=perf_counter()
            boxes=model(arena,.08)
            dt=(perf_counter()-a)*1000
            if i>=12:bucket.append(dt)
            counts.append(len(boxes))
        if i>=12:seen+=int(counts[0]==counts[1])
    c=distribution(cpu);m=distribution(native)
    return dict(onnx=c,coreml=m,same_count=seen,median_ratio=round(c['p50']/m['p50'],2),
      description='Paired base detector only, same input, same resolution, alternating order. ONNX CPU (3 threads) and Core ML (float16). Counts are a sanity check, not numerical equivalence.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--frames',type=int,default=480)
    ap.add_argument('--warm',type=int,default=32)
    ap.add_argument('--paired',type=int,default=160)
    ap.add_argument('--url')
    ap.add_argument('--out',type=Path,default=ROOT/'reports/latency.json')
    args=ap.parse_args()
    if args.frames<4 or args.warm>=args.frames:raise ValueError('Use at least 4 frames and fewer warmup frames.')
    load_start=os.getloadavg()
    data,samples=pipeline(args.frames,args.warm,args.url,12.)
    data.update(platform=platform.system(),os_version=platform.mac_ver()[0],chip=platform.machine(),
        load_start=[round(n,2) for n in load_start])
    if sys.platform=='darwin':data['chip']=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    if args.paired:data['detector']=paired(args.paired)
    data['load_end']=[round(n,2) for n in os.getloadavg()]
    args.out.with_suffix('.samples.jsonl').write_text('\n'.join(json.dumps(row,separators=(',',':')) for row in samples)+'\n')
    args.out.write_text(json.dumps(data,indent=1)+'\n')
    print('Total',data['parts']['total'],'active',data['active'],flush=True)

if __name__=='__main__':main()
