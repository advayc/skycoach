"""Loopback-only web transport. Incoming frames are decoded in memory and discarded."""
from __future__ import annotations
import argparse,asyncio,contextlib,json,logging,os,socket,struct,sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS',str(4096*2160))
os.environ.setdefault('OPENCV_IO_MAX_IMAGE_HEIGHT','4096')
os.environ.setdefault('OPENCV_IO_MAX_IMAGE_WIDTH','4096')

import cv2
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse,JSONResponse,PlainTextResponse
from starlette.routing import Mount,Route,WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket,WebSocketDisconnect

from . import ROOT
from .arena import identity
from .catalog import CARDS,DECKS,DEFAULT,read,valid_deck
from .engine import Session,Models
from .deckscan import scan

WEB=ROOT/'web'
SAMPLE=ROOT/'.cache/media/practice.mp4'
INDEX=SAMPLE.with_suffix('.jsonl')
BRIDGE=SAMPLE.with_name('bridge.mp4')
BRIDGE_INDEX=BRIDGE.with_suffix('.jsonl')
MAX_IMAGE=2_600_000
SIDES=('127.0.0.1','localhost')
LOG=logging.getLogger('skycoach')

def good_host(host):
    h,sep,port=host.partition(':')
    return h in SIDES and (not sep or (len(port)<=5 and port.isascii() and port.isdigit() and 0<int(port)<65536))

def same_origin(host,origin):
    return good_host(host) and origin==f'http://{host}'

def parse_deck(value):
    if value is None:return None
    if not isinstance(value,dict):raise ValueError('Choose a deck from the catalog.')
    valid_deck(value.get('cards'),value.get('forms'))
    return {k:value[k] for k in ('cards','forms')}

def parse_frame(data):
    if not (16<len(data)<=MAX_IMAGE) or data[12:14]!=b'\xff\xd8':
        raise ValueError('Expected a JPEG frame under 2.6 MB.')
    token,t=struct.unpack_from('<Id',data)
    if not 0<=t<1e8:raise ValueError('Invalid frame time.')
    return token,t,data[12:]

@contextlib.asynccontextmanager
async def lifespan(app):
    worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sky-read')
    app.state.pool=worker
    loop=asyncio.get_running_loop()
    def load():
        models=Models()
        models.warmup()
        return models
    app.state.loading=loop.run_in_executor(worker,load)
    try:yield
    finally:worker.shutdown(wait=False,cancel_futures=True)

async def bootstrap(request):
    try:
        models=await asyncio.shield(request.app.state.loading)
    except Exception:
        LOG.exception('Could not initialize models')
        return JSONResponse({'error':'Could not load the local model files. Rebuild the app or check setup.'},status_code=503)
    report=ROOT/'reports/dashboard.json'
    field={identity(k) for k in models.arena.labels if identity(k)}
    items={k:{**c,'field':k in field} for k,c in CARDS.items()}
    return JSONResponse(dict(cards=items,decks=DECKS,backend=models.backend,
        practice=SAMPLE.is_file(),indexed=INDEX.is_file(),bridge=BRIDGE.is_file(),bridge_indexed=BRIDGE_INDEX.is_file(),
        version='1.0',report=read(report) if report.is_file() else None))

async def scan_deck(request):
    if not same_origin(request.headers.get('host',''),request.headers.get('origin','')):
        return PlainTextResponse('Local access only.',status_code=403)
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>MAX_IMAGE:
            return JSONResponse(dict(error='Choose a smaller screenshot.'),status_code=413)
        data.extend(chunk)
    try:
        models=await asyncio.shield(request.app.state.loading)
    except Exception:
        LOG.exception('Could not initialize models')
        return JSONResponse(dict(error='Could not load the local model files.'),status_code=503)
    try:
        result=await asyncio.get_running_loop().run_in_executor(request.app.state.pool,scan,data,models.hud.hand)
        return JSONResponse(result)
    except (ValueError,cv2.error) as exc:
        return JSONResponse(dict(error=str(exc) if isinstance(exc,ValueError) else 'Unreadable screenshot.'),status_code=422)
    except Exception:
        LOG.exception('Screenshot analysis failed')
        return JSONResponse(dict(error='Could not read the screenshot.'),status_code=422)

async def media(request):
    sample=BRIDGE if request.url.path=='/api/bridge.mp4' else SAMPLE
    if not sample.is_file():return PlainTextResponse('Practice replay unavailable.',status_code=404)
    return FileResponse(sample,media_type='video/mp4',headers={'Cache-Control':'private, max-age=3600'})

async def index(request):
    sample=BRIDGE_INDEX if request.url.path=='/api/bridge.jsonl' else INDEX
    if not sample.is_file():return PlainTextResponse('No stored analysis.',status_code=404)
    return FileResponse(sample,media_type='application/x-ndjson')

async def live(ws:WebSocket):
    if not same_origin(ws.headers.get('host',''),ws.headers.get('origin','')):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        models=await asyncio.shield(ws.app.state.loading)
    except Exception:
        LOG.exception('Could not initialize models')
        await ws.close(code=1011)
        return
    try:
        session=Session(models)
        loop=asyncio.get_running_loop()
        await ws.send_json(dict(type='ready',backend=models.backend))
        while True:
            msg=await ws.receive()
            if msg['type']=='websocket.disconnect':break
            token=None
            try:
                if msg.get('text') is not None:
                    if len(msg['text'].encode('utf-8'))>16384:raise ValueError('Configuration is too large.')
                    config=json.loads(msg['text'])
                    if not isinstance(config,dict) or config.get('type')!='reset':raise ValueError('Invalid configuration.')
                    session=Session(models,parse_deck(config.get('deck',DEFAULT)))
                    await ws.send_json({'type':'reset'})
                    continue
                frame=msg.get('bytes') or b''
                if len(frame)>=4:
                    token=struct.unpack_from('<I',frame)[0]
                token,t,data=parse_frame(frame)
                row=await loop.run_in_executor(ws.app.state.pool,session.jpeg,data,t)
                await ws.send_json({'type':'read','token':token,**row})
            except WebSocketDisconnect:return
            except (ValueError,cv2.error) as err:
                await ws.send_json({'type':'error','token':token,'message':str(err) if isinstance(err,ValueError) else 'Choose a clear, supported video frame.'})
            except Exception:
                LOG.exception('Frame analysis failed')
                session.reset()
                await ws.send_json(dict(type='error',token=token,message='Analysis restarted. Check the full phone is visible.'))
    except (WebSocketDisconnect,ConnectionResetError,RuntimeError):return

def make_app():
    app=Starlette(routes=[Route('/api/setup',bootstrap),Route('/api/practice.mp4',media),
                          Route('/api/bridge.mp4',media),Route('/api/bridge.jsonl',index),
                          Route('/api/deck',scan_deck,methods=['POST']),Route('/api/practice.jsonl',index),WebSocketRoute('/read',live),Mount('/',app=StaticFiles(directory=WEB,html=True))],lifespan=lifespan)
    async def security(request:Request,call_next):
        host=request.headers.get('host','')
        origin=request.headers.get('origin')
        if not good_host(host) or (origin and not same_origin(host,origin)):
            return PlainTextResponse('Local access only.',status_code=403)
        response=await call_next(request)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Cross-Origin-Resource-Policy']='same-origin'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Content-Security-Policy']=(
            "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; "
            f"connect-src 'self' ws://{host}; img-src 'self' data: blob:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self'")
        response.headers.setdefault('Cache-Control','no-store')
        return response
    app.add_middleware(BaseHTTPMiddleware,dispatch=security)
    return app

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--parent',type=int)
    parser.add_argument('--browser',action='store_true')
    args=parser.parse_args()
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(('127.0.0.1',args.port));sock.listen(16)
        url=f'http://127.0.0.1:{sock.getsockname()[1]}/'
        server=uvicorn.Server(uvicorn.Config(make_app(),host='127.0.0.1',port=0,loop='asyncio',http='h11',
            ws='websockets-sansio',ws_per_message_deflate=False,ws_max_size=MAX_IMAGE,access_log=False,
            log_level='warning',timeout_graceful_shutdown=.5,proxy_headers=False))
        async def monitor():
            while not server.started:
                await asyncio.sleep(.03)
            print('SKYCOACH '+url,flush=True)
            if args.browser:
                import webbrowser
                webbrowser.open(url)
            if args.parent:
                while os.getppid()==args.parent:await asyncio.sleep(1.)
                server.should_exit=True
        async def run():
            task=asyncio.create_task(monitor())
            try:await server.serve(sockets=[sock])
            finally:task.cancel()
        # Model loading runs on a worker thread that interpreter shutdown would wait for. Exit directly.
        code=0
        try:asyncio.run(run())
        except SystemExit as exc:code=exc.code if isinstance(exc.code,int) else 1
        except KeyboardInterrupt:code=130
        except BaseException:
            LOG.exception('The analyzer stopped')
            code=1
        finally:
            with contextlib.suppress(Exception):
                sys.stdout.flush();sys.stderr.flush()
            os._exit(code)
if __name__=='__main__':main()
