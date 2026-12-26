"""Record a captioned walkthrough of Skycoach from the real interface.

The first pass starts the local analyzer, drives the page in headless Chrome and
keeps the browser's own screencast frames with their timestamps. The second pass
adds the pointer, the caption band, the title and result cards, and encodes
1920 x 1080 H.264 at 30 frames per second.

Mirror mode uses a test sender. A headless browser cannot open iPhone Mirroring,
so public phone frames go through the same `receiveNative` calls the Mac app
makes. Nothing here connects to a device or a game.

    .venv/bin/python -m presentation.record             # record, then assemble
    .venv/bin/python -m presentation.record --assemble  # rebuild from the last take
"""
from __future__ import annotations
import argparse
import base64
import bisect
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from app import ROOT

HERE = ROOT/'presentation'
TAKE = ROOT/'.cache/demo/take'
CARDS = ROOT/'.cache/demo/cards'
OUT = HERE/'exports'
W, H, BAND, FPS = 1920, 1080, 120, 30
VIEW = dict(width=1600, height=800)
SCALE = 1.2  # 1600 x 800 CSS pixels -> 1920 x 960 frames
MEDIA = dict(practice=ROOT/'.cache/media/practice.mp4', phone=ROOT/'.cache/media/bridge.mp4',
             recording=ROOT/'.cache/extra/capture.mp4', mirror=ROOT/'.cache/extra/test.mp4')
INK = '#0a0e13'


# ---------------------------------------------------------------- recording

class Take:
    """Screencast frames, chapters, pointer path and mirror frames on one wall clock."""

    def __init__(self, page):
        if TAKE.exists():
            shutil.rmtree(TAKE)
        (TAKE/'frames').mkdir(parents=True)
        (TAKE/'feed').mkdir()
        self.page = page
        self.frames, self.chapters, self.pointer, self.clicks, self.feed, self.views = [], [], [], [], [], []
        self.x, self.y = VIEW['width']*.72, VIEW['height']*.55
        self.view = dict(VIEW)
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on('Page.screencastFrame', self.frame)
        self.cdp.send('Page.startScreencast', dict(format='jpeg', quality=92, everyNthFrame=1))
        self.mark_view()

    def frame(self, params):
        data = base64.b64decode(params['data'])
        name = f'{len(self.frames):06d}.jpg'
        (TAKE/'frames'/name).write_bytes(data)
        self.frames.append((params['metadata'].get('timestamp') or time.time(), name))
        try:
            self.cdp.send('Page.screencastFrameAck', dict(sessionId=params['sessionId']))
        except Exception:
            pass

    def wait(self, seconds):
        self.page.wait_for_timeout(int(seconds*1000))

    def chapter(self, step, title, note='', speed=1.):
        now = time.time()
        if self.chapters:
            self.chapters[-1]['end'] = now
        self.chapters.append(dict(step=step, title=title, note=note, start=now, speed=speed, layout='full'))
        print(f'{step:>2} {title}', flush=True)

    def mark_view(self):
        self.views.append((time.time(), dict(self.view)))

    def resize(self, width, height):
        self.page.set_viewport_size(dict(width=width, height=height))
        self.view = dict(width=width, height=height)
        self.x, self.y = width*.7, height*.6
        self.pointer.append((time.time(), self.x, self.y))
        self.mark_view()

    def move(self, x, y, seconds=.55):
        steps = max(2, int(seconds*30))
        x0, y0 = self.x, self.y
        for i in range(1, steps+1):
            k = i/steps
            k = k*k*(3-2*k)
            px, py = x0+(x-x0)*k, y0+(y-y0)*k
            self.page.mouse.move(px, py)
            self.pointer.append((time.time(), px, py))
            self.page.wait_for_timeout(int(1000*seconds/steps))
        self.x, self.y = x, y

    def point(self, target, click=True, seconds=.55, dx=.5, dy=.5):
        loc = self.page.locator(target) if isinstance(target, str) else target
        loc.scroll_into_view_if_needed()
        box = loc.bounding_box()
        if not box:
            raise RuntimeError(f'Not visible: {target}')
        self.move(box['x']+box['width']*dx, box['y']+box['height']*dy, seconds)
        if click:
            self.wait(.12)
            self.clicks.append((time.time(), self.x, self.y))
            self.page.mouse.click(self.x, self.y)

    def send_frame(self, jpeg: bytes):
        name = f'{len(self.feed):05d}.jpg'
        (TAKE/'feed'/name).write_bytes(jpeg)
        self.feed.append((time.time(), name))
        self.page.evaluate("v=>window.receiveNative('frame',v)", base64.b64encode(jpeg).decode('ascii'))

    def close(self):
        self.chapters[-1]['end'] = time.time()
        self.cdp.send('Page.stopScreencast')
        self.wait(.3)
        (TAKE/'take.json').write_text(json.dumps(dict(
            frames=self.frames, chapters=self.chapters, pointer=self.pointer, clicks=self.clicks,
            feed=self.feed, views=self.views, scale=SCALE), indent=1))


def phone_frames(path: Path, start: float, seconds: float, hz: float):
    """JPEG frames as Capture.swift would send them: at most 1560 px tall, quality 0.92."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {path}')
    out = []
    for i in range(int(seconds*hz)):
        cap.set(cv2.CAP_PROP_POS_MSEC, (start+i/hz)*1000)
        ok, img = cap.read()
        if not ok:
            break
        f = min(1., 1560/img.shape[0])
        img = cv2.resize(img, (int(img.shape[1]*f)//2*2, int(img.shape[0]*f)//2*2), interpolation=cv2.INTER_AREA)
        out.append(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    cap.release()
    return out


def until(page, condition, timeout=60):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if page.evaluate(condition):
            return
        page.wait_for_timeout(80)
    raise AssertionError(condition)


def record():
    from playwright.sync_api import sync_playwright
    from tools.ui_test import reader

    missing = [str(p) for p in MEDIA.values() if not p.is_file()]
    if missing:
        raise SystemExit('Missing local footage: '+', '.join(missing)+
                         '\nRun .venv/bin/python -m tools.restore --examples and tools.player_samples first.')
    mirror = phone_frames(MEDIA['mirror'], 12., 13., 6.)
    errors = []
    with reader(None) as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        context = browser.new_context(viewport=VIEW, device_scale_factor=SCALE, color_scheme='dark')
        origin = url.rstrip('/')

        def local_only(route):
            u = route.request.url
            if u.startswith(origin) or u.startswith(('data:', 'blob:')):
                return route.continue_()
            errors.append('blocked '+u)
            return route.abort()
        context.route('**/*', local_only)
        page = context.new_page()
        page.on('pageerror', lambda e: errors.append(str(e)))
        # The Mac app's bridge, as in tools/ui_test.py. Messages are kept, not acted on.
        page.add_init_script('''
            window.eventsFromPage = [];
            window.skyPreferences = {};
            window.webkit = {messageHandlers:{coach:{postMessage(x){window.eventsFromPage.push(x)}}}};
        ''')
        page.goto(url, wait_until='domcontentloaded', timeout=90000)
        until(page, "!document.querySelector('#paper').hidden && document.querySelector('#clock').innerText[0]!=='–'", 120)
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(800)
        t = Take(page)
        q = page.locator

        t.chapter(1, 'Open Skycoach. It starts on a public practice replay.',
                  'The call, its tile and the four cards in hand sit beside the frame.')
        t.wait(3.2)
        t.move(820, 300)
        t.wait(.8)

        t.chapter(2, 'Press play. The coach reads the clock, elixir and every card in hand.',
                  'Each call names a card, a tile and a reason. This replay uses its saved analysis.')
        t.point('#play')
        t.wait(9.5)

        t.chapter(3, 'Mark detected troops to see what the field reader found.',
                  'Boxes show each unit and side. Health bars and tower health feed the same state.')
        t.point('#markers')
        t.wait(7.5)

        t.chapter(4, 'Every call stays in the timeline. Click one to jump to its frame.')
        t.point('#play')
        t.wait(.6)
        t.point(q('.logline').nth(1))
        until(page, '!movie.seeking')
        t.wait(2.4)
        t.point(q('.logline').nth(4))
        until(page, '!movie.seeking')
        t.wait(2.6)

        t.chapter(5, 'Opponent: cards seen so far, likely hidden cards and their next play.',
                  'Arena lists the units and sides the reader detected in this frame.')
        t.point('[data-panel=opponent]')
        t.wait(4.2)
        t.point('[data-panel=field]')
        t.wait(3.6)
        t.point('[data-panel=calls]')
        t.wait(.6)

        t.chapter(6, 'Review compares each suggestion with the card the player used.',
                  'A different choice marks a moment to review. It does not grade the player.')
        t.point('#recap')
        t.wait(4.5)
        page.keyboard.press('Escape')
        t.wait(.8)

        t.chapter(7, 'Phone footage works too: a tall replay with a Golden Knight deck.')
        t.point('#sources')
        t.wait(1.0)
        t.point(q('#menu button').filter(has_text='Golden Knight vs.'))
        until(page, "document.getElementById('fileName').innerText.includes('Golden Knight') && document.getElementById('clock').innerText[0]!=='–'", 60)
        t.wait(1.2)
        t.point('#play')
        t.wait(8.5)
        t.point('#play')
        t.wait(.5)

        t.chapter(8, 'Import your own recording. Fresh analysis runs on the Mac.',
                  'Player-view footage from a public phone recording. No frame leaves the computer.')
        t.point('#importButton', click=False)
        t.wait(.3)
        q('#file').set_input_files(str(MEDIA['recording']))
        until(page, "document.getElementById('fileName').innerText.includes('capture') && !document.getElementById('play').disabled", 60)
        t.wait(.8)
        t.point('#play')
        t.wait(10.5)
        t.point('#play')
        t.wait(.5)

        t.chapter(9, 'Scan all builds a timeline for the whole recording.', 'Four frames per second. Shown at 3× speed.', speed=3.)
        t.point('#scan')
        until(page, "document.getElementById('menu').open", 20)
        until(page, "!document.getElementById('menu').open", 300)
        t.wait(.8)
        t.chapter(9, 'Scan all builds a timeline for the whole recording.', 'Review then lines the calls up with the plays it detected.')
        t.point('#recap')
        t.wait(4.5)
        page.keyboard.press('Escape')
        t.wait(.6)

        t.chapter(10, 'Deck: P.E.K.K.A Bridge Spam is the default. Any card can be swapped.',
                  'Evolution and hero forms are set per slot, or read from a deck screenshot.')
        t.point('nav a[href="#deck"]')
        t.wait(2.2)
        t.point('#query')
        page.keyboard.type('hog', delay=90)
        t.wait(1.0)
        t.point(q('#library button').filter(has_text='Hog Rider'))
        t.wait(1.6)
        t.point('#resetDeck')
        t.wait(1.2)
        t.point('#useDeck')
        t.wait(1.0)

        t.chapter(11, 'Mirror iPhone: choose the iPhone Mirroring window and coach the live game.',
                  'Test sender: public phone frames stand in for the window, at 6 frames per second.')
        t.point('#mirrorButton')
        t.wait(1.4)
        t.point(page.get_by_role('button', name='Choose window', exact=True))
        page.evaluate("window.receiveNative('connected','')")
        for jpeg in mirror[:48]:
            t.send_frame(jpeg)
            t.wait(1/6)

        t.chapter(12, 'Float the coach beside iPhone Mirroring.',
                  'A compact panel keeps the call, hand and controls on top.')
        t.chapters[-1]['layout'] = 'float'
        t.point('#float')
        t.resize(440, 478)
        for jpeg in mirror[48:]:
            t.send_frame(jpeg)
            t.wait(1/6)

        t.chapter(13, 'Stop ends capture. Skycoach never sends taps or swipes to the game.')
        t.point('#stop')
        t.resize(**VIEW)
        t.wait(2.2)

        t.chapter(14, 'Benchmarks: every number in this demo, with its limits.',
                  'Recognition, forecasts, response time and simulated matches are measured separately.')
        t.point('nav a[href="#results"]')
        t.wait(2.0)
        t.move(960, 520, .4)
        for _ in range(46):
            page.mouse.wheel(0, 70)
            t.wait(.3)
        t.wait(1.0)
        t.close()
        sent = page.evaluate('eventsFromPage.map(x=>x.command)')
        browser.close()
    if errors:
        raise SystemExit('Page errors: '+'; '.join(errors[:5]))
    print('Recorded', len(t.frames), 'frames;', 'native messages', sorted(set(sent)), flush=True)


# ---------------------------------------------------------------- cards

FONTS = ROOT/'web/fonts'


def font_face():
    def data(name):
        return base64.b64encode((FONTS/name).read_bytes()).decode('ascii')
    return (f"@font-face{{font-family:Inter;font-weight:100 900;src:url(data:font/ttf;base64,{data('Inter.ttf')})}}"
            f"@font-face{{font-family:Barlow;font-weight:700;src:url(data:font/ttf;base64,{data('BarlowSemiCondensed-Bold.ttf')})}}")


MARK = (ROOT/'web/mark.svg').read_text()
STYLE = '''
*{box-sizing:border-box;margin:0}
body{width:1920px;height:1080px;background:#0e1319;color:#f2f5f7;font:28px/1.4 Inter,sans-serif;overflow:hidden;
     font-variant-numeric:tabular-nums}
.pad{position:absolute;inset:0;padding:120px 150px;display:flex;flex-direction:column}
.brand{display:flex;align-items:center;gap:18px;font:700 44px/1 Inter;letter-spacing:-.02em}
.brand svg{width:58px;height:58px}
h1{font:700 104px/1.0 Barlow,Inter;letter-spacing:-.02em;margin-top:auto}
h2{font:700 72px/1.05 Barlow,Inter;letter-spacing:-.015em}
.lede{color:#aab7c4;font-size:34px;max-width:1380px;margin-top:30px}
.foot{color:#96a5b6;font-size:24px;margin-top:auto;display:flex;gap:40px}
.aqua{color:#6ce6d2}
.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:28px;margin-top:70px}
.box{background:#171e26;border:1px solid #2c3540;border-radius:14px;padding:34px 32px;min-height:330px;position:relative}
.box b{display:block;font:700 40px/1.1 Barlow,Inter;margin:14px 0 16px}
.box span{color:#aab7c4;font-size:25px;line-height:1.45}
.box i{font-style:normal;color:#6ce6d2;font:600 22px/1 Inter;letter-spacing:.08em;text-transform:uppercase}
.box:not(:last-child)::after{content:'';position:absolute;right:-24px;top:50%;width:20px;height:2px;background:#6ce6d2}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin-top:56px}
.stat{background:#171e26;border:1px solid #2c3540;border-radius:14px;padding:30px 32px}
.stat b{display:block;font:700 66px/1 Barlow,Inter;color:#6ce6d2}
.stat .of{color:#f2f5f7;font:600 26px/1.3 Inter;margin-top:14px}
.stat span{display:block;color:#96a5b6;font-size:22px;line-height:1.4;margin-top:8px}
.warn{color:#ffcb86}
ul{margin-top:44px;padding-left:0;list-style:none;font-size:32px;line-height:1.5}
li{padding:14px 0;border-bottom:1px solid #2c3540}
code{font:500 29px/1 ui-monospace,Menlo,monospace;color:#6ce6d2}
.band{width:1920px;height:120px;background:#0a0e13;border-top:1px solid #232c36;display:flex;align-items:center;
      padding:0 64px;gap:28px}
.num{flex:none;width:58px;height:58px;border-radius:50%;background:#6ce6d2;color:#092b29;font:700 28px/58px Inter;
     text-align:center}
.text b{display:block;font:600 33px/1.25 Inter;letter-spacing:-.005em}
.text span{display:block;color:#aab7c4;font-size:24px;line-height:1.35;margin-top:4px}
'''


def page_html(body):
    return f'<!doctype html><html><head><style>{font_face()}{STYLE}</style></head><body>{body}</body></html>'


def pct(a, b):
    return f'{100*a/b:.1f}%' if b else '—'


def facts():
    """Numbers for the result card, read from the same files as the Benchmarks screen."""
    d = json.loads((ROOT/'reports/dashboard.json').read_text())
    p, m, t, a = d['perspective'], d['modern']['coach'], d['turns']['heldout']['all'], d['forecast']['4']
    decks = d['decks']
    sims = {s['opponent']: s for s in d['sim'].get('coach-final', [])}
    lat = d.get('latency')
    out = [
        (pct(p['correct'], p['slots']), f"{p['correct']} of {p['slots']} hand slots read",
         f"{p['frames']} fresh player-view frames; clock {p['clock']}/{p['frames']}, elixir {p['mana']}/{p['mana_known']}"),
        (f"{decks['exact']}/{decks['sides']}", 'whole decks recovered',
         f"{decks['videos']} public replays covering {decks['unique']} different cards"),
        (pct(m['correct'], m['strong']), f"{m['correct']} of {m['strong']} units and sides found",
         'Moving troops are the weakest reading. Check the marked tile before playing.'),
        (pct(t['hits'], t['examples']), "opponent's next card, first guess",
         f"{pct(t['top3'], t['examples'])} in the top three; repeating the cycle scores {pct(t['cycle_hits'], t['examples'])}"),
        (pct(a['hits'], a['sides']), 'hidden deck card, best guess after four reveals',
         f"The most popular unseen card scores {pct(a['popular_hits'], a['sides'])}"),
    ]
    if lat:
        out.append((f"{lat['p50']:.0f} ms", f"median from frame to call on an {lat.get('chip', 'Apple silicon Mac')}",
                    f"95th percentile {lat['p95']:.0f} ms over {lat['n']} frames from two replays"))
    if sims.get('scripted') and sims.get('kylmaro'):
        s, k = sims['scripted'], sims['kylmaro']
        out.append((f"{s['wins']}/{s['n']}", 'simulated wins vs. the scripted bot',
                    f"Against the learned Kylmaro bot: {k['wins']}/{k['n']}. 0.5 s delay, simulator observations."))
    return out[:6]


def make_cards(browser, take):
    CARDS.mkdir(parents=True, exist_ok=True)
    page = browser.new_page(viewport=dict(width=W, height=H), device_scale_factor=1)

    def shoot(name, body, size=(W, H)):
        page.set_viewport_size(dict(width=size[0], height=size[1]))
        page.set_content(page_html(body))
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(150)
        page.screenshot(path=str(CARDS/name), clip=dict(x=0, y=0, width=size[0], height=size[1]))
    shoot('title.png', f'''<div class="pad">
      <div class="brand">{MARK}Skycoach</div>
      <h1>A real-time Clash Royale coach<br>that runs on your Mac</h1>
      <p class="lede">It watches iPhone Mirroring or a recording, reads the hand, elixir, clock and troops,
      tracks both decks and suggests the next card and tile. Advice only, processed on the Mac.</p>
      <div class="foot"><span>Demo recorded from the app with public replay footage</span>
      <span class="aqua">Advice only · no game inputs</span></div></div>''')
    shoot('how.png', f'''<div class="pad">
      <div class="brand">{MARK}How it works</div>
      <div class="flow">
       <div class="box"><i>1 · Capture</i><b>Screen</b><span>The iPhone Mirroring window at up to 12 frames per
         second, or any recording.</span></div>
       <div class="box"><i>2 · Read</i><b>Reader</b><span>Hand, next card, elixir and clock, troops and sides,
         health bars and tower health, with Core ML on Apple silicon.</span></div>
       <div class="box"><i>3 · Track</i><b>Match state</b><span>Both decks and the card cycle, the opponent’s
         likely hidden cards and their next play.</span></div>
       <div class="box"><i>4 · Decide</i><b>Coach</b><span>The public Plan C policy, split into card and
         placement heads, picks a card and tile. Checks drop any call the visible hand, elixir or placement rules don’t allow.</span></div>
      </div>
      <p class="lede" style="margin-top:56px">Each call shows the card, the tile and a short reason, with an
      optional spoken cue. Stale frames are dropped so advice never queues up.</p></div>''')
    stats = ''.join(f'<div class="stat"><b>{n}</b><div class="of">{t}</div><span>{s}</span></div>' for n, t, s in facts())
    shoot('results.png', f'''<div class="pad">
      <div class="brand">{MARK}What was measured</div>
      <div class="grid">{stats}</div>
      <p class="lede" style="margin-top:40px;font-size:27px">Replay and simulator tests on public footage.
      <span class="warn">Not yet tested in a live iPhone Mirroring session or as a win rate in real matches.</span></p></div>''')
    shoot('run.png', f'''<div class="pad">
      <div class="brand">{MARK}Try it</div>
      <ul>
       <li>Open <code>dist/Skycoach.app</code> on an Apple silicon Mac</li>
       <li>Or build it: <code>bash tools/setup.sh</code></li>
       <li>Re-run the benchmarks: <code>bash tools/setup_simulator.sh</code> · <code>docs/SIMULATION.md</code></li>
       <li>Source: <code>github.com/advayc/skycoach</code> (private)</li>
      </ul>
      <p class="lede" style="margin-top:50px">Use coaching only where it is allowed. Supercell can penalize
      third-party assistance that gives an unfair advantage in competitive matches.</p></div>''')
    for i, c in enumerate(take['chapters']):
        note = f'<span>{c["note"]}</span>' if c['note'] else ''
        shoot(f'band{i:02d}.png', f'<div class="band"><div class="num">{c["step"]}</div>'
              f'<div class="text"><b>{c["title"]}</b>{note}</div></div>', (W, BAND))
    shoot('mirror-label.png', '<div style="width:600px;height:56px;display:flex;align-items:center;gap:12px;'
          'font:600 24px Inter;color:#aab7c4"><span style="width:12px;height:12px;border-radius:50%;'
          'background:#6ce6d2"></span>iPhone Mirroring (test frames)</div>', (600, 56))
    page.close()


# ---------------------------------------------------------------- assembly

def pointer_image():
    size = 34
    img = np.zeros((size, size, 4), np.uint8)
    pts = np.array([[3, 2], [3, 27], [10, 21], [15, 31], [20, 29], [15, 19], [24, 19]], np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255, 255), lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (19, 14, 10, 255), 2, lineType=cv2.LINE_AA)
    return img


def blend(dst, src, x, y):
    """Alpha-blend a BGRA image onto a BGR canvas at x, y, clipped to the canvas."""
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x+w, dst.shape[1]), min(y+h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    s = src[y0-y:y1-y, x0-x:x1-x]
    a = s[..., 3:4].astype(np.float32)/255
    d = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (s[..., :3]*a+d*(1-a)).astype(np.uint8)


class Frames:
    """Most recent screencast or mirror frame at a wall-clock time, decoded once."""

    def __init__(self, entries, folder):
        self.t = [e[0] for e in entries]
        self.names = [e[1] for e in entries]
        self.folder = folder
        self.cache = (None, None)

    def at(self, t):
        i = max(0, bisect.bisect_right(self.t, t)-1)
        if not self.names:
            return None
        if self.cache[0] != i:
            self.cache = (i, cv2.imread(str(self.folder/self.names[i])))
        return self.cache[1]


def fit(img, box_w, box_h):
    f = min(box_w/img.shape[1], box_h/img.shape[0])
    if abs(f-1) < 1e-3:
        return img, 1.
    return cv2.resize(img, (round(img.shape[1]*f), round(img.shape[0]*f)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC), f


def assemble(output: Path):
    from playwright.sync_api import sync_playwright
    take = json.loads((TAKE/'take.json').read_text())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        make_cards(browser, take)
        browser.close()
    read = lambda n, flag=cv2.IMREAD_COLOR: cv2.imread(str(CARDS/n), flag)
    bands = [read(f'band{i:02d}.png') for i in range(len(take['chapters']))]
    label = cv2.cvtColor(read('mirror-label.png'), cv2.COLOR_BGR2BGRA)
    shots = Frames(take['frames'], TAKE/'frames')
    feed = Frames(take['feed'], TAKE/'feed')
    views = take['views']
    pt = take['pointer']
    pt_t = [p[0] for p in pt]
    clicks = take['clicks']
    arrow = pointer_image()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.partial.mp4')
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-threads', '4',
                           '-metadata', 'title=Skycoach demo', str(tmp)], stdin=subprocess.PIPE)
    timeline = []
    written = 0

    def put(img):
        nonlocal written
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
        written += 1

    def card(name, seconds, fade=.35):
        img = read(name)
        n = round(seconds*FPS)
        k = max(1, round(fade*FPS))
        timeline.append(dict(kind='card', name=name, start=round(written/FPS, 2), seconds=seconds))
        for i in range(n):
            a = min(1., (i+1)/k, (n-i)/k)
            put((img*a).astype(np.uint8) if a < 1 else img)

    def view_at(t):
        v = views[0][1]
        for when, size in views:
            if when <= t:
                v = size
        return v

    def pointer_at(t):
        if not pt or t < pt_t[0]:
            return None
        i = bisect.bisect_right(pt_t, t)-1
        return pt[i][1], pt[i][2]

    def compose(t, chapter_index, fade_in):
        c = take['chapters'][chapter_index]
        canvas = np.full((H, W, 3), (25, 19, 14), np.uint8)
        shot = shots.at(t)
        v = view_at(t)
        if c['layout'] == 'float' and v['width'] < VIEW['width']:
            phone = feed.at(t)
            if phone is not None:
                p, _ = fit(phone, 720, 900)
                px, py = 360-p.shape[1]//2+180, (H-BAND-p.shape[0])//2+20
                canvas[py:py+p.shape[0], px:px+p.shape[1]] = p
                cv2.rectangle(canvas, (px-1, py-1), (px+p.shape[1], py+p.shape[0]), (64, 53, 44), 1)
                blend(canvas, label, px, py-50)
            s, f = fit(shot, 860, 900)
            ox, oy = 1050, (H-BAND-s.shape[0])//2
            canvas[oy:oy+s.shape[0], ox:ox+s.shape[1]] = s
            cv2.rectangle(canvas, (ox-1, oy-1), (ox+s.shape[1], oy+s.shape[0]), (210, 230, 108), 2)
            scale = f*shot.shape[1]/v['width']
        else:
            s, f = fit(shot, W, H-BAND)
            ox, oy = (W-s.shape[1])//2, (H-BAND-s.shape[0])//2
            canvas[oy:oy+s.shape[0], ox:ox+s.shape[1]] = s
            scale = f*shot.shape[1]/v['width']
        at = pointer_at(t)
        if at:
            x, y = ox+at[0]*scale, oy+at[1]*scale
            for when, cx, cy in clicks:
                age = t-when
                if 0 <= age < .45:
                    r = int(14+26*age/.45)
                    a = 1-age/.45
                    ring = canvas.copy()
                    cv2.circle(ring, (int(ox+cx*scale), int(oy+cy*scale)), r, (210, 230, 108), 3, cv2.LINE_AA)
                    canvas = cv2.addWeighted(ring, a, canvas, 1-a, 0)
            blend(canvas, arrow, int(x)-3, int(y)-2)
        band = bands[chapter_index]
        if fade_in < 1 and chapter_index > 0:
            band = cv2.addWeighted(band, fade_in, bands[chapter_index-1], 1-fade_in, 0)
        canvas[H-BAND:] = band
        return canvas

    card('title.png', 5.0)
    card('how.png', 8.0)
    for i, c in enumerate(take['chapters']):
        start, end, speed = c['start'], c['end'], c['speed']
        n = int((end-start)/speed*FPS)
        timeline.append(dict(kind='step', step=c['step'], title=c['title'], start=round(written/FPS, 2),
                             seconds=round(n/FPS, 2), speed=speed))
        for k in range(n):
            img = compose(start+k*speed/FPS, i, min(1., k/8))
            put((img*((k+1)/10)).astype(np.uint8) if i == 0 and k < 9 else img)
    card('results.png', 9.0)
    card('run.png', 6.0)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit('ffmpeg failed')
    tmp.replace(output)
    chapters = output.with_suffix('.json')
    chapters.write_text(json.dumps(dict(video=output.name, fps=FPS, frames=written,
                                        seconds=round(written/FPS, 2), timeline=timeline), indent=1)+'\n')
    print('Wrote', output, round(written/FPS, 1), 's', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assemble', action='store_true', help='Rebuild the video from the last take')
    ap.add_argument('--out', type=Path, default=OUT/'skycoach-demo.mp4')
    args = ap.parse_args()
    if not args.assemble:
        record()
    assemble(args.out)


if __name__ == '__main__':
    main()
