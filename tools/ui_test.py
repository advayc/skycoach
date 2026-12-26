"""Local end-to-end checks. The mirror fixture supplies an actual public phone frame.

This tests the web/native protocol and the real inference service. It does not choose
a system window, interact with a game, authenticate to iCloud, or claim device QA.
"""
from __future__ import annotations
import argparse
import base64
import csv
import json
import time
import subprocess
import sys
import cv2
from contextlib import contextmanager
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

from app import ROOT

@contextmanager
def reader(url):
    if url:
        yield url
        return
    proc=subprocess.Popen([sys.executable,'-u','-m','app.server'],cwd=ROOT,stdout=subprocess.PIPE,text=True)
    try:
        while True:
            line=proc.stdout.readline()
            if not line:raise RuntimeError('Reader exited before startup')
            if line.startswith('SKYCOACH '):
                yield line.strip().split()[-1]
                break
    finally:
        proc.terminate()
        proc.wait(timeout=30)

def wait_for(page,condition,timeout=40000):
    # Playwright's wait_for_function uses page eval. Leave the app's strict CSP intact.
    until=time.monotonic()+timeout/1000
    while time.monotonic()<until:
        if page.evaluate(condition):return
        page.wait_for_timeout(70)
    raise AssertionError((condition,page.locator('body').inner_text()[:380]))

def load(browser,url,errors,emulate=False):
    page=browser.new_page(viewport={'width':1300,'height':780},accept_downloads=True)
    page.on('pageerror',lambda e:errors.append(str(e)))
    if emulate:
        page.add_init_script('''
        window.eventsFromPage = [];
        window.skyPreferences = {};
        window.webkit = {messageHandlers:{coach:{postMessage(x){window.eventsFromPage.push(x)}}}};
        ''')
    page.set_default_timeout(40000)
    page.goto(url,wait_until='domcontentloaded',timeout=90000)
    wait_for(page,"!document.querySelector('#paper').hidden && document.querySelector('#clock').innerText.includes(':') && document.querySelector('#clock').innerText[0]!=='–'",timeout=90000)
    return page

def smoke(page,deck_image):
    p=page
    get=lambda name:p.locator('#'+name)
    enter=lambda name:get(name).click()
    def import_file(name):
        get('file').set_input_files(str(ROOT/'.cache'/name))
        expect(get('fileName')).to_have_text(Path(name).name)
    print('Opening',get('title').inner_text(),get('clock').inner_text(),flush=True)
    assert p.locator('.logline').count()>10
    enter('recap')
    expect(get('menuTitle')).to_have_text('Recording review')
    expect(get('menuBody')).to_contain_text('Plays detected')
    assert p.locator('#menuBody button.full').count()>=1
    p.locator('#menuBody button.full').last.click()
    wait_for(p,'!movie.seeking')
    expect(get('menu')).to_be_hidden()
    enter('play')
    wait_for(p,"!document.getElementById('movie').paused")
    enter('play')
    assert p.evaluate("movie.paused")
    p.locator('.logline').nth(2).click()
    wait_for(p,'!movie.seeking')
    expect(p.locator('.logline.now')).to_have_count(1)
    p.locator('[data-panel=opponent]').click()
    expect(get('opponent')).to_contain_text('Seen so far')
    p.locator('[data-panel=field]').click()
    expect(get('field')).to_contain_text('Detected units')
    p.locator('[data-panel=calls]').click()
    enter('markers')
    expect(get('markers')).to_have_attribute('aria-pressed','true')
    enter('expand')
    expect(p.locator('.screen.enlarged')).to_have_count(1)
    p.keyboard.press('Escape')
    enter('calibrate')
    expect(get('crop')).to_be_visible()
    enter('cropReset')
    p.keyboard.press('Escape')
    enter('sources')
    bridge=p.locator('#menu button').filter(has_text='Golden Knight vs.')
    if bridge.count():
        bridge.click()
        expect(get('fileName')).to_contain_text('Golden Knight')
        wait_for(p,"document.getElementById('clock').innerText[0]!=='–'")
        print('Second source',get('title').inner_text(),flush=True)
    else:p.keyboard.press('Escape')
    import_file('phone/1.jpg')
    expect(get('clock')).to_have_text('1:13')
    expect(get('elixir')).to_have_text('6')
    assert p.locator('#hand .name').all_text_contents()==['Tesla','The Log','Valkyrie','Fireball','Bats']
    print('Phone frame OK',flush=True)
    import_file('test-video.mp4')
    expect(get('scan')).to_be_visible()
    enter('play')
    wait_for(p,"movie.currentTime>.3 && document.getElementById('clock').innerText[0]!=='–'")
    enter('play')
    print('Movie',get('clock').inner_text(),get('title').inner_text(),flush=True)
    enter('scan')
    expect(get('menuTitle')).to_have_text('Scanning recording')
    p.keyboard.press('Escape')
    expect(get('menu')).to_be_hidden()
    expect(get('scan')).to_be_visible()
    t=time.monotonic()
    enter('sources')
    p.locator('#menu button').filter(has_text='Scan full recording').click()
    expect(get('menuTitle')).to_have_text('Scanning recording')
    expect(get('menu')).to_be_hidden(timeout=120000)
    print('Scan',round(time.monotonic()-t,2),'s',get('engine').inner_text(),get('notice').text_content(),flush=True)
    expect(get('engine')).to_contain_text('60 frames')
    expect(get('scan')).to_be_hidden()
    expect(get('recap')).to_be_visible()
    enter('recap')
    expect(get('menuBody')).to_contain_text('Same card as the coach')
    p.keyboard.press('Escape')
    assert p.locator('.logline').count()>=2
    for i in [1,0,-1]:
        a=p.locator('.logline').nth(i)
        label=a.locator('b').inner_text()
        a.click()
        wait_for(p,'!movie.seeking')
        expect(get('title')).to_have_text(label)
    with p.expect_download() as result:enter('export')
    with open(result.value.path(),newline='') as file:
        rows=list(csv.reader(file))
    assert len(rows)==p.locator('.logline').count()+1
    assert len(set(map(len,rows)))==1
    p.locator('nav a[href="#deck"]').click()
    expect(get('deck')).to_be_visible()
    expect(get('avg')).to_have_text('3.8')
    assert get('library').locator('button').count()==124
    get('query').fill('hog rid')
    p.locator('#library button').filter(has_text='Hog Rider').click()
    expect(get('deckList').locator('li').first).to_contain_text('Hog Rider')
    assert get('library').locator('button:disabled').count()==8
    if deck_image:
        get('deckFile').set_input_files(str(deck_image))
        expect(get('notice')).to_contain_text('Read eight cards.')
    else:enter('resetDeck')
    expect(get('deckList').locator('li').first).to_contain_text('P.E.K.K.A')
    expect(get('deckList').locator('li').nth(1)).to_contain_text('Electro Wizard')
    assert get('deckList').locator('select').nth(0).input_value()=='evo'
    assert get('deckList').locator('select').nth(1).input_value()=='hero'
    enter('useDeck')
    expect(get('coach')).to_be_visible()
    expect(get('scan')).to_be_visible()
    p.locator('nav a[href="#results"]').click()
    expect(get('report')).to_contain_text('Match clock')
    with p.expect_download() as bench:enter('downloadReport')
    assert bench.value.path().stat().st_size>300
    enter('demo')
    expect(get('coach')).to_be_visible()
    expect(get('engine')).to_have_text('Demo replay with saved analysis')
    expect(get('calls')).to_be_visible()
    expect(get('recap')).to_be_visible()
    for width in (820, 390, 320):
        p.set_viewport_size({'width':width,'height':780})
        assert p.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert get('paper').bounding_box()['height']>250
    print('Deck, actual scans, cue jumps and two CSV exports OK',flush=True)
    p.close()

def fixture(page):
    p=page
    get=lambda name:p.locator('#'+name)
    get('listen').click()
    get('mirrorButton').click()
    p.get_by_role('button',name='Choose window',exact=True).click()
    assert p.evaluate("eventsFromPage.some(x=>x.command==='pick')")
    p.evaluate("window.receiveNative('connected','')")
    source=cv2.imread(str(ROOT/'.cache/phone/1.jpg'))
    shot=base64.b64encode(cv2.imencode('.jpg',source,[cv2.IMWRITE_JPEG_QUALITY,92])[1]).decode('ascii')
    p.evaluate("value=>window.receiveNative('frame',value)",shot)
    expect(get('clock')).to_have_text('1:13')
    expect(get('stop')).to_be_visible()
    get('float').click()
    p.set_viewport_size({'width':440,'height':450})
    expect(p.locator('body')).to_have_class('floating')
    expect(get('stage')).to_be_hidden()
    expect(get('hand')).to_be_visible()
    expect(get('stop')).to_be_visible()
    assert p.evaluate("eventsFromPage.some(x=>x.command==='float'&&x.value===true)")
    get('float').click()
    p.set_viewport_size({'width':1300,'height':780})
    expect(get('stage')).to_be_visible()
    assert p.evaluate("eventsFromPage.some(x=>x.command==='float'&&x.value===false)")
    get('play').click()
    assert p.evaluate("eventsFromPage.some(x=>x.command==='pause'&&x.value===true)")
    get('play').click()
    p.evaluate("value=>window.receiveNative('frame',value)",shot)
    expect(get('clock')).to_have_text('1:13')
    get('stop').click()
    expect(get('paper')).to_be_hidden()
    assert p.evaluate("eventsFromPage.some(x=>x.command==='stop')&&eventsFromPage.some(x=>x.command==='speak')&&eventsFromPage.some(x=>x.command==='quiet')")
    p.evaluate("value=>window.receiveNative('frame',value)",shot)
    expect(get('paper')).to_be_hidden()
    print('Mirroring and voice protocol OK with a test sender',flush=True)
    p.close()

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--url')
    arg.add_argument('--deck-image',type=Path)
    opts=arg.parse_args()
    expect.set_options(timeout=30000)
    errors=[]
    with reader(opts.url) as url,sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True)
        smoke(load(browser,url,errors),opts.deck_image)
        fixture(load(browser,url,errors,True))
        browser.close()
    assert not errors,errors
    print('UI integration checks passed.')

if __name__=='__main__':main()
