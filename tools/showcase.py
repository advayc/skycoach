"""Record a short, captioned walkthrough of the replay coach."""
from __future__ import annotations

import subprocess
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from app import ROOT
from tools.ui_test import reader, wait_for


def main():
    output = ROOT / 'artifacts' / 'skycoach-demo.mp4'
    output.parent.mkdir(exist_ok=True)
    errors = []
    size = dict(width=1440, height=900)
    with TemporaryDirectory() as temp, reader(None) as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True)
        context = browser.new_context(viewport=size, record_video_dir=temp, record_video_size=size)
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(url, wait_until='domcontentloaded', timeout=90000)
        wait_for(page, '!document.getElementById("paper").hidden', timeout=90000)
        page.evaluate('''() => {
          const caption = document.createElement('p');
          caption.id = 'showcase-caption';
          caption.hidden = true;
          caption.style.cssText = 'position:fixed;inset:auto 0 0;padding:12px 20px;z-index:50;'
            + 'background:#101216;color:#f5f6f8;text-align:center;font:550 17px Inter,system-ui;';
          document.body.append(caption);
        }''')

        def caption(text, seconds):
            page.locator('#showcase-caption').evaluate('(el, text) => { el.hidden = false; el.textContent = text }', text)
            page.wait_for_timeout(seconds * 1000)

        expect(page.locator('#recap')).to_be_visible()
        page.locator('#demo').click()
        expect(page.locator('#aim')).to_be_visible()
        page.screenshot(path=output.with_suffix('.png'), animations='disabled')
        caption('Skycoach reviews Clash Royale replays using analysis saved on this Mac.', 4)
        page.locator('#play').click()
        caption('Play the footage to follow the recommended card, placement and reason.', 10)
        if not page.locator('#movie').evaluate('(v) => v.paused'):
            page.locator('#play').click()
        page.locator('.logline').filter(has_text='Bandit').last.click()
        expect(page.locator('#title')).to_have_text('Bandit')
        caption('Select any call in the timeline to jump straight to that frame.', 5)
        page.locator('[data-panel=opponent]').click()
        caption('Check which cards the opponent has revealed.', 4)
        page.locator('#recap').click()
        expect(page.locator('#menuTitle')).to_have_text('Recording review')
        caption('Review compares recommendations with the cards the player used.', 5)
        page.keyboard.press('Escape')
        page.locator('#demo').click()
        expect(page.locator('#aim')).to_be_visible()
        caption('Open demo to try this match, or import a recording to analyze on your Mac.', 4)
        video = page.video
        context.close()
        browser.close()
        if errors:
            raise RuntimeError('; '.join(errors))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video.path(), '-an', '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)], check=True)
    print(output)


if __name__ == '__main__':
    main()
