"""Checks for app.king. Synthetic cases always run; development samples run when cached.

Only public development screens are used: labeled .cache/phone-tv/label-*.jpg rows in
tests/king-dev.txt and a sparse frames87 stride whose king towers are all inactive.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import ROOT, king

PHONE = (17, 244, 523, 1041)     # arena bounds of the 720x1600 phone TV portrait
FRAMES87 = (56, 155, 484, 830)   # arena bounds of the TV Royale strip


class Stub:
    """Reads each glyph as the digit painted at its column; unknown columns score badly."""
    def __init__(self, at):
        self.at = at
    def read(self, g):
        for x, d in self.at.items():
            if abs(g.x - x) <= 2:
                return d, .02
        return 0, .9


def bar(fraction=.8, digits=(6, 4, 7, 7), white=False):
    """Paint a friendly king bar into a blank arena. Returns the image and glyph columns."""
    img = np.full((king.H, king.W, 3), (120, 140, 170), np.uint8)
    gold = (80, 200, 235)
    img[858:860, 247:355] = gold
    img[876:878, 247:355] = gold
    img[860:876, 249:353] = (60, 55, 60)
    end = 249 + round(104 * fraction)
    img[860:876, 249:end] = (250, 250, 250) if white else (235, 170, 60)
    at = {}
    x = 294 - (len(digits) * 12 - 2) // 2
    for d in digits:
        img[868:886, x - 2:x + 11] = (20, 20, 20)
        img[870:884, x:x + 9] = (235, 235, 235)
        at[x - 240] = d
        x += 12
    return img, at


def test_blank_and_uniform_frames_abstain():
    digits = Stub({})
    for value in (0, 128, 255):
        img = np.full((king.H, king.W, 3), value, np.uint8)
        view = np.full((1200, 540, 3), value, np.uint8)
        assert king.readings(img, digits, view, PHONE) == (None, None)
    assert king.friendly(np.zeros((10, 10, 3), np.uint8), digits) is None
    assert king.enemy(None, PHONE, digits) is None


def test_band_maps_arena_rows():
    view = np.zeros((1200, 540, 3), np.uint8)
    view[244:1041, 17:523] = 200
    strip = king.band(view, PHONE, -10, 10)
    assert strip.shape == (20, king.W, 3)
    assert strip[:8].max() == 0 and strip[12:, 2:-2].min() == 200


def test_synthetic_bar_reads_and_checks_fill():
    img, at = bar(.84)
    got = king.friendly(img, Stub(at))
    assert got is not None and got.hp == 6477 and abs(got.fraction - .84) < .05
    # A dropped leading digit is inconsistent with the visible fill.
    img, at = bar(.84, (7, 7))
    assert king.friendly(img, Stub(at)) is None
    # Without the gold frame, an inactive crown never produces a number.
    img, at = bar(.84)
    img[858:860] = img[876:878] = (120, 140, 170)
    assert king.friendly(img, Stub(at)) is None


def test_flash_requires_a_long_number():
    img, at = bar(.6, white=True)
    got = king.friendly(img, Stub(at))
    assert got is not None and got.hp == 6477 and got.fraction is None
    img, at = bar(.6, (8, 3), white=True)
    assert king.friendly(img, Stub(at)) is None


def dev_rows():
    for line in (ROOT / 'tests/king-dev.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            match, row, foe, own = line.split()
            yield match, int(row), None if foe == '-' else int(foe), None if own == '-' else int(own)


def load(path, bounds):
    from app.hud import portrait
    view = portrait(cv2.imread(str(path)))[0]
    x, y, r, b = bounds
    return view, cv2.resize(view[y:b, x:r], (king.W, king.H), interpolation=cv2.INTER_LINEAR)


@pytest.fixture(scope='module')
def digits():
    from app.digits import Digits
    return Digits()


def test_development_phone_samples(digits):
    rows = list(dev_rows())
    if not all((ROOT / f'.cache/phone-tv/label-{m}-{r}.jpg').exists() for m, r, _, _ in rows):
        pytest.skip('development samples are not cached')
    right = active = 0
    for match, row, foe, own in rows:
        view, img = load(ROOT / f'.cache/phone-tv/label-{match}-{row}.jpg', PHONE)
        for truth, seen in zip((foe, own), king.readings(img, digits, view, PHONE)):
            if truth is None:
                assert seen is None, (match, row)
                continue
            active += 1
            if seen is not None:
                assert seen.hp == truth, (match, row, truth, seen)
                right += 1
    assert active == 36 and right >= 32


def test_development_inactive_strip(digits):
    paths = sorted((ROOT / '.cache/frames87').glob('*.jpg'))[::40]
    if not paths:
        pytest.skip('development samples are not cached')
    for path in paths:
        view, img = load(path, FRAMES87)
        assert king.readings(img, digits, view, FRAMES87) == (None, None), path.name
