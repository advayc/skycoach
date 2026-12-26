"""Read the numeric health of an activated king tower.

An inactive king tower shows only a level crown. Once activated, the game draws a
gold framed bar beside the crown with the hit points as outlined, near-white digits.
The friendly bar sits at the bottom edge of the 568x896 normalized arena; the
digits overlap its lower frame. The enemy bar sits just above the arena top, so it
is sampled from the portrait view, mapped into arena coordinates. The digits are
above its frame.

Every reader abstains (returns None) unless it finds the frame and a centered,
confidently classified number consistent with the visible fill. Nothing is ever
derived from tower levels.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

from .digits import glyphs

W, H = 568, 896
# Columns well inside the bar frame. The crown sits left of 247, the frame ends near 354.
INNER = (256, 346)
FRIENDLY_ROWS = (836, 896)   # arena rows searched for the friendly frame
ENEMY_ROWS = (-60, 8)        # arena rows (negative is above the arena) for the enemy frame
MAX_HP = 9000


@dataclass(frozen=True, slots=True)
class King:
    hp: int
    fraction: float | None


def band(view, bounds, y0, y1):
    """Sample arena rows [y0, y1) from the portrait view, outside the arena when negative."""
    x, y, r, b = bounds
    sx = (r - x) / W
    sy = (b - y) / H
    m = np.float32([[1 / sx, 0, -x / sx], [0, 1 / sy, -(y + y0 * sy) / sy]])
    return cv2.warpAffine(view, m, (W, y1 - y0), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)


def _gold(cut):
    b, g, r = (cut[..., i].astype(np.int16) for i in range(3))
    return (g > 160) & (r > 200) & (b < 140) & (r - b > 95) & (r - g < 60)


def frame(cut):
    """Rows of the top and bottom gold frame lines, or None."""
    gold = _gold(cut[:, INNER[0]:INNER[1]])
    share = gold.mean(axis=1)
    rows = np.flatnonzero(share > .3)
    if len(rows) < 2:
        return None
    # Group adjacent rows into lines. The digits hide part of one line, so only
    # one of the pair must be continuous.
    lines = []
    for r in rows:
        if lines and r - lines[-1][-1] <= 1:
            lines[-1].append(r)
        else:
            lines.append([r])
    lines = [(float(np.mean(v)), float(share[v].max())) for v in lines if len(v) <= 4]
    for i, (top, a) in enumerate(lines):
        for bottom, b in lines[i + 1:]:
            if 15 <= bottom - top <= 22 and max(a, b) > .9 and _track(cut, round(top), round(bottom)):
                return round(top), round(bottom)
    return None


def _track(cut, top, bottom):
    """True when the rows between the lines look like a bar: team fill, dark track or flash."""
    inner = cut[top + 3:bottom - 2, INNER[0]:INNER[1]].astype(np.int16)
    if inner.shape[0] < 3:
        return False
    b, g, r = inner.transpose(2, 0, 1)
    blue = (b > 170) & (b - r > 60)
    pink = (r > 170) & (r - g > 60) & (b - g > 15)
    dark = inner.max(axis=2) < 115
    white = inner.min(axis=2) > 215
    # Digits cover part of the interior, so judge the clearest rows.
    good = (blue | pink | dark | white).mean(axis=1)
    return bool(np.sort(good)[-3:].mean() > .75)


def fill(cut, top, bottom, enemy):
    """Fraction of the bar interior covered by team-colored fill. None during flashes."""
    # Sample the half of the interior that the digits do not cover.
    rows = slice(bottom - 9, bottom - 3) if enemy else slice(top + 3, top + 9)
    inner = cut[rows, 247:354].astype(np.int16)
    if inner.shape[0] < 2:
        return None
    b, g, r = inner.transpose(2, 0, 1)
    on = ((r > 180) & (r - g > 70) & (b - g > 20)) if enemy else ((b > 180) & (b - r > 70))
    cols = on.mean(axis=0) > .5
    pts = np.flatnonzero(cols)
    if len(pts) < 3 or pts[0] > 8:
        return None
    gaps = np.flatnonzero(np.diff(pts) > 4)
    end = pts[gaps[0]] if len(gaps) else pts[-1]
    # The remainder must be the dark empty track, otherwise the bar is flashing or occluded.
    rest = inner[:, end + 3:-3]
    if rest.size and np.median(rest.max(axis=2)) > 150:
        return None
    return min(1., round(float((end + 1) / len(cols)), 3))


def number(cut, digits, y0, y1, center=294.):
    """Read a run of 1 to 4 outlined white digits centered near the bar."""
    roi = cut[max(0, y0):y1, 240:362]
    if roi.shape[0] < 10:
        return None
    white = cv2.merge([roi.min(axis=2)] * 3)
    choices = []
    for threshold in (150, 168, 186):
        chars = glyphs(white, (0, 0, roi.shape[1], roi.shape[0]), 10, 24, threshold)
        cache = {}
        def read(g):
            if id(g) not in cache:
                cache[id(g)] = digits.read(g)
            return cache[id(g)]
        for start, first in enumerate(chars):
            seq = [first]
            for nxt in chars[start + 1:]:
                if len(seq) >= 4:
                    break
                if abs(nxt.cy - first.cy) > 2.5 or abs(nxt.h - first.h) > 3:
                    continue
                if 0 <= nxt.x - (seq[-1].x + seq[-1].w) <= 5:
                    seq.append(nxt)
            mid = 240 + (first.x + seq[-1].x + seq[-1].w) / 2
            error = abs(mid - center)
            if error > 10:
                continue
            labels = [read(g) for g in seq]
            if max(l for _, l in labels) > .16 or labels[0][0] == 0:
                continue
            loss = sum(l for _, l in labels) / len(labels) + error * .006 + (4 - len(seq)) * .015
            val = int(''.join(str(d) for d, _ in labels))
            if loss < .14 and val < MAX_HP:
                choices.append((loss, val, len(seq)))
    if not choices:
        return None
    # Prefer the longest well-read run so a dropped leading digit never wins.
    longest = max(n for _, _, n in choices)
    best = min((c for c in choices if c[2] == longest), key=lambda c: c[0])
    agree = {v for _, v, n in choices if n == longest}
    return best[1] if len(agree) == 1 else None


def read_strip(cut, digits, enemy):
    """Find the bar in a strip of arena-scaled rows and read it. Returns King or None."""
    rows = frame(cut)
    if rows is None:
        return None
    top, bottom = rows
    if enemy:
        hp = number(cut, digits, top - 17, top + 6)
    else:
        hp = number(cut, digits, bottom - 12, bottom + 17)
    if hp is None:
        return None
    share = fill(cut, top, bottom, enemy)
    if share is None:
        # A flash or occlusion hides the fill. A short run could be a truncated number.
        if hp < 1000:
            return None
    elif share >= .08:
        # The implied maximum must be a plausible king tower total.
        if not 3500 <= hp / share <= 10500:
            return None
    elif hp > 900:
        return None
    return King(hp, share)


def friendly(img, digits, view=None, bounds=None):
    """Friendly king health, or None. Its digits can run past the arena bottom, so
    sample the portrait view when given, otherwise the normalized arena."""
    y0, y1 = FRIENDLY_ROWS
    if view is not None and bounds is not None and _valid(bounds):
        return read_strip(band(view, bounds, y0, y1 + 16), digits, False)
    if img is None or img.shape[:2] != (H, W):
        return None
    return read_strip(img[y0:y1], digits, False)


def enemy(view, bounds, digits):
    """Enemy king health from the portrait view and arena bounds, or None.
    The enemy readout sits above the arena, outside the normalized image."""
    if view is None or bounds is None or not _valid(bounds):
        return None
    y0, y1 = ENEMY_ROWS
    return read_strip(band(view, bounds, y0, y1), digits, True)


def _valid(bounds):
    x, y, r, b = bounds
    return r - x > 100 and b - y > 150


def readings(img, digits, view=None, bounds=None):
    """(enemy, friendly) King readings or None each. The enemy needs the view and bounds."""
    return enemy(view, bounds, digits), friendly(img, digits, view, bounds)
