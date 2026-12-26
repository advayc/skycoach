import numpy as np
import pytest

import app.digits as module
from app.digits import Digits, Glyph


@pytest.mark.parametrize('center', [35, 48])
def test_tv_elixir_reads_both_hud_offsets(monkeypatch, center):
    glyph = Glyph(round(center - 7.5), 1119, 15, 18, np.zeros((20, 16), np.uint8))
    digits = object.__new__(Digits)
    digits.read = lambda _: (8, .03)
    monkeypatch.setattr(module, 'glyphs', lambda *args: [glyph])

    assert digits.elixir(np.zeros((1200, 540, 3), np.uint8), tv=True) == (8, 1131, .03)


def test_tv_elixir_reads_ten_at_shifted_hud_offset(monkeypatch):
    tens = Glyph(48 - 13, 1119, 8, 18, np.zeros((20, 16), np.uint8))
    ones = Glyph(48 - 3, 1119, 16, 18, np.zeros((20, 16), np.uint8))
    digits = object.__new__(Digits)
    digits.read = lambda glyph: (1, .02) if glyph is tens else (0, .03)
    monkeypatch.setattr(module, 'glyphs', lambda *args: [tens, ones])

    value, y, loss = digits.elixir(np.zeros((1200, 540, 3), np.uint8), tv=True)
    assert (value, y) == (10, 1131)
    assert loss == pytest.approx(.0225)
