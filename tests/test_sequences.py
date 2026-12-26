"""Deterministic synthetic checks for causal replay features. No replay files or models."""
from types import SimpleNamespace

import numpy as np

from app.replies import ReplyRanker
from app.turns import NextPlay
from tools.replay_data import IDS, KEYS
from tools.replies import END, OURS, SIZE, THEIRS, pairs
from tools.turns import ME, OTHER, SEEN, examples

A = ['pekka', 'electro-wizard', 'golden-knight', 'royal-ghost', 'minions', 'fireball', 'zap', 'bandit']
B = ['hog-rider', 'musketeer', 'cannon', 'ice-spirit', 'skeletons', 'the-log', 'fireball', 'ice-golem']


def ids(keys):
    return [IDS[k] for k in keys]


def table(matches, groups):
    """matches: list of (deck0, deck1, [(tick, side, key), ...]) already in tick order."""
    plays, offsets, decks = [], [0], []
    for d0, d1, rows in matches:
        decks.append([ids(d0), ids(d1)])
        plays.extend((t, s, IDS[k], -1, -1) for t, s, k in rows)
        offsets.append(len(plays))
    return dict(plays=np.int16(plays), offsets=np.int32(offsets), group=np.uint8(groups), decks=np.uint8(decks))


# Side 0 responds to side 1. Match 1 begins with an enemy play to test match boundaries.
MATCH0 = [(100, 0, 'pekka'), (200, 1, 'hog-rider'), (280, 0, 'zap'),     # 80 ticks: response
          (300, 1, 'musketeer'), (381, 0, 'minions'),                    # 81 ticks: none
          (400, 0, 'bandit'), (400, 1, 'cannon'),                       # same tick: dropped
          (500, 1, 'skeletons')]                                        # no later own play
MATCH1 = [(140, 1, 'ice-golem'), (160, 0, 'royal-ghost')]


def test_vocabulary_fits_uint8_tokens():
    assert len(KEYS) <= 256 and KEYS[0] == ''


def test_reply_targets_window_ties_and_match_boundaries():
    z = table([(A, B, MATCH0), (A[::-1], B, MATCH1)], [5, 1])
    r = pairs(z, 1)
    assert r['x'].shape == (4, END) and r['ages'].shape == (4, SIZE)
    # The cannon row, tied with an own play at tick 400, is removed.
    assert [KEYS[i] for i in r['x'][:, 0]] == ['hog-rider', 'musketeer', 'skeletons', 'ice-golem']
    deck = np.sort(ids(A))
    assert (r['x'][:, SIZE:] == deck).all(), 'deck is sorted, independent of logged order'
    y = r['y'].tolist()
    assert KEYS[deck[y[0]]] == 'zap'           # delay 80 inclusive
    assert y[1] == 8                           # delay 81 is no response
    assert y[2] == 8                           # nothing later in match 0
    assert KEYS[deck[y[3]]] == 'royal-ghost'   # match 1, delay 20
    assert r['group'].tolist() == [5, 5, 5, 1]


def test_reply_history_is_strictly_before_trigger():
    z = table([(A, B, MATCH0), (A, B, MATCH1)], [5, 1])
    r = pairs(z, 1)
    x, ages = r['x'], r['ages']
    own = lambda row: [KEYS[i] for i in x[row, THEIRS:SIZE] if i]
    foe = lambda row: [KEYS[i] for i in x[row, :THEIRS] if i]
    assert own(0) == ['pekka']                                   # zap at 280 is the target, not history
    assert own(1) == ['zap', 'pekka']
    assert own(2) == ['bandit', 'minions', 'zap', 'pekka']       # tied bandit is before 500
    assert own(3) == []                                          # no carry-over from match 0
    assert foe(2) == ['skeletons', 'cannon', 'musketeer', 'hog-rider']
    assert foe(3) == ['ice-golem']
    assert ages[:, 0].tolist() == [200, 300, 500, 140]
    assert ages[2, 1:THEIRS].tolist() == [100, 200, 300]
    assert ages[2, THEIRS:SIZE].tolist() == [100, 119, 220, 400, 1200, 1200]
    assert (ages[3, 1:] == 1200).all()


def test_reply_serving_inputs_match_training_row():
    z = table([(A, B, MATCH0)], [5])
    row = 2  # skeletons at 500
    r = pairs(z, 1)
    ranker = object.__new__(ReplyRanker)
    ranker.index = {k: i for i, k in enumerate(KEYS)}
    seen = [(t, s, k) for t, s, k in MATCH0 if t <= 500]
    foe = SimpleNamespace(history=[k for t, s, k in seen if s == 1], times=[t / 20 for t, s, k in seen if s == 1])
    me = SimpleNamespace(history=[k for t, s, k in seen if s == 0], times=[t / 20 for t, s, k in seen if s == 0])
    v = ranker.inputs(foe, me, tuple(sorted(A)))
    assert v['ids'].shape == (1, END) and v['ages'].shape == (1, SIZE)
    assert (v['ids'][0] == r['x'][row]).all()
    np.testing.assert_allclose(v['ages'][0], r['ages'][row], atol=1e-3)


def test_reply_side_and_deck_are_the_responders():
    z = table([(A, B, MATCH0)], [5])
    r = pairs(z, 0)  # side 1 responds to side 0
    assert (r['x'][:, SIZE:] == np.sort(ids(B))).all()
    assert {KEYS[i] for i in r['x'][:, 0]} <= set(A)
    assert {KEYS[i] for i in r['x'][:, THEIRS:SIZE].ravel() if i} <= set(B)


TURNS = [(100, 1, 'hog-rider'), (150, 0, 'pekka'), (200, 1, 'musketeer'),
         (260, 0, 'zap'), (300, 1, 'cannon'), (350, 0, 'minions'), (420, 1, 'hog-rider')]


def test_turn_examples_are_causal():
    z = table([(A, B, TURNS), (A, B, [(90, 1, 'skeletons'), (120, 1, 'the-log')])], [7, 0])
    t = examples(z, 1)
    x = t['x']
    assert x.shape[1] == ME + OTHER + SEEN
    assert [KEYS[i] for i in t['y']] == ['musketeer', 'cannon', 'hog-rider', 'the-log']
    assert t['time'].tolist() == [100, 100, 120, 30]
    # Seen cards: only first appearances at or before the conditioning play.
    seen = lambda row: [KEYS[i] for i in x[row, ME + OTHER:] if i]
    assert seen(0) == ['hog-rider']
    assert seen(1) == ['hog-rider', 'musketeer']
    assert seen(3) == ['skeletons']
    # Other-side history excludes plays after the conditioning event and other matches.
    other = lambda row: [KEYS[i] for i in x[row, ME:ME + OTHER] if i]
    assert other(0) == []
    assert other(1) == ['pekka']
    assert other(2) == ['zap', 'pekka']
    assert other(3) == []
    assert t['group'].tolist() == [7, 7, 7, 0]


def test_turn_serving_context_matches_training_row():
    z = table([(A, B, TURNS)], [7])
    t = examples(z, 1)
    row = 2  # conditioning on cannon at 300
    net = object.__new__(NextPlay)
    net.index = {k: i for i, k in enumerate(KEYS)}
    seen = [(a, s, k) for a, s, k in TURNS if a <= 300]
    foe = SimpleNamespace(history=[k for a, s, k in seen if s == 1], times=[a / 20 for a, s, k in seen if s == 1])
    own = SimpleNamespace(history=[k for a, s, k in seen if s == 0], times=[a / 20 for a, s, k in seen if s == 0])
    v = net.context(foe, own)
    assert (v['ids'][0] == t['x'][row]).all()
    np.testing.assert_allclose(v['ages'][0], t['ages'][row], atol=1e-3)
