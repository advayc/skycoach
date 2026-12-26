"""Deterministic checks for app.state. No footage, models or displays."""
from collections import Counter

import pytest

from app.arena import Field, Tower, Unit
from app.hud import Card, Readout
from app.state import Cycle, Health, State, Tracker, clock_label, regen

DECK = ['pekka', 'electro-wizard', 'golden-knight', 'royal-ghost', 'minions', 'fireball', 'zap', 'bandit']


def cards(*keys, score=.9, forms=None):
    forms = forms or {}
    return [Card(k, forms.get(k, 'normal'), score if k else 0.) for k in keys]


def towers(**kw):
    out = [Tower(True, None, None) for _ in range(6)]
    for i, tower in kw.items():
        out[int(i[1:])] = tower
    return out


def field(units=(), anchors=4, tw=None):
    return Field((0, 0, 540, 960), list(units), tw or towers(), anchors, 0, len(units))


def readout(seconds=170, elixir=5, hand=None, overtime=False, fraction=0.):
    hand = hand if hand is not None else cards('pekka', 'zap', 'bandit', 'minions', 'fireball')
    return Readout(False, seconds, overtime, elixir, 0, 0, hand, fraction=fraction)


# Timing and elixir rate

def test_regen_follows_single_double_triple_elixir():
    assert regen(0) == pytest.approx(1 / 2.8, abs=.002)
    assert regen(119.9) == regen(0)
    assert regen(120) == pytest.approx(2 / 2.8, abs=.002)
    assert regen(239.9) == regen(120)
    assert regen(240) == pytest.approx(3 / 2.8, abs=.005)


def test_clock_text_and_phase():
    assert clock_label(65, False) == '1:05'
    assert clock_label(119, True) == '+1:59'
    s = State(10, 5., [], {}, [], [1.] * 6, [None] * 6)
    assert (s.elapsed_text, s.phase) == ('2:50', 1)
    s.elapsed = 150
    assert (s.elapsed_text, s.phase) == ('0:30', 2)
    s.elapsed = 181
    assert (s.elapsed_text, s.phase) == ('+1:59', 2)
    s.elapsed = 250
    assert (s.elapsed_text, s.phase) == ('+0:50', 3)
    s.elapsed = 300
    assert s.elapsed_text == '+0:00'


def test_state_cost_and_forms():
    s = State(0, 5., [], {'pekka': 'evo', 'zap': 'normal'}, [], [1.] * 6, [None] * 6)
    assert s.cost('pekka') == 7 and s.cost('fireball') == 4
    assert s.cost('mirror') is None
    s.last = 'bandit'
    assert s.cost('mirror') == 4
    s.last = 'golden-knight'  # Champions cannot be mirrored.
    assert s.cost('mirror') is None
    assert s.form('pekka') == 'evo' and s.form('bandit') == 'normal'


# Own hand cycle

def test_preview_replacement_counts_one_play():
    c = Cycle()
    assert c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 9, 0.) is None
    assert c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 9, .2) is None
    # Zap played: Fireball (previous preview) moves into slot 2.
    assert c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 7, .4) == 'zap'
    assert c.history == ['zap'] and c.played['zap'] == 1
    # The new hand is stable afterwards.
    assert c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 7, .6) is None
    assert c.history == ['zap']


def test_elixir_drop_is_evidence_without_preview():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', None), 9, 0.)
    assert c.update(cards('pekka', 'zap', 'golden-knight', 'minions', None), 6, .2) == 'bandit'


def test_portrait_change_without_evidence_is_not_a_play():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 5, 0.)
    # Misread bandit as ghost, no elixir drop, ghost was never the preview.
    assert c.update(cards('pekka', 'zap', 'royal-ghost', 'minions', 'fireball'), 5, .2) is None
    assert c.history == []


def test_missing_frame_is_not_a_play_and_hand_continues():
    c = Cycle()
    full = cards('pekka', 'zap', 'bandit', 'minions', 'fireball')
    c.update(full, 6, 0.)
    hidden = cards(None, None, None, None, None)
    assert c.update(hidden, None, .2) is None
    assert all(card.key is None for card in c.hand)
    assert c.update(full, 6, .4) is None
    assert c.history == []
    assert [k.key for k in c.hand] == ['pekka', 'zap', 'bandit', 'minions', 'fireball']
    # A play right after the gap is still detected from memory.
    assert c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 4, .6) == 'zap'


def test_low_score_slot_is_hidden_not_played():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 6, 0.)
    weak = cards('pekka', 'zap', 'bandit', 'minions', 'fireball')
    weak[1] = Card('fireball', 'normal', .2)
    assert c.update(weak, 6, .2) is None
    assert c.hand[1].key is None and c.history == []


def test_partial_hand_requires_repeated_slot_change():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 6, 0.)
    partial = cards('pekka', 'fireball', None, 'minions', 'royal-ghost')
    assert c.update(partial, 4, .2) is None
    assert c.hand[1].key is None
    assert c.update(partial, 4, .4) == 'zap'


def test_two_simultaneous_changes_are_ambiguous():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 9, 0.)
    assert c.update(cards('pekka', 'fireball', 'golden-knight', 'minions', 'royal-ghost'), 2, .2) is None
    assert c.history == []


def test_elixir_drop_explains_only_one_play():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 9, 0.)
    assert c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 7, .2) == 'zap'
    # A second, unrelated portrait change right after must not reuse that drop.
    assert c.update(cards('pekka', 'fireball', 'golden-knight', 'minions', 'royal-ghost'), 7, .4) is None
    assert c.history == ['zap']


def test_duplicate_detection_is_not_reported_as_new_play():
    c = Cycle()
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 9, 0.)
    assert c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 7, .2) == 'zap'
    # The old portrait flickers back, then the new one returns again within 2.5 s.
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'royal-ghost'), 7, .4)
    assert c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 6, .6) is None
    assert c.history == ['zap']


def test_play_time_uses_match_clock():
    c = Cycle()
    c.match_time = 42.
    c.update(cards('pekka', 'zap', 'bandit', 'minions', 'fireball'), 9, 100.)
    c.update(cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost'), 7, 100.2)
    assert c.times == [42.] and c.last['zap'] == 100.2


# Power forms and deck evidence

def test_confident_evo_and_hero_forms_are_kept():
    c = Cycle()
    c.update(cards('pekka', 'electro-wizard', 'bandit', 'zap', None,
                   forms={'pekka': 'evo', 'electro-wizard': 'hero'}), 5, 0.)
    c.update(cards('pekka', 'electro-wizard', 'bandit', 'zap', None), 5, .2)
    assert c.variants['pekka'] == 'evo' and c.variants['electro-wizard'] == 'hero'
    assert c.shown['pekka'] == 'evo' and c.shown['zap'] == 'normal'


def test_impossible_forms_are_ignored():
    c = Cycle()
    # Minions, Fireball and Bandit have no evolution; Golden Knight has no hero form.
    c.reveal('minions', 'evo', .95)
    c.reveal('fireball', 'evo', .95)
    c.reveal('golden-knight', 'hero', .95)
    c.reveal('bandit', 'bogus', .95)
    assert c.shown == {'minions': 'normal', 'fireball': 'normal', 'golden-knight': 'normal', 'bandit': 'normal'}


def test_single_weak_form_read_does_not_stick():
    c = Cycle()
    c.reveal('royal-ghost', 'normal', .9)
    c.reveal('royal-ghost', 'evo', .4)
    assert c.variants['royal-ghost'] == 'normal'
    c.reveal('royal-ghost', 'evo', .45)
    assert c.variants['royal-ghost'] == 'evo'


def test_reveal_requires_enough_votes():
    c = Cycle()
    c.reveal('bandit', 'normal', .5)
    assert 'bandit' not in c.shown
    c.reveal('bandit', 'normal', .5)
    assert c.shown == {'bandit': 'normal'}


# Enemy cycle from the board

def enemy(key, x=9., y=20., score=.9, body=None, form='normal', age=0.):
    return Unit(key, True, x, y, score, body or key, form, age=age)


def test_lone_minion_is_not_a_play_but_a_group_is():
    c = Cycle()
    assert c.observe_board([enemy('minions', body='minion')], 0.) == []
    assert c.observe_board([enemy('minions', body='minion')], .2) == []
    trio = [enemy('minions', x=8 + i, body='minion') for i in range(3)]
    assert c.observe_board(trio, .4) == ['minions']
    assert c.history == ['minions']
    horde = [enemy('minions', x=4 + i, body='minion') for i in range(6)]
    c2 = Cycle()
    assert c2.observe_board(horde, 0.) == ['minion-horde']


def test_board_sighting_counts_once_while_visible():
    c = Cycle()
    assert c.observe_board([enemy('bandit')], 0.) == ['bandit']
    for k in range(1, 20):
        assert c.observe_board([enemy('bandit')], k * .2) == []
    assert c.played['bandit'] == 1


def test_weak_board_sighting_needs_two_frames():
    c = Cycle()
    assert c.observe_board([enemy('pekka', score=.6, body='pekka-evolution', form='evo')], 0.) == []
    assert c.observe_board([enemy('pekka', score=.6, body='pekka-evolution', form='evo')], .2) == ['pekka']
    # One weak sighting reveals the card; the form needs a second one.
    assert c.variants['pekka'] == 'normal'
    assert c.observe_board([enemy('pekka', score=.6, body='pekka-evolution', form='evo')], .4) == []
    assert c.variants['pekka'] == 'evo' and c.played['pekka'] == 1


def test_board_ignores_own_stale_and_weak_units():
    c = Cycle()
    units = [Unit('pekka', False, 9, 10, .95), enemy('bandit', age=.2), enemy('zap', score=.4)]
    assert c.observe_board(units, 0.) == []
    assert c.history == []


# Tower health

def test_health_needs_two_matching_readings():
    h = Health()
    h.update(field(tw=towers(t4=Tower(True, 3052, 1.))))
    assert h.hp[4] is None
    h.update(field(tw=towers(t4=Tower(True, 3052, 1.))))
    assert h.hp[4] == 3052 and h.f[4] == 1.
    h.update(field(tw=towers(t4=Tower(True, 1526, .5))))
    assert h.hp[4] == 3052 and h.f[4] == 1.
    h.update(field(tw=towers(t4=Tower(True, 1526, .5))))
    assert h.hp[4] == 1526 and h.f[4] == pytest.approx(.5)


def test_bar_only_fraction_and_kings_untouched():
    h = Health()
    h.update(field(tw=towers(t0=Tower(True, None, .3), t1=Tower(True, None, .62))))
    assert h.f[0] == 1. and h.f[1] == pytest.approx(.62)


def test_destroyed_after_repeated_absence_and_unknown_does_not_count():
    h = Health()
    for _ in range(4):
        h.update(field(tw=towers(t5=Tower(False))))
    h.update(field(tw=towers(t5=Tower(None))))
    assert h.f[5] == 1.
    h.update(field(tw=towers(t5=Tower(False))))
    assert h.f[5] == 0. and h.hp[5] == 0


def test_absent_then_present_resets_missing_count():
    h = Health()
    for _ in range(4):
        h.update(field(tw=towers(t2=Tower(False))))
    h.update(field(tw=towers(t2=Tower(True, None, .9))))
    for _ in range(4):
        h.update(field(tw=towers(t2=Tower(False))))
    assert h.f[2] == pytest.approx(.9)


def test_misread_digits_do_not_poison_tower_maximum():
    h = Health()
    # An extra digit at a full bar must not become the tower's maximum.
    h.update(field(tw=towers(t4=Tower(True, 30520, 1.))))
    assert h.max_hp[4] is None
    for _ in range(2):
        h.update(field(tw=towers(t4=Tower(True, 3052, 1.))))
    assert h.max_hp[4] == 3052
    for _ in range(2):
        h.update(field(tw=towers(t4=Tower(True, 1500, .49))))
    assert h.hp[4] == 1500 and h.f[4] == pytest.approx(1500 / 3052)


def test_reading_inconsistent_with_bar_is_rejected():
    h = Health()
    for _ in range(2):
        h.update(field(tw=towers(t1=Tower(True, 3052, 1.))))
    # A dropped leading digit (52 for 3052-like value) against a 40% bar.
    for _ in range(2):
        h.update(field(tw=towers(t1=Tower(True, 52, .4))))
    assert h.hp[1] == 3052 and h.f[1] == 1.


# Tracker continuity

def test_tracker_produces_state_with_expected_deck():
    tr = Tracker()
    s = tr.update(readout(), field(), 0.)
    assert s is not None
    assert s.elapsed == 10 and s.elixir == 5.
    assert s.deck['pekka'] == 'evo' and s.deck['electro-wizard'] == 'hero' and len(s.deck) == 8
    assert not s.inferred
    assert [c.key for c in s.hand][:4] == ['pekka', 'zap', 'bandit', 'minions']


def test_tracker_elixir_includes_fraction_and_is_capped():
    tr = Tracker()
    assert tr.update(readout(elixir=4, fraction=.5), field(), 0.).elixir == pytest.approx(4.5)
    assert tr.update(readout(elixir=10, fraction=.4), field(), .1).elixir == 10.


def test_tracker_gates_without_clock_anchor_or_elixir():
    tr = Tracker()
    assert tr.update(readout(seconds=None), field(), 0.) is None
    tr = Tracker()
    assert tr.update(readout(), field(anchors=2), 0.) is None
    tr = Tracker()
    assert tr.update(readout(elixir=None), field(), 0.) is None


def test_overtime_clock_maps_past_regulation():
    tr = Tracker()
    s = tr.update(readout(seconds=110, overtime=True), field(), 0.)
    assert s.elapsed == 190 and s.elapsed_text == '+1:50'


def test_clock_rejects_backward_jump_but_accepts_after_long_gap():
    tr = Tracker()
    tr.update(readout(seconds=150), field(), 0.)
    s = tr.update(readout(seconds=160), field(), .2)  # 10 s backwards: misread
    assert s.elapsed == 30
    # Clock hidden 6 s (valid frames arrive without it), then reads normally.
    for k in range(1, 30):
        tr.update(readout(seconds=None), field(), .2 + k * .2)
    s = tr.update(readout(seconds=144), field(), 6.2)
    assert s is not None and s.elapsed == 36
    # A forward jump far beyond the elapsed real time is still a misread.
    assert tr.update(readout(seconds=120), field(), 6.4).elapsed == 36


def test_enemy_elixir_regenerates_across_rejected_frames():
    tr = Tracker()
    tr.update(readout(), field(), 0.)
    assert tr.foe_elixir == 6.
    # Two frames without elixir are rejected but match time still passes.
    assert tr.update(readout(elixir=None), field(), .5) is None
    assert tr.update(readout(elixir=None), field(), 1.) is None
    s = tr.update(readout(), field(), 1.4)
    assert s.foe_elixir == pytest.approx(6 + regen(10) * 1.4, abs=1e-6)


def test_enemy_play_costs_elixir():
    tr = Tracker()
    tr.update(readout(), field(), 0.)
    s = tr.update(readout(), field([enemy('pekka', y=24.)]), .1)
    assert s.foe_history == ['pekka']
    assert s.foe_elixir == pytest.approx(max(0., 6 + regen(10) * .1 - 7))
    assert s.foe_seen == {'pekka': 'normal'}
    assert s.foe_last['pekka'] == pytest.approx(10.)


def test_enemy_elixir_caps_at_ten():
    tr = Tracker()
    tr.update(readout(), field(), 0.)
    for k in range(1, 70):
        s = tr.update(readout(), field(), k * .2)
    assert s.foe_elixir == 10.


def test_unit_coasts_through_one_missing_detection():
    tr = Tracker()
    gk = Unit('golden-knight', False, 9., 10., .9, 'golden-knight')
    s = tr.update(readout(), field([gk]), 0.)
    uid = s.units[0].uid
    s = tr.update(readout(), field([]), .1)
    assert len(s.units) == 1 and s.units[0].uid == uid and s.units[0].age == pytest.approx(.1)
    s = tr.update(readout(), field([Unit('golden-knight', False, 9.2, 10.4, .9, 'golden-knight')]), .2)
    assert len(s.units) == 1 and s.units[0].uid == uid and s.units[0].age == 0.


def test_stale_unit_expires_after_rejected_frames():
    tr = Tracker()
    tr.update(readout(), field([Unit('bandit', False, 9., 10., .9, 'bandit')]), 0.)
    # Frames without elixir are rejected, but they must still age the coasted unit.
    for k in range(1, 3):
        assert tr.update(readout(elixir=None), field([]), k * .3) is None
    s = tr.update(readout(), field([]), .9)
    assert s.units == []


def test_unit_bar_is_smoothed_and_carried():
    tr = Tracker()
    a = Unit('pekka', False, 9., 10., .9, 'pekka', 'evo', hp=1., bar_age=0.)
    tr.update(readout(), field([a]), 0.)
    b = Unit('pekka', False, 9.1, 10.2, .9, 'pekka', 'evo', hp=.5, bar_age=0.)
    s = tr.update(readout(), field([b]), .1)
    assert s.units[0].hp == pytest.approx(.78 * .5 + .22)
    c = Unit('pekka', False, 9.2, 10.4, .9, 'pekka', 'evo')
    s = tr.update(readout(), field([c]), .2)
    assert s.units[0].hp == pytest.approx(.61) and s.units[0].bar_age == pytest.approx(.1)


def test_own_play_records_position_and_last_card():
    tr = Tracker()
    tr.update(readout(elixir=9), field(), 0.)
    hand = cards('pekka', 'fireball', 'bandit', 'minions', 'royal-ghost')
    pos = Unit('zap', False, 9., 22., .9, 'zap')
    s = tr.update(readout(elixir=7, hand=hand), field([pos]), .2)
    assert tr.last_play == 'zap'
    assert s.last == 'zap' and s.counts == Counter({'zap': 1}) and s.last_position == (9., 22.)
    s = tr.update(readout(elixir=7, hand=hand), field(), .4)
    assert tr.last_play is None and s.last_position == (9., 22.)


def test_unexpected_cards_switch_to_inferred_deck():
    tr = Tracker()
    other = cards('hog-rider', 'musketeer', 'zap', 'ice-spirit', None, score=.6)
    s = tr.update(readout(hand=other), field(), 0.)
    assert not s.inferred
    s = tr.update(readout(hand=other), field(), .1)
    assert s.inferred and 'hog-rider' in s.deck and 'pekka' not in s.deck
