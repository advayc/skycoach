from collections import Counter

import numpy as np
import pytest

from app.advice import Recommender, Call, threat
from app.arena import Tower, Unit
from app.catalog import (
    CARDS,
    DECKS,
    PLACEMENTS,
    FORMS,
    valid_deck,
)
from app.features import charge, encode, placements
from app.policy import best_tile
from app.state import State, regen
from app.tactics import Readiness, Tactical


def state(
    *,
    elapsed=30.,
    elixir=10.,
    hand=None,
    deck=None,
    units=None,
    ability=None,
    last=None,
):
    hand = hand or []
    deck = deck or dict(zip(
        ("pekka", "electro-wizard", "golden-knight", "royal-ghost", "minions", "fireball", "zap", "bandit"),
        ("evo", "hero", "normal", "normal", "normal", "normal", "normal", "normal"),
    ))
    return State(
        elapsed,
        elixir,
        hand,
        deck,
        units or [],
        [1.] * 6,
        [None] * 6,
        ability=ability or [],
        last=last,
    )


def card(key, form="normal", score=.9):
    from app.hud import Card
    return Card(key, form, score)


# Catalog and preset legality

def test_catalog_and_preset_cardinality_and_references():
    assert len(CARDS) == 124
    assert len(DECKS) == 21
    assert set(FORMS) == {"normal", "evo", "hero"}

    for deck in DECKS:
        parsed = valid_deck(deck["cards"], deck["forms"])
        assert len(parsed) == 8
        assert len(set(parsed)) == 8
        assert set(parsed).issubset(CARDS)


def test_catalog_policy_ids_are_unique_and_cover_the_card_catalog():
    policies = [v["policy"] for v in CARDS.values()]
    assert len(policies) == len(set(policies))
    assert all(isinstance(p, int) and p > 0 for p in policies)


@pytest.mark.parametrize("key", ["pekka", "electro-wizard", "golden-knight"])
def test_target_cards_have_consistent_placement_and_variant_metadata(key):
    spec = CARDS[key]
    assert key in PLACEMENTS
    mask = PLACEMENTS[key]
    assert mask.shape == (32, 18)
    assert mask.dtype == np.bool_
    assert bool(mask.any())
    assert bool(mask[:16].any())
    assert spec["kind"] in {"troop", "spell", "building"}


def test_valid_deck_rejects_wrong_variant_and_duplicate_cards():
    valid_deck(["pekka", "electro-wizard", "golden-knight", "royal-ghost",
                "minions", "fireball", "zap", "bandit"],
               ["evo", "hero", "normal", "normal", "normal", "normal", "normal", "normal"])
    with pytest.raises(ValueError):
        valid_deck(["pekka"] * 8, ["normal"] * 8)
    with pytest.raises(ValueError):
        valid_deck(["minions", "fireball", "zap", "bandit", "pekka",
                    "electro-wizard", "golden-knight", "royal-ghost"],
                   ["evo", "normal", "normal", "normal", "normal", "normal", "normal", "normal"])


def test_all_cards_except_mirror_have_static_masks():
    missing = [key for key in CARDS if key != "mirror" and key not in PLACEMENTS]
    assert missing == []


# Placement masks and policy tile selection

@pytest.mark.parametrize("key", ["pekka", "electro-wizard", "golden-knight", "cannon"])
def test_troops_and_buildings_do_not_offer_enemy_side_tiles(key):
    mask = placements(key, state(deck={key: "normal"}))
    assert mask is not None
    assert not bool(mask[16:].any())
    assert bool(mask[:16].any())


@pytest.mark.parametrize("key", ["arrows", "fireball", "graveyard", "clone", "rage"])
def test_anywhere_spells_are_allowed_on_both_sides(key):
    mask = placements(key, state(deck={key: "normal"}))
    assert mask is not None
    assert bool(mask[:16].any()) and bool(mask[16:].any())


def test_mirror_uses_last_card_price_and_dynamic_mask():
    s = state(elixir=10., deck={"fireball": "normal"}, last="fireball")
    assert s.cost("mirror") == 5
    assert placements("mirror", s) is not None
    s.last = "golden-knight"
    assert s.cost("mirror") is None
    assert placements("mirror", s) is None


def test_placement_mask_collapses_to_false_around_occupied_buildings():
    s = state(units=[Unit("cannon", False, 9., 10., .9, "cannon")])
    base = PLACEMENTS["cannon"].copy()
    masked = placements("cannon", s)
    assert masked is not None
    assert masked.sum() < base.sum()


def test_best_tile_never_returns_a_tile_outside_the_legal_mask():
    scores = np.arange(576, dtype=np.float32)
    legal = np.zeros((32, 18), dtype=bool)
    legal[11, 4] = True
    legal[12, 13] = True
    assert best_tile(scores, legal) == 13 + 12 * 18
    assert best_tile(scores, np.zeros((32, 18), dtype=bool)) is None


# Encoding, elixir, hero/champion readiness

def test_encode_card_masks_obey_elixir_score_and_variant_rules():
    s = state(
        hand=[card("pekka", "evo"), card("zap"), card("electro-wizard", "hero"), card("golden-knight"), card(None)],
        elixir=3.,
        deck={"pekka": "evo", "electro-wizard": "hero", "golden-knight": "normal",
              "zap": "normal", "bandit": "normal"},
    )
    o = encode(s)
    assert o["card_mask"][0]
    assert not o["card_mask"][1]  # P.E.K.K.A costs 7
    assert o["card_mask"][2]       # Zap costs 2
    assert not o["card_mask"][3]    # Hero Electro Wizard costs 4
    assert not o["card_mask"][4]    # Golden Knight costs 4


def test_evo_charge_cycles_are_deterministic():
    assert charge("pekka", "evo", 0) == (0., 0.)
    assert charge("pekka", "evo", 1) == (1., 1.)
    assert charge("pekka", "evo", 2) == (0., 0.)
    assert charge("pekka", "normal", 1) == (0., 0.)
    assert charge("electro-wizard", "hero", 0) == (1., 1.)


def test_regeneration_and_double_triple_elixir_transitions():
    assert regen(119.9) == pytest.approx(.356)
    assert regen(120) == pytest.approx(.714)
    assert regen(239.9) == pytest.approx(.714)
    assert regen(240) == pytest.approx(1.074)


def test_readiness_requires_visible_confident_hero_or_champion_bodies():
    r = Readiness()
    s = state(units=[
        Unit("electro-wizard", False, 9., 20., .9, "electro-wizard", "hero"),
        Unit("golden-knight", False, 12., 20., .9, "golden-knight"),
        Unit("golden-knight", False, 13., 20., .2, "golden-knight"),
    ], deck={"electro-wizard": "hero", "golden-knight": "normal"})
    r.update(s, 10.)
    names = [row[0] for row in s.ability]
    assert "electro-wizard" in names
    assert "golden-knight" in names
    assert all(not ready for _, _, ready in s.ability)


def test_readiness_does_not_promote_unconfirmed_normal_card_into_hero():
    r = Readiness()
    s = state(units=[
        Unit("electro-wizard", False, 9., 20., .4, "electro-wizard", "normal"),
    ], deck={"electro-wizard": "normal"})
    r.update(s, 10.)
    assert s.ability == []


# Coarse advice invariants and transitions

class DummyScores:
    def __init__(self, scores):
        self.scores = np.asarray([scores], dtype=np.float32)
        self.history = np.zeros((2, 1, 768), dtype=np.float32)


class DummyPolicy:
    history = np.zeros((2, 1, 768), dtype=np.float32)

    def decide(self, observations, history):
        return DummyScores([.9, .01, .01, .01, .01, .01, .01])

    def positions(self, result, choices):
        return np.zeros((1, 576, 7), dtype=np.float32)


class DummyStats:
    def association(self, target, card):
        return None


def test_play_advice_returns_wait_instead_of_spell_attack_without_a_visible_target():
    s = state(
        elapsed=30.,
        elixir=10.,
        hand=[card("fireball"), card("zap"), card("pekka"), card("bandit"), card(None)],
        deck={"fireball": "normal", "zap": "normal", "pekka": "evo", "bandit": "normal"},
    )
    obs = encode(s)
    rec = Recommender(DummyPolicy(), DummyStats())
    rec.current = .01
    rec.override = False
    call = rec.resolve(s, obs, 1, np.zeros((576,), dtype=np.float32))
    assert call.action == "wait"
    assert call.origin == "visibility"


def test_clone_and_rage_wait_when_no_friendly_push_is_visible():
    for key in ("clone", "rage"):
        s = state(
            elapsed=30.,
            elixir=10.,
            hand=[card(key), card("zap"), card("pekka"), card("bandit"), card(None)],
            deck={key: "normal", "zap": "normal", "pekka": "evo", "bandit": "normal"},
        )
        obs = encode(s)
        rec = Recommender(DummyPolicy(), DummyStats())
        rec.current = .01
        rec.override = False
        legal = placements(key, s)
        cell = int(np.flatnonzero(legal.reshape(-1))[0])
        tiles = np.zeros((576,), dtype=np.float32)
        tiles[cell] = 1.
        call = rec.resolve(s, obs, 1, tiles)
        assert call.action == "wait"


def test_tactical_transition_suppresses_cards_before_four_seconds_and_after_match_end():
    policy = DummyPolicy()
    stats = DummyStats()
    early = state(elapsed=3., elixir=10.,
                  hand=[card("pekka", "evo"), card("zap"), card("bandit"), card("minions"), card(None)],
                  deck={"pekka": "evo", "zap": "normal", "bandit": "normal", "minions": "normal"})
    end = state(elapsed=300., elixir=10.,
                hand=[card("pekka", "evo"), card("zap"), card("bandit"), card("minions"), card(None)],
                deck={"pekka": "evo", "zap": "normal", "bandit": "normal", "minions": "normal"})
    tactical = Tactical(policy, stats)
    assert tactical.choose(early).action == "wait"
    assert tactical.choose(end).action == "wait"
