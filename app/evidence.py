"""Use observed cards to check team assignments. This code never reads replay labels."""
from __future__ import annotations
from dataclasses import replace
import math
from .arena import TOWER_XY

# A troop on the field need not correspond to the similarly named deck card.
SOURCES={
    'archers':{'archer-queen'},
    'barbarians':{'battle-ram','barbarian-barrel','barbarian-hut','barbarian-king'},
    'bats':{'night-witch'},
    'berserker':{'suspicious-bush'},
    'cannon':{'cannon-cart'},
    'fire-spirit':{'furnace'},
    'goblins':{'goblin-gang','goblin-barrel','goblin-giant','goblin-drill','goblin-curse','mortar','suspicious-bush'},
    'minions':{'minion-horde','minion-giant'},
    'musketeer':{'three-musketeers'},
    'rage':{'lumberjack'},
    'royal-hogs':{'mother-witch'},
    'royal-recruits':{'royal-delivery'},
    'skeletons':{'skeleton-army','skeleton-king','skeleton-barrel','witch','graveyard','tombstone'},
    'spear-goblins':{'goblin-gang','goblin-giant','goblin-hut'},
    'zap':{'electro-wizard','electro-giant'},
}

def owns(deck,key):
    return key in deck or not SOURCES.get(key,set()).isdisjoint(deck)

def occupies_tower(u,towers):
    if u.kind!='building':return False
    return any(towers[i]>.01 and abs(u.x-x)<2.25 and abs(u.y-y)<2.20
               for i,(x,y) in enumerate(TOWER_XY))

def reconcile(units,own,foe,previous,towers,tv):
    """Allow unknowns. A complete replay hand history can rule out a side.

    Formerly a red patch on a princess tower could turn into a hostile Tombstone.
    Under partial observation, don't assume that a still-hidden card is absent.
    """
    both=tv and len(own)==len(foe)==8
    for u in units:
        if not u.key:
            yield u
            continue
        if occupies_tower(u,towers):continue
        ours=owns(own,u.key)
        theirs=owns(foe,u.key)
        if both and not ours and not theirs:
            # A mistaken card identity cannot justify a named counter.
            if u.enemy and u.score>.64 and u.kind=='troop':
                yield replace(u,key=None,form='normal',body='unresolved')
            continue
        if (len(own)==8 and not ours and theirs) or (tv and len(foe)==8 and not theirs and ours):
            yield replace(u,enemy=theirs)
            continue
        if u.kind=='spell' and tv and ours!=theirs:
            # Most projectiles carry little evidence of team colour.
            yield replace(u,enemy=theirs)
            continue
        if not u.enemy and len(own)==8 and not ours and u.score<.48:
            continue
        # Disambiguate a brief color flip inside a fight. Never transfer
        # ownership when both colors already have that unit in this area.
        close=[p for p in previous if u.key==p.key and p.age<.3 and
               p.score>=.52 and math.hypot(u.x-p.x,u.y-p.y)<1.35]
        if len(close)==1 and u.score<.54 and u.enemy!=close[0].enemy:
            yield replace(u,enemy=close[0].enemy)
            continue
        yield u
