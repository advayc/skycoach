"""Identifiers used across the reader, policy and interface."""
import json
import numpy as np
from . import MODEL,DATA

def read(p):
    return json.loads(p.read_text())

CARDS=read(DATA/'cards.json')
DECKS=read(DATA/'decks.json')
DEFAULT=DECKS[0]
ROWS={v['row']:k for k,v in CARDS.items()}
IDS={v['policy']:k for k,v in CARDS.items() if v['policy']!=1}
FORMS={'normal':0,'evo':1,'hero':2}
with np.load(DATA/'placements.npz',allow_pickle=False) as data:
    PLACEMENTS={k:m for k,m in data.items()}

def label(key):
    return CARDS[key]['name'] if key in CARDS else 'Unknown'

def split_variant(key):
    if key.endswith('-hero'):return key[:-5],'hero'
    if key.endswith('-evo'):return key[:-4],'evo'
    return key,'normal'

def price(key, elixir=0, last=None):
    if key=='spirit-empress':return 6 if elixir>=6 else 3
    if key=='mirror':
        if last in CARDS and CARDS[last]['rarity']!='champion' and last!='mirror':
            return min(10, CARDS[last]['cost']+1)
        return None
    return CARDS[key]['cost'] if key in CARDS else None

def valid_deck(cards,forms):
    if not isinstance(cards,list) or len(cards)!=8 or any(type(k)!=str or k not in CARDS for k in cards) or len(set(cards))!=8:
        raise ValueError('Choose eight different cards.')
    if not isinstance(forms,list) or len(forms)!=8:raise ValueError('Missing card variants.')
    for k,f in zip(cards,forms):
        if type(f)!=str or f not in FORMS or (f=='hero' and not CARDS[k]['hero']) or (f=='evo' and not CARDS[k]['cycles']):
            raise ValueError(f'Unsupported variant for {label(k)}.')
    return dict(zip(cards,forms))
