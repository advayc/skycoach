"""Build the research catalog from December 2026 numeric facts. No game art is shipped."""
from __future__ import annotations
import json,os,re
from pathlib import Path
import numpy as np
from app import ROOT,DATA
from crforge_env import VectorBattle,LadderConfig

CACHE=ROOT/'.cache/research'
os.environ.setdefault("JAVA_HOME",str(CACHE/'jdk/Contents/Home'))
TABLES=CACHE/'stats/tables/17.456.261213'
INSTALL=CACHE/'crforge/env/build/install/env'
ASSETS=CACHE/'towerbench-eval/towerbench/bots/refs/_planc/assets'

def load(p):return json.loads(p.read_text())
def rows(name):return {k:r['columns'] for k,r in load(TABLES/(name+'.json'))['rows'].items()}
def slug(s):return s.lower().replace('.','').replace(' ','-')

def catalog():
    from tools.restore import fetch
    fetch('api_cards.json')
    items=json.loads(re.sub(r',\s*([}\]])',r'\1',(CACHE/'api_cards.json').read_text()))["items"]
    names={i['id']:i['name'] for i in items}
    names.update({26000106:'Ronin',26000107:'Minion Giant',26000108:'Barbarian King',28000025:'Spirit Empress'})
    cvoc=load(ASSETS/'card_vocab.json')
    uvoc=load(ASSETS/'unit_vocab.json')
    enums=rows('characters')|rows('buildings')
    evos=rows('spells_evolved')
    heroes=rows('spells_hero_form')
    abilities=rows('character_abilities')
    cards={}
    with VectorBattle(1,1,tables=TABLES,install=INSTALL,config=LadderConfig(level=11,tower_level=11)) as v:
        unit_data=v.unit_facts()
        spell_data=v.spell_facts()
        for key,kind in [('spells_characters','troop'),('spells_buildings','building'),('spells_other','spell')]:
            tab=load(TABLES/(key+'.json'))
            for name,r in tab['rows'].items():
                num=tab['id']*1000000+r['index']
                if num not in names:continue
                label=names[num]
                card=slug(label)
                c=r['columns']
                evo=name+'_EV1' in (c.get('EvolvedSpells') or [])
                hero=name+'_hero' in (c.get('EvolvedSpells') or [])
                unit=unit_data.get(v.card_id(name)); spell=spell_data.get(v.card_id(name))
                uname=str(v.vocabulary[unit.unit]) if unit else c.get('SummonCharacter') or name
                if name=='Heal':uname='HealSpirit'
                if name=='MergeMaiden':uname="MergeMaiden_Normal"
                if name=='ElectroWizard':uname='ElectroWizard'
                props=enums.get(uname,{})
                ability=props.get('Ability')
                hero_unit=(heroes.get(name+'_hero') or {}).get('SummonCharacter') or uname+'Hero'
                if hero:ability=enums.get(hero_unit,{}).get('Ability') or ability
                ability={'Goblins':'GoblinHero_Ability','Tombstone':'Tombstone_hero_Ability','Goblinstein':'goblinstein_ability','BarbLog':'BarbLogHeroAbility'}.get(name,ability)
                tag=kind if name not in ('MergeMaiden','Heal','FirespiritHut') else 'troop'
                cost=int(c['ManaCost'])
                if name=='Mirror':cost=-1
                if name=='MergeMaiden':cost=3
                cards[card]=dict(name=label,id=num,row=name,cost=cost,kind=tag,rarity=c['Rarity'].lower(),
                    cycles=evos[name+'_EV1'].get('DarkElixirCost',0) if evo else 0,
                    hero=hero,ability=abilities.get(ability,{}).get('ManaCost'),
                    policy=cvoc.get(name,1),unit=uname,uid=uvoc.get(uname,uvoc.get(name,1)),
                    evo_uid=uvoc.get((evos.get(name+'_EV1') or {}).get('SummonCharacter'),uvoc.get(uname+'_EV1')) if evo else None,
                    hero_uid=uvoc.get(hero_unit) if hero else None,hp=unit.hitpoints if unit else 0,
                    range=round(unit.range/1000,2) if unit else 0,
                    air=bool((props.get('FlyingHeight') or 0)>0),hits_air=bool(props.get('AttacksAir',False)) if not spell else spell.hits_air,
                    target_buildings=bool(unit and unit.buildings_only),count=c.get('SummonNumber') or 1,
                    anywhere=bool(c.get('CanDeployOnEnemySide')),tower_damage=spell.tower_damage if spell and c.get('CanDeployOnEnemySide') else 0,
                    radius=(spell.radius/1000 if spell else 0),
                    roles=(c.get('CardPropertyTags') or '').lower().split(',') if c.get('CardPropertyTags') else [])
    # Primary attacks only, excluding death explosions. Mixed groups include ranged support.
    for k in ('golem','lava-hound','ice-golem','earthquake','heal-spirit','goblin-curse'):cards[k]['hits_air']=False
    for k in ('goblin-gang','goblin-giant','goblinstein','rascals','ram-rider','spirit-empress'):cards[k]['hits_air']=True
    assert len(cards)==len(names)==124
    (DATA/'cards.json').write_text(json.dumps(cards,indent=1,sort_keys=True)+'\n')
    deck_rows={v['row']:k for k,v in cards.items()}
    decks=load(CACHE/'towerbench-eval/towerbench/data/fallback_references.json')['decks']
    decks=[dict(slug=d['slug'],name=d['name'],cards=[deck_rows[c] for c in d['cards']],forms=d['slots'],tower=d['tower']) for d in decks]
    decks.insert(0,dict(slug='main',name='P.E.K.K.A Bridge Spam',
        cards=['pekka','electro-wizard','golden-knight','royal-ghost','minions','fireball','zap','bandit'],
        forms=['evo','hero']+['normal']*6,levels=[13,12,13,13,13,13,13,13],tower='King_PrincessTowers'))
    (DATA/'decks.json').write_text(json.dumps(decks,indent=1)+'\n')
    print(len(cards),'base cards,',sum(bool(c['cycles']) for c in cards.values()),'evolutions,',sum(c['hero'] for c in cards.values()),'heroes')
    for k,c in cards.items():
        if c['hero'] or c['rarity']=='champion' or c['uid']==1 or (c['kind']=='troop' and c['hp']==0):
            print(k, c['unit'], c['cost'], c['hp'], c['uid'], c['hero_uid'], c['ability'])
    print('no icons',[k for k in cards if not any((ROOT/'.cache/inputs'/f).exists() for f in [f'icons/{k}.png',f'refs/{k}.webp'])])
    print('spells',[(k,c['tower_damage']) for k,c in cards.items() if c['kind']=='spell'])
if __name__=='__main__':catalog()
