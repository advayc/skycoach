"""Turn policy choices into short, reviewable calls. Never controls the source."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
from .catalog import CARDS,label
from .features import placements,encode
from .policy import initial,best_tile
from .state import State

AREA={'fireball','arrows','lightning','rocket','zap','freeze','tornado','poison','void','earthquake','giant-snowball',
      'vines','goblin-curse','royal-delivery','the-log','barbarian-barrel'}
BRIDGE={'bandit','royal-ghost','battle-ram','ram-rider','golden-knight','hog-rider','wall-breakers','prince',
        'dark-prince','boss-bandit','royal-hogs','skeleton-barrel'}
RESET={'inferno-dragon','inferno-tower','sparky','battle-ram','dark-prince','prince','mighty-miner'}
SWARM={'skeletons','skeleton-army','bats','minions','minion-horde','goblins','spear-goblins','goblin-gang','guards'}
SPLASH={'valkyrie','wizard','bowler','baby-dragon','executioner','bomber','dark-prince','royal-ghost','princess',
        'firecracker','mega-knight','electro-dragon','witch','skeleton-dragons','hunter','fire-spirit'}
TANK_KILLERS={'pekka','mini-pekka','inferno-tower','inferno-dragon','mighty-miner','hunter','lumberjack','prince',
              'elite-barbarians','sparky','minions'}
OFFENSE={'miner','goblin-drill','graveyard','goblin-barrel','x-bow','mortar'}
SHORT={'pekka':'Pekka','mini-pekka':'Mini Pekka','electro-wizard':'E-wiz','the-log':'Log'}

def lane(x):
    return 'left' if x<7.5 else 'right' if x>10.5 else 'center'

def text_tile(x,y,spell=False):
    side=lane(x)
    if y>19:
        return f'{side.capitalize()} tower' if abs(y-25.5)<2.6 and min(abs(x-3.5),abs(x-14.5))<=2.2 else f'{side.capitalize()} lane, enemy side'
    if y>=15:
        return 'At the river' if side=='center' else f'At the {side} bridge'
    if side=='center':
        n=max(1,round(15.5-y))
        return 'Behind the King Tower' if y<2 else f'Center, {n} tile{"s" if n>1 else ""} below the river'
    if y>=12:
        i=max(0,int(14.5-y))
        return f'{side.capitalize()} bridge'+(f', {i} tile{"s" if i!=1 else ""} back' if i else '')
    if y>=8:
        return f'In front of the {side} tower'
    if y>=5:
        return f'Beside the {side} tower'
    return f'Behind the {side} tower'

def threat_level(u):
    if not u.enemy or u.kind=='spell':return 0.
    if u.kind=='building' and u.key not in ('x-bow','mortar'):return 0.
    stat=CARDS.get(u.key,{})
    if u.y>20 and u.kind!='building':return 0.
    proximity=max(0.,min(1.,(20-u.y)/10))
    power=min(1.,math.sqrt(u.estimate*u.hp/2700.))
    return (.27+.53*proximity+.25*power+.16*bool(stat.get('target_buildings'))+.17*(u.kind=='building'))*(.75+.25*u.score)

def threat(s):
    dangers=[(threat_level(u),i) for i,u in enumerate(s.units) if u.enemy]
    if not dangers:return None,0.,False
    danger,i=max(dangers)
    if danger<=0:return None,0.,False
    target=s.units[i]
    close=[u for u in s.units if not u.enemy and u.kind!='spell' and
           (not target.air or CARDS.get(u.key,{}).get('hits_air')) and
           math.hypot(target.x-u.x,target.y-u.y)<max(3.,CARDS.get(u.key,{}).get('range',0)+1)]
    supported=bool(close) and (target.y>9 or len(close)>1)
    return target,min(1.,danger),supported

def hit(key,u):
    if not u or not key:return False
    c=CARDS[key]
    return (not u.air or c['hits_air'] or (c['kind']=='building' and CARDS.get(u.key,{}).get('target_buildings'))) and not c['target_buildings']

def near_target(key,cell,u):
    if cell is None:return False
    x=cell%18+.5;y=cell//18+.5
    if key in ('the-log','barbarian-barrel'):
        return abs(x-u.x)<2.5 and -.8<=u.y-y<=(11 if key=='the-log' else 5.3)
    rad=CARDS[key]['radius'] or (3.5 if key in ('poison','tornado') else 2.5)
    return math.hypot(x-u.x,y-u.y)<=rad+.6

def potential_ability(s):
    for ally in s.units:
        if ally.enemy or not ally.key or ally.score<.56:continue
        k=ally.key
        c=CARDS[k]
        if not any(unit==k and available for unit,_,available in s.ability):continue
        if ally.age>.3:continue
        if not c['ability'] or c['ability']>s.elixir:continue
        if s.form(k)!='hero' and c['rarity']!='champion':continue
        near=[u for u in s.units if u.enemy and u.kind!='spell' and math.hypot(u.x-ally.x,u.y-ally.y)<5.5]
        if k=='golden-knight' and sum(not u.air for u in near)>=2:
            return 'If Dash is ready, chain through the nearby ground troops.'
        if k=='electro-wizard' and len(near)>=2:
            return 'If Surging Strikes is ready, stun the two nearby targets.'
        if near:
            return f'If the ability is ready, check the target before spending {c["ability"]} elixir on {label(k)}.'
    return None

@dataclass(slots=True)
class Call:
    action:str
    title:str
    reason:str
    voice:str=''
    slot:int=0
    key:str|None=None
    x:float|None=None
    y:float|None=None
    where:str=''
    urgency:str='watch'
    origin:str='policy'
    cost:int|None=None
    chance:float|None=None
    focus:str|None=None
    def as_dict(self):return asdict(self)
    @property
    def cell(self):
        return int(self.y)*18+int(self.x) if self.x is not None and self.y is not None else None

def wait(title,why,source='policy',p=None):
    return Call('wait',title,why,origin=source,chance=p)

def sealed(s,msg='Hand is changing'):
    return wait(msg,'Let the next card or the elixir count settle.','visibility')

def explain(s,k,x,y,target,supported):
    c=CARDS[k]
    side=lane(x)
    name=label(target.key) if target and target.key else 'the push'
    if k=='mirror':return f'Repeat {label(s.last)}. Mirror costs one more than its base card.'
    if k in ('zap','electro-wizard') and target and target.key in RESET:
        return f'Time the stun to interrupt {name} before the next hit.'
    if k in AREA:
        near=[u for u in s.units if u.enemy and hit(k,u) and near_target(k,int(y)*18+int(x),u)]
        if k in ('the-log','barbarian-barrel'):return 'Roll through the line of ground troops. Start on your side.'
        if k=='tornado':return 'Pull the group away from your tower and into overlapping fire.'
        if k=='earthquake':return 'Cover the building with the spell. Keep the edge on the tower if possible.'
        if len(near)>1:return f'Catch {len(near)} visible targets in one cast. Aim between them.'
        if near and near[0].key:return f'Center the spell on {label(near[0].key)} as it enters the marked area.'
        return 'Aim for tower damage while the defender is inside the spell radius.'
    if k=='rage':return 'Keep the advancing group inside the speed boost.'
    if k=='clone':return 'Copy the surviving push after the opposing splash attack.'
    if k in ('graveyard','goblin-barrel','goblin-drill','miner') and y>17:
        return f'Attack the {side} side directly. Watch for the first counter before committing more.'
    if c['kind']=='building' and k not in ('x-bow','mortar','elixir-collector'):
        return f'Pull {name} toward the middle and give your towers more time to fire.' if target else 'Cover the center and leave space between the building and your tower.'
    if target and not supported and abs(x-target.x)<6 and y<16:
        if target.air and c['hits_air']:return f'Cover the air threat in the {lane(target.x)} lane. Keep the defender clear of tower splash.'
        if k=='pekka':return f'Let {name} cross first. Defend with P.E.K.K.A and use the survivor for a counterpush.'
        if k=='minions':return 'Attack from the air. Spread them away from the tower to limit spell value.'
        if k in SPLASH:return 'Catch the group with splash while your tower helps on defense.'
        if k=='golden-knight':return 'Intercept on your side. Save the dash until the next ground target is in range.'
        if not target.key:return 'A red level badge is visible here. Confirm the troop before committing.'
        return f'Meet {name} on your side so your tower can help.'
    if k in BRIDGE and y>=12:
        if target and (x-9)*(target.x-9)<0:
            return 'Pressure the opposite bridge while the other lane is occupied.'
        if k=='bandit':return 'Leave dash distance to the next target. Keep a defender in reserve.'
        if k=='royal-ghost':return 'Use the Ghost to apply pressure and wait for their response.'
        return 'Apply bridge pressure without adding more support yet.'
    if y<6:
        if k=='pekka':return 'Start deep to rebuild elixir before P.E.K.K.A reaches the bridge. Watch the other lane.'
        return f'Start in the back to rebuild elixir before {label(k)} reaches the river.'
    if k in ('x-bow','mortar'):return 'Protect the building and keep the lane clear for a tower lock.'
    if s.elixir>=9.5:return 'Spend before the bar caps. Keep enough elixir for the next defense.'
    if supported:return 'Support the surviving defender as it moves up the lane.'
    return 'Use the marked position and wait for their response before adding another card.'

def placement_fallback(key,target,legal):
    x,y=target.x,target.y
    c=CARDS[key]
    if key in AREA:
        if key in ('the-log','barbarian-barrel'):y-=2.5
    elif c['kind']=='building':
        x=7.5 if x<9 else 10.5;y=min(11.5,max(7.5,y-3.5))
    elif c['range']>=4:
        x=max(1.5,min(16.5,x+(2.5 if x<9 else -2.5)))
        y=max(3.5,y-3.5)
    else:
        y=min(13.5,y-.9)
    ys,xs=np.where(legal)
    i=np.argmin((xs+.5-x)**2+(ys+.5-y)**2)
    return int(ys[i]*18+xs[i])

class Recommender:
    """Timing accumulates play probability at the 4 Hz policy cadence."""
    def __init__(self,policy,stats):
        self.net=policy
        self.stats=stats
        self.history=initial()
        self.hazard=0.
    def choose(self,s):
        obs=encode(s)
        out=self.net.decide([obs],self.history)
        self.history=out.history
        choice=self.select(s,obs,out.scores[0])
        tiles=None
        if 1<=choice<=4:tiles=self.net.positions(out,[choice])[0]
        return self.resolve(s,obs,choice,tiles)

    def select(self,s,obs,scores):
        probability=float(scores[1:].sum())
        self.current=round(probability,4)
        self.override=False
        allowed=np.flatnonzero(obs['card_mask'][1:5])
        target,danger,supported=threat(s)
        urgent=target is not None and danger>=.70 and not supported and target.age<.23
        self.hazard=1.-(1.-self.hazard)*(1.-probability)
        if probability>=.18 or self.hazard>=.57:
            choice=1+int(np.argmax(scores[1:]))
            self.hazard=0.
        else:choice=0
        if choice>=5:return choice
        if not len(allowed) or s.elapsed<4 or s.elapsed>=300:return 0
        if urgent and target.key and (not choice or not hit(s.hand[choice-1].key,target)):
            options=[]
            for idx in allowed:
                k=s.hand[idx].key
                if k in OFFENSE or k in {'mirror','clone','rage','elixir-collector'}:continue
                c=CARDS[k]
                if not hit(k,target):continue
                weight=float(scores[1+idx])*.65
                if c['kind']=='spell':weight-=.45
                if target.key in SWARM and k in SPLASH|{'arrows','zap','the-log','barbarian-barrel'}:weight+=.65
                if target.key in RESET and k in ('zap','electro-wizard','electro-spirit'):weight+=.7
                if c['kind']=='building' and CARDS[target.key]['target_buildings']:weight+=.7
                if k in TANK_KILLERS and target.estimate>=1500:weight+=.55
                stat=self.stats.association(target.key,k)
                if stat:weight+=min(.48,2*stat['rate'])
                weight+=.16 if target.air and c['hits_air'] else 0.
                weight-=max(0,c['cost']-CARDS[target.key]['cost']-1)*.095
                options.append((weight,int(idx)+1))
            if options and max(options)[0]>=.08:
                self.override=True
                self.hazard=0.
                return max(options)[1]
            if choice and target.air:return 0
        return choice

    def resolve(self,s,obs,choice,tiles):
        target,danger,supported=threat(s)
        p=self.current
        if not choice:
            if not any(obs['card_mask'][1:]):
                reserve=min((s.cost(c.key) or 11 for c in s.hand[:4] if c.key and c.score>=.5),default=0)
                if not reserve or reserve>10:return sealed(s,'Check the hand')
                if reserve>s.elixir:
                    return wait(f'Build to {reserve} elixir','No confidently identified card in hand is affordable yet.',p=p)
            ability=potential_ability(s)
            if ability:return wait('Check the ability',ability,'ability',p)
            if target and not supported:
                name=label(target.key) if target.key else 'A level badge'
                if not target.key:
                    return wait(f'Watch the {lane(target.x)} lane','An enemy badge is visible, but the troop is unclear. Confirm it before spending.','visibility',p)
                return wait(f'Watch the {lane(target.x)} lane',f'{name} is approaching. Keep elixir for the response and wait for a better trade.',p=p)
            if supported:return wait('Let the defense work','Your defender is in range. Hold the next card until the exchange resolves.',p=p)
            if s.elixir>=9.65:return wait('Check both bridges','The bar is full. Look for a safe cycle while the next read settles.',p=p)
            return wait('Hold elixir','No immediate threat is visible. Keep your options open until they commit.',p=p)
        if choice>=5:
            k,cost,ready=s.ability[choice-5]
            if not ready or cost>s.elixir:return sealed(s)
            return Call('ability',f'{label(k)} ability','Use the available ability in the current exchange.',
                        f'{SHORT.get(k,label(k))} ability',choice,k,cost=cost,chance=p)
        card=s.hand[choice-1]
        k=card.key
        if not k or not obs['card_mask'][choice]:return sealed(s)
        key=s.last if k=='mirror' else k
        c=CARDS[key]
        legal=placements(k,s)
        cell=best_tile(tiles,legal)
        if cell is None:return sealed(s,'Check the placement')
        source='policy'
        if self.override:
            cell=placement_fallback(key,target,legal)
            source='defense'
        if key in AREA:
            targets=[u for u in s.units if u.enemy and u.key and hit(key,u) and u.age<.3 and near_target(key,cell,u)]
            if not targets:
                if self.override and target and hit(key,target):
                    cell=placement_fallback(key,target,legal)
                    if not near_target(key,cell,target):return wait('Hold the spell','The threat is outside the legal cast area.','visibility',p)
                else:
                    return wait(f'Hold {label(k)}','No clear target in the suggested area. Save the spell for confirmed value.','visibility',p)
        if key in ('clone','rage') and not any(not u.enemy and near_target(key,cell,u) for u in s.units):
            return wait('Wait for support','No friendly push is clearly visible in the spell area.','visibility',p)
        x=cell%18+.5;y=cell//18+.5
        if c['kind']=='troop' and not c['anywhere'] and y>15 and k!='mirror':
            return sealed(s,'Check the tile')
        where=text_tile(x,y,c['kind']=='spell')
        why=explain(s,k,x,y,target,supported)
        title=label(k) if k!='mirror' else 'Mirror '+label(s.last)
        urgent=target and not supported and danger>=.7 and y<16
        return Call('play',title,why,f'{SHORT.get(k,title)}. {where}.',choice,k,x,y,where,
                    'defend' if urgent else 'play',source,s.cost(k),p,target.key if target else None)
