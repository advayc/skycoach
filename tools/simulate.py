"""Paired, deterministic headless evaluation. Does not connect to a game or a device.

Public-observation scores measure the policy with simulator observations and legal
actions. They must never be described as scores for the vision system or a human.
"""
from __future__ import annotations
import argparse, json, time, itertools
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from tools.catalog import CACHE,INSTALL,TABLES
from app import ROOT,MODEL,DATA
from tools import visible_sim, advanced_sim, provenance
from app.catalog import CARDS, DECKS, ROWS,FORMS
from app.policy import Policy,initial,best_tile
from crforge_env import VectorBattle,LadderConfig,SideSetup,ScriptedBot
from towerbench.bots.refs._planc import planc_crforge as pc

@dataclass(frozen=True)
class Match:
    seed:int
    home:int
    away:int
    seat:int
    level:int
    opponent:str
    mode:str

def slate(options):
    for repeat in range(options.repeat):
        for level,opponent,mode in itertools.product(options.levels,options.opponents,options.modes):
            for i in range(options.pairs):
                seed=options.seed+repeat*1000+i
                idx=1+i%20
                home=0 if not options.mixed else idx
                away=idx if not options.mixed else 1+(i+7+repeat*6)%20
                for seat in (0,1):
                    yield Match(seed,home,away,seat,level,opponent,mode)

def load_static(v):
    # Generated from the same pinned checkpoint by tools.adapter_config.
    # Don't allocate a second 13M-parameter model just to read two settings.
    cfg=pc.wrap_cfg(json.loads((ROOT/'data/adapter.json').read_text()))
    return pc.Static(pc.Layout.from_vector(v),list(v.buff_names),TABLES,net=None,cfg=cfg)

def setup(idx,level):
    d=DECKS[idx]
    cards=[CARDS[k]['row'] for k in d['cards']]
    flags=[FORMS[f] for f in d['forms']]
    levels=d.get('levels') if level==13 else None
    return cards, flags,SideSetup(towers=d['tower'],king_level=level,tower_level=level,card_levels=levels or [level]*8)

class Seat:
    def __init__(self, st, m, opposite=False):
        self.m=m
        self.p=1-m.seat if opposite else m.seat
        self.mode='sample' if opposite else m.mode
        self.a=pc.SeatAdapter(st)
        self.a.p=self.p
        self.rng=np.random.default_rng(m.seed+100003*int(opposite))
        self.state=initial()
        self.timing=0.
        self.events=[]
        self.actions=0
        self.abilities=0
        self.decisions=0
        self.closed=0
    def prepare(self,v,i):
        h,e=pc.split_obs(v.observations[i,self.p],self.a.S.L)
        self.mask=v.masks[i,self.p].astype(bool)
        self.obs,self.hand,self.abil=self.a.build(h,e,self.mask)
        self.tick=int(h[0])
        self.decisions+=1
        if self.mode=='noability':
            self.obs['card_mask'][5:]=False
        if self.mode in advanced_sim.MODES:
            return advanced_sim.prepare(self)
        if self.mode in ('coach','delay'):
            return visible_sim.prepare(self)
        return self.obs
    def pick(self,r,j):
        if self.mode in advanced_sim.MODES:return advanced_sim.pick(self,r.scores[j])
        if self.mode in ('coach','delay'):
            return visible_sim.pick(self,r.scores[j])
        chance=r.chance(j)
        if self.mode=='sample':
            act=chance>0 and self.rng.random()<chance
        elif self.mode=='threshold':act=chance>=.15
        elif self.mode in ('timed','noability'):
            self.timing=1-(1-self.timing)*(1-chance)
            act=chance>=.18 or self.timing>=.57
            if act:self.timing=0
        else: raise ValueError(self.mode)
        return r.best(j) if act else 0

    def resolve(self,sel,tiles):
        if self.mode in advanced_sim.MODES:return advanced_sim.resolve(self,sel,tiles)
        if self.mode in ('coach','delay'):return visible_sim.resolve(self,sel,tiles)
        if not sel:return 0
        if sel<=4:
            s=sel-1
            m=self.mask[1+s*576:1+(s+1)*576].reshape(32,18)
            legal=m[:,::-1] if self.p==0 else m
            cell=best_tile(tiles,legal)
            if cell is None:
                self.closed+=1
                return 0
            action=1+s*576+self.a.seat_tile_of_cell(cell)
            self.a.last_given=('play', self.hand[s],cell,None)
            self.actions+=1
        else:
            _,k,uid,_,card,_,_=self.abil[sel-5]
            action=self.a.S.L.first_ability+k
            self.a.last_given=('ability',card,-1,uid)
            self.abilities+=1
        assert self.mask[action]
        return int(action)

def act(v,seats,net):
    if not seats:return
    obs=[a.prepare(v,i) for i,a in seats]
    history=np.concatenate([a.state for i,a in seats],axis=1)
    r=net.decide(obs,history)
    choices=[a.pick(r,j) for j,(i,a) in enumerate(seats)]
    idx=[j for j,c in enumerate(choices) if 1<=c<=4]
    tiles={}
    if idx:
        out=net.positions(r,[choices[j] for j in idx],idx)
        tiles=dict(zip(idx,out))
    for j,(i,a) in enumerate(seats):
        a.state=r.history[:,j:j+1]
        v.actions[i,a.p]=a.resolve(choices[j],tiles.get(j))

def batch(v,st,matches,net,enemy,bot):
    assert len(matches)==v.count
    setups=[(setup(m.home,m.level),setup(m.away,m.level))[::1 if m.seat==0 else -1] for m in matches]
    v.reset([m.seed for m in matches],*[[d[j][i] for d in setups] for i in range(3) for j in range(2)])
    active=list(range(len(matches)))
    home=[Seat(st,m) for m in matches]
    away=[Seat(st,m,True) for m in matches]
    # The engine includes the opening countdown and the tiebreak damage phase.
    for step in range(1800):
        v.actions[:]=0
        act(v,[(i,home[i]) for i in active],net)
        act(v,[(i,away[i]) for i in active if matches[i].opponent=='kylmaro'],enemy)
        for i in active:
            a=away[i]
            if matches[i].opponent=='scripted':
                v.actions[i,a.p]=bot(v.observations[i,a.p],v.masks[i,a.p],a.rng)
        v.step()
        for i in list(active):
            if not v.dones[i]:continue
            a=home[i]; m=matches[i]
            info=v.seat_info(i,a.p)
            winner=info['winner']
            outcome='fault' if info['fault']!='none' else ('win' if winner==a.p else 'loss' if winner==1-a.p else 'draw' if winner==v.schema.winner_draw else 'unfinished')
            yield dict(seed=m.seed,seat=a.p,deck=DECKS[m.home]['slug'],other=DECKS[m.away]['slug'],
                level=m.level,opponent=m.opponent,mode=m.mode,result=outcome,crowns=info['crowns'],
                enemy_crowns=info['crowns_enemy'],seconds=info['tick']/20,plays=a.actions,abilities=a.abilities,
                decisions=a.decisions,illegal=info['illegal_total'],closed=a.closed,not_modelled=info['not_modelled'],
                fault=info['fault'],refused=a.a.stats['refused'],**({'sources':dict(a.category)} if hasattr(a,'category') else {}))
            active.remove(i)
        if not active:return
    raise TimeoutError('An episode failed to terminate by tick 9000.')

def record(args):
    """Provenance for this process: settings, imported code, model/data files and simulator inputs."""
    import crforge_env, towerbench
    settings={k:(str(v) if isinstance(v,Path) else v) for k,v in sorted(vars(args).items()) if k not in ('output','resume')}
    inputs={'models/planc-action.onnx':MODEL/'planc-action.onnx','models/planc-place.onnx':MODEL/'planc-place.onnx',
        'models/anticipation.onnx':MODEL/'anticipation.onnx','models/anticipation.json':MODEL/'anticipation.json',
        **{'data/'+p.name:p for p in sorted(DATA.iterdir()) if p.is_file()},
        'crforge/tables':TABLES,'crforge/install':INSTALL,'crforge/python':Path(crforge_env.__file__).parent,
        'towerbench/python':Path(towerbench.__file__).parent}
    if 'kylmaro' in args.opponents:
        inputs|={'.cache/kplan-action.onnx':ROOT/'.cache/kplan-action.onnx','.cache/kplan-place.onnx':ROOT/'.cache/kplan-place.onnx'}
    # Reports are outputs. Other series running at the same time rewrite them, so they never count as local changes.
    out=args.output.resolve()
    own=['reports']+([out.relative_to(ROOT).as_posix(),provenance.path_for(out).relative_to(ROOT).as_posix()] if ROOT in out.parents else [])
    return provenance.snapshot(settings,inputs,{'crforge':CACHE/'crforge','towerbench':CACHE/'towerbench-eval'},tuple(own))

def run(args):
    start=time.perf_counter()
    games=list(slate(args))
    total=len(games)
    net=Policy(threads=args.threads)
    enemy=Policy(ROOT/'.cache/kplan',args.threads) if 'kylmaro' in args.opponents else None
    if total%args.batch:raise ValueError('Choose a batch size dividing the number of games.')
    meta=record(args)
    meta.update(games=total,complete=0,started=provenance.now())
    base=0.
    results=[]
    if args.resume and args.output.is_file():
        previous=json.loads(args.output.read_text())
        # Repeat any partly-finished vector batch with the same padding and RNG.
        results=previous[:len(previous)//args.batch*args.batch]
        batch_keys=lambda m:(m.seed,m.seat,DECKS[m.home]['slug'],DECKS[m.away]['slug'],m.level,m.opponent,m.mode)
        stored=lambda r:tuple(r[k] for k in ('seed','seat','deck','other','level','opponent','mode'))
        if sorted(map(stored,results))!=sorted(map(batch_keys,games[:len(results)])):
            raise ValueError('Previous results use a different schedule.')
        old_path=provenance.path_for(args.output)
        if not old_path.is_file():
            raise ValueError('The previous results have no provenance record. Start a new output file.')
        old=json.loads(old_path.read_text())
        changed=provenance.differences(old,meta)
        if changed:
            raise ValueError('Previous results came from different code, inputs or settings ('+'; '.join(changed)+'). Start a new output file.')
        if len(results)==total and old.get('finished'):
            print('All',total,'games are already complete.',flush=True)
            return
        # The first segment's repository state stays on top. Each resume adds its own.
        resumed=old.get('resumed',[])+[dict(at=meta['started'],git=meta['git'])]
        meta.update(started=old['started'],resumed=resumed,git=old['git'],sources=old['sources'],code={**meta['code'],**old['code']})
        base=old.get('seconds',0.)
        print('Resuming after',len(results), 'complete games',flush=True)
        meta['complete']=len(results)
        provenance.write(args.output,meta)
    with VectorBattle(args.batch,2,install=INSTALL,tables=TABLES,config=LadderConfig(decision_ticks=5,level=11,tower_level=11)) as v:
        st=load_static(v);bot=ScriptedBot().bind(v)
        print('Games',total,'engine',v.data_version,'draw',v.schema.winner_draw,flush=True)
        meta['engine']=v.data_version
        for i in range(len(results),total,args.batch):
            for line in batch(v,st,games[i:i+args.batch],net,enemy,bot):
                if not results:
                    # A fresh run replaces the old record only once it replaces the old report.
                    provenance.write(args.output,meta)
                results.append(line)
                print(f'{len(results)}/{total}',round(time.perf_counter()-start,1),json.dumps(line),flush=True)
                tmp=Path(str(args.output)+'.tmp')
                tmp.write_text(json.dumps(results,indent=1)+'\n')
                tmp.replace(args.output)
            # Modules imported during the batch join the record before a later resume compares it.
            for k,digest in provenance.code().items():meta['code'].setdefault(k,digest)
            meta.update(complete=len(results),seconds=round(base+time.perf_counter()-start,1))
            provenance.write(args.output,meta)
    for k,digest in provenance.code().items():meta['code'].setdefault(k,digest)
    meta.update(finished=provenance.now(),seconds=round(base+time.perf_counter()-start,1))
    provenance.write(args.output,meta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    p.add_argument('--pairs',type=int,default=20)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--mixed',action='store_true')
    p.add_argument('--seed',type=int,default=43021)
    p.add_argument('--levels',type=int,nargs='+',default=[11])
    p.add_argument('--opponents',nargs='+',choices=['scripted','kylmaro'],default=['scripted','kylmaro'])
    p.add_argument('--modes',nargs='+',choices=['sample','timed','noability','threshold','coach','delay',*advanced_sim.MODES],default=['sample'])
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',type=Path,default=ROOT/'reports/public-state.json')
    run(p.parse_args())
