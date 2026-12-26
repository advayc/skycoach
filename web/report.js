import {$,make,paragraph,download,link} from './ui.js';

const num=n=>Number(n).toLocaleString('en-US');
const rate=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—';
const pp=n=>(n>0?'+':'')+(n*100).toFixed(1);
const tech={timed:'Timed policy',sample:'Sampled policy',noability:'Without abilities',coach:'Simplified, instant',delay:'Baseline, 0.5 s',projection:'Coach, 0.5 s',revised:'No lead',rescue:'Fallback'};
const names={'coach-final':'P.E.K.K.A','coach-final-mixed':'Other decks','coach-control':'P.E.K.K.A control','coach-13':'Early P.E.K.K.A','coach-mixed':'Early mixed','public-state':'Full observations','ablation-13':'Component tests','development':'Tuning'};
const opponent=k=>k==='scripted'?'Scripted':'Kylmaro';
function group(title,desc){
  const section=make('section');
  section.append(make('h2','',title));
  if(desc)section.append(paragraph(desc));
  return section;
}
function bars(rows){
  const root=make('div','bars');
  for(const [title,top,bottom,neutral] of rows){
    const bar=make('div','bar'),capt=make('div'),stat=make('span');
    stat.append(make('small','',num(top)+' / '+num(bottom)),make('b','',rate(top,bottom)));
    capt.append(make('span','',title),stat);
    const g=make('div','gauge'),fill=make('i',neutral?'neutral':'');
    g.setAttribute('aria-hidden','true');
    fill.style.width=(bottom?Math.min(top/bottom,1)*100:0)+'%';
    g.append(fill);
    bar.append(capt,g);
    root.append(bar);
  }
  return root;
}
function figures(items) {
  const e=make('div','figures');
  for(const [number,title] of items){
    const x=make('div');
    x.append(make('b','',number),make('span','',title));e.append(x);
  }
  return e;
}
function table(title,labels,rows) {
  const e=make('details'),body=make('div','tablewrap'),t=make('table');
  e.append(make('summary','',title),body);body.append(t);
  t.setAttribute('aria-label',title);
  [labels,...rows].forEach((row,idx)=>{
    const r=make('tr');
    row.forEach(cell=>r.append(make(idx?'td':'th','',cell)));
    t.append(r);
  });
  return e;
}
function trials(records,keys) {
  return keys.flatMap(key=>(records[key]||[]).map(row=>({...row,group:names[key],source:key})));
}
function scoreTable(text,data){
  return table(text,['Series','Policy','Opponent','W / L / D','95% interval','Blocked','Plays','Abilities','Illegal','Faults'],
    data.map(g=>[g.group,tech[g.mode]||g.mode,opponent(g.opponent),[g.wins,g.losses,g.draws].join(' / '),g.ci?.map(v=>rate(v,1)).join(' to ')||'—',num(g.blocked),num(g.played),num(g.abilities),g.illegal,g.faults]));
}
function simulation(data,rows) {
  const set=data.sim;
  const exact=set['coach-final']||[], other=set['coach-final-mixed']||[];
  const current=exact.concat(other);
  const sim=group('Simulated matches','CRForge supplied unit identities and positions. The coach received simplified observations four times per second. Each play had a 0.5 second delay. Every matchup ran from both seats. No screen reading or human reaction was tested.');
  const duo=make('div','duo');
  const sum=k=>current.reduce((v,x)=>v+x[k],0);
  const panel=(name,items,desc)=>{
    const p=make('div');
    p.append(make('h3','',name),bars(items.map(g=>['Wins vs. '+opponent(g.opponent),g.wins,g.n,g.opponent!=='scripted'])),paragraph(desc));return p;
  };
  if(exact.length)duo.append(panel('P.E.K.K.A Bridge Spam',exact,'The default deck uses the levels in the supplied screenshot. Opposing decks are level 13.'));
  if(other.length)duo.append(panel('Other decks',other,'Twenty decks at level 11. Each was paired with one opposing deck and seed.'));
  if(current.length){
    sim.append(duo,paragraph('Across '+num(sum('n'))+' matches, the simulator recorded '+num(sum('played'))+' card plays and '+num(sum('abilities'))+' ability uses. The final legality check blocked '+num(sum('blocked'))+' inputs. The engine logged '+num(sum('illegal'))+' illegal actions and '+num(sum('faults'))+' faults.'));
  } else sim.append(paragraph('No complete match series is available yet.'));
  const paired=data.paired||[];
  if(paired.length){
    sim.append(make('h3','','Did the new coach win more?'));
    for(const x of paired){
      const ci=x.ci.map(pp).join(' to ');
      sim.append(paragraph(opponent(x.opponent)+' opponent · '+x.coach+' wins vs. '+x.control+' for the baseline in '+x.n+' matched games. The difference was '+pp(x.delta)+' percentage points (95% interval '+ci+').'));
      rows.push(['Paired change',opponent(x.opponent),x.coach,x.n,rate(x.coach,x.n),'','',pp(x.delta),'percentage points',pp(x.ci[0]),pp(x.ci[1])]);
    }
    sim.append(paragraph('Both versions used the same decks, seeds, seats and 0.5 second delay. The baseline is the earlier recommender. It also treated every unit as full health, did not project movement, never used abilities and paused longer after each play, so the difference covers all of these changes together. Intervals resample entire two-seat matchups together. An interval crossing zero leaves the direction uncertain. These trials cannot predict a player’s win rate.'));
  }
  const runs=Object.entries(data.provenance||{});
  if(runs.length){
    // The local date of the run, independent of the viewer's time zone.
    const when=x=>{
      const m=typeof x.finished==='string'&&/^(\d{4})-(\d{2})-(\d{2})/.exec(x.finished);
      return m?new Date(Date.UTC(+m[1],m[2]-1,+m[3])).toLocaleDateString('en-US',{month:'short',day:'numeric',year:'numeric',timeZone:'UTC'}):'date unknown';
    };
    sim.append(paragraph('Recorded runs: '+runs.map(([k,x])=>names[k]+' · '+x.games+' games · code '+x.commit+(x.dirty?' with local changes':'')+' · '+when(x)).join('; ')+'. Each report has a provenance file with the code, model and simulator digests.'));
  }
  const basic=trials(set,Object.keys(names));
  const detail=scoreTable('All series and controls · '+num(basic.reduce((a,g)=>a+g.n,0))+' games',basic);
  detail.append(paragraph('The early, tuning and component runs informed development. The full-observation reference saw simulator features and legal action masks, including ability availability. Those scores are separate from the visual coach.'));
  sim.append(detail);
  for (const g of basic)rows.push([g.group,(tech[g.mode]||g.mode)+' / '+opponent(g.opponent),g.wins,g.n,rate(g.wins,g.n),g.blocked,g.illegal,'','win rate',...(g.ci||[]).map(n=>rate(n,1)),g.losses,g.draws,g.played,g.abilities,g.faults]);
  return sim;
}
function latency(r,rows){
  const m=r.latency;
  const speed=group('Local response time');
  if(m) {
    speed.append(figures([[m.p50+' ms','Median'],[m.p95+' ms','95th percentile'],[m.p99+' ms','99th percentile']]),
      paragraph(num(m.n)+' frames after '+m.warmup+' warmup frames on '+m.chip+' with '+m.backend+'. '+m.description),
      table('Time by stage',['Stage','Median','95th percentile','99th percentile','Slowest'],Object.entries(m.parts).map(([k,v])=>[k,...['p50','p95','p99','max'].map(p=>v[p]+' ms')])));
    const d=m.detector;
    if(d)speed.append(paragraph('On the same base detector, median inference took '+d.coreml.p50+' ms in Core ML vs. '+d.onnx.p50+' ms on the CPU. This comparison covers only that detector. The complete coach runs several models.'));
    function addStage(label,v){
      for(const k of ['p50','p95','p99','max'])rows.push(['Time · '+label,k,'',v.n,'','','',v[k],'ms']);
    }
    for(const [stage,v] of Object.entries(m.parts))addStage(stage,v);
    if(d){addStage('Base Core ML',d.coreml);addStage('Base CPU',d.onnx)}
    if(r.accelerator){
      speed.append(table('Core ML checks against the CPU',['Model','Matching labels','Total','CPU median','Core ML median'],Object.entries(r.accelerator).map(([k,v])=>[k,num(v.same),num(v.total),v.onnx.p50+' ms',v.coreml.p50+' ms'])));
      for(const [k,v] of Object.entries(r.accelerator)){
        addStage(k+' Core ML',v.coreml);addStage(k+' CPU',v.onnx);
        rows.push(['Accelerator agreement',k,v.same,v.total,rate(v.same,v.total)]);
      }
    }
  }else speed.append(paragraph('No timed run is included. The example replays normally use saved analysis.'));
  speed.append(paragraph('A matched Skydive benchmark was unavailable. These results cannot establish a 100× speedup.'));
  return speed;
}
function sources(r){
  const info=group('Evidence and limits');
  info.append(paragraph(num(r.replays.train+r.replays.dev+r.replays.test)+' public match logs contained '+r.replays.deck_overlap['8'].sides+' sides with the exact default deck and '+r.replays.deck_overlap['7'].sides+' with seven cards in common. The three forecasts use held-out replay logs with clean event histories. A missed play on video can change later predictions.'));
  const refs=[['Player clips','https://github.com/Keschler/cr-bot/tree/61e539a1d6d0a21e8a64443ea020413f19520b9d/data/video_clips'],['Desktop frames','https://github.com/rohin19/Clash-Quant/tree/422b21ec8c0fbe158213c94a6a45e77f370855b6/clash-vision/data/frames'],['TV Royale','https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays'],['AlphaClash','https://huggingface.co/datasets/josefbednar/alphaclash-replays'],['KataCR','https://github.com/wty-yy/Clash-Royale-Detection-Dataset'],['Detector','https://huggingface.co/SudhishNeel/clash-royale-detector'],['Strategy labels','https://github.com/houseworthe/claude-royale/tree/70ecc8cc0c2622e3af501cdd3ee757d215a04a92/eval'],['Match logs','https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115'],['Plan C','https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need'],['CRForge','https://github.com/voonhous/crforge'],['TowerBench','https://github.com/ofthevalley/towerbench-eval']];
  const links=paragraph('');
  for(const [n,url] of refs){if(links.hasChildNodes())links.append(' · ');links.append(link(n,url))}
  info.append(links);
  return info;
}
export function drawResults(setup){
  const report=$('report'),r=setup.report;
  report.replaceChildren();
  $('downloadReport').disabled=!r;
  if(!r){
    report.append(paragraph('Run the benchmark suite to load these measurements.'));
    return;
  }
  const rows=[['Group','Metric','Hits or wins','Total','Rate','Blocked','Illegal','Value','Unit','95% low','95% high','Losses','Draws','Plays','Abilities','Faults']];
  function show(name,metrics){
    for(const [metric,hit,n] of metrics)rows.push([name,metric,hit,n,rate(hit,n)]);
    return bars(metrics);
  }
  function pair(section,...parts){
    const duo=make('div','duo');
    for(const [title,metrics,description] of parts){
      const panel=make('div');
      panel.append(make('h3','',title),show(title,metrics),paragraph(description));
      duo.append(panel);
    }
    section.append(duo);
  }
  const h=r.hud,f=r.field,a=r.forecast[4],ct=r.counts,p=r.perspective,d=r.decks,s=r.strategy;
  const v=r.modern?.coach,b=r.modern?.single;
  const vision=group('What the coach can see','The reader handles the hand and clock more reliably than moving units. Check the highlighted card and placement before acting on a cue.');
  if(p&&v&&b)pair(vision,
    ['Player view',[
      ['Hand slots',p.correct,p.slots],['Entire hands',p.exact,p.complete],['Match clock',p.clock,p.frames],['Readable elixir',p.mana,p.mana_known],['Frames accepted',p.accepted,p.frames,true]
    ],num(p.frames)+' frames from three public sources, including tall phone video and a desktop capture. Unreadable labels were skipped. Individual readings were scored even when the coach held back.'],
    ['Units in recent replays',[
      ['Unit and side · coach',v.correct,v.strong],['Unit and side · base detector',b.correct,b.strong,true],['Unit type alone · coach',v.correct_type,v.strong]
    ],v.strong+' clearly visible unit types per side across '+v.annotated+' labeled frames in '+v.replays+' held-out replays. Each type counts once per side per frame. Unclear units were omitted, so this checks recall only.']);
  if(p&&s){
    const judgment=group('How useful were the calls?');
    pair(judgment,
      ['Player-view checks',[
        ['Card, cost and tile agree',p.consistent,p.checked],['End screen suppressed',p.end_suppressed,p.end_frames]
      ],'In '+p.play_frames+' frames with a play suggestion, the reference checks covered the hand, elixir and static placement mask. Timing, enemy counters and dynamic hazards can still make a play fail.'],
      ['Card choice in example positions',[
        ['One of the accepted choices',s.accepted,s.screens],['First choice',s.primary,s.screens,true],['Menus suppressed',s.negative_suppressed,s.negative]
      ],s.screens+' development screenshots with no prior history. '+s.unaffordable+' reference plays cost more than the visible elixir. This small test scores the card or a wait, without placement.']);
    report.append(vision,judgment);
  }else report.append(vision);
  report.append(simulation(r,rows));
  const model=group('Predicting the next exchange','These tests use '+num(r.replays.test)+' held-out battles. A common reply can be a poor tactical choice, so copying a recorded play and winning the exchange are different tests.');
  const t=r.turns?.heldout.all,q=r.replies?.heldout.overall;
  if(t&&q){
    pair(model,['Next opposing card',[
      ['First guess',t.hits,t.examples],['One of three guesses',t.top3,t.examples],['Cycle baseline',t.cycle_hits,t.examples,true]
    ],'After each opposing play, predict that player’s next card using the visible play history. Each observation with a later play counts once.'],
    ['Replies within four seconds',[
      ['First guess',q.replies_correct,q.immediate],['One of three guesses',q.replies_top3,q.immediate],['Frequency baseline',q.association_baseline,q.immediate,true]
    ],'Given a known friendly deck, which card came next when a quick reply occurred? With silence also scored, the model matched '+rate(q.matched,q.n)+' of '+num(q.n)+' events.']);
    rows.push(['Replies','Including no response',q.matched,q.n,rate(q.matched,q.n)]);
  }
  model.append(make('h3','','Hidden cards after four reveals'),show('Deck forecast',[
    ['Best guess in remaining four',a.hits,a.sides],['Most popular unseen card',a.popular_hits,a.sides,true]]),
    table('Accuracy by number of cards revealed',['Revealed','Perspectives','Learned','Popularity'],Object.entries(r.forecast).map(([k,x])=>[k,num(x.sides),rate(x.hits,x.sides),rate(x.popular_hits,x.sides)])));
  for(const [k,x] of Object.entries(r.forecast)){
    rows.push(['Hidden card',k+' revealed',x.hits,x.sides,rate(x.hits,x.sides)],['Popularity',k+' revealed',x.popular_hits,x.sides,rate(x.popular_hits,x.sides)]);
  }
  const scope=group('Card coverage and replay checks',ct.cards+' base cards, '+ct.evo+' evolutions and '+ct.hero+' hero forms are listed. '+ct.policy+' base cards have a distinct action-model entry. Barbarian King has no dedicated policy entry.');
  if(d&&r.phone){
    const o=r.phone;
    pair(scope,['Whole decks over time',[
      ['Entire decks recovered',d.exact,d.sides],['Card identities recovered',d.matched,d.expected],['Distinct cards tested',d.unique,ct.cards,true]
    ],'Compared with recorded deck lists across '+num(d.frames)+' frames from '+d.videos+' replays. Twelve were selected for coverage and six at random. This checks base cards only. Barbarian King and Minion Giant were absent.'],
    ['Public phone replays',[
      ['Hand slots',o.correct,o.slots],['Entire hands',o.hands,o.frames],['Match clock',o.clocks,o.frames],['Elixir',o.mana,o.frames]
    ],o.matches+' Galaxy S21+ TV recordings at 4× speed with seven cards in common with the default deck. An actual iPhone Mirroring session remains untested.']);
    rows.push(['Deck agreement','Accepted slots in expected deck',d.in_deck,d.slots,rate(d.in_deck,d.slots)]);
  }
  pair(scope,['TV Royale previews',[
    ['Hand slots',h.tv.correct,h.tv.total],['Entire hands',h.tv.hand_match,h.tv.n],['Match clock',h.tv.clock,h.tv.n],['Elixir',h.tv.elixir,h.tv.n],['Older isolated crops',h.hand_crops.base,h.hand_crops.n,true]
  ],'The first four checks use '+h.tv.n+' labeled replay previews. The older crops include empty slots.'],
  ['Older battlefield labels',[
    ['Detection precision',f.matched,f.predictions],['Detection recall',f.matched,f.truth],['Team on labeled crops',f.team_given_box,f.truth,true]
  ],num(f.frames)+' frames. Each correct detection needs a matching identity and at least 50% box overlap. Upstream training and model selection may overlap these data.']);
  const extra=[];
  if(r.video){
    extra.push(['Plays found in one practice replay',r.video.hits,r.video.truth],['Correctly tracked changes',r.video.hits,r.video.predictions]);
  }
  if(r.king)extra.push(['Active King Tower health read correctly',r.king.right,r.king.active],['Inactive King Tower reads avoided',r.king.inactive-r.king.false,r.king.inactive]);
  if(r.vitals)extra.push(['Visible health bars located',r.vitals.confirmed,r.vitals.bars]);
  if(extra.length){
    const detail=table('Additional tracking checks',['Check','Hits','Total','Rate'],extra.map(([title,x,y])=>[title,num(x),num(y),rate(x,y)]));
    detail.append(paragraph('Play tracking allows a two-frame tolerance on a development video. Active King Tower labels come from three development replays. Health bars use visible pixel fill as a proxy for remaining health.'));
    scope.append(detail);
    for(const [title,x,y] of extra) rows.push(['Tracking',title,x,y,rate(x,y)]);
  }
  report.append(model,latency(r,rows),scope,sources(r));
  $('downloadReport').onclick=()=>download('Skycoach benchmarks.csv',rows.map(row=>Array.from({length:rows[0].length},(_,i)=>row[i]??'')));
}
