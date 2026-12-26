import {$,all,icon,make,clock,percent,line,paragraph,download,notify,modal,option} from './ui.js';

const names={hero:'Hero ',evo:'Evo ',normal:''};
const side=x=>x<7.5?'Left':x>10.5?'Right':'Center';
const fmt=(key,form,cards)=>key?(names[form]||'')+(cards[key]?.name||key):'Unclear';
const joinName=(hand,cards)=>hand.map(c=>fmt(c.key,c.form,cards)).join(' / ');
const pointLabel=a=>a?.x!=null?'Column '+(Math.floor(a.x)+1)+', row '+(Math.floor(a.y)+1)+' from your back left':'';
const isMove=row=>row?.active&&row.advice.action!=='wait';
function cueKey(row) {
  if (!row.active) return '';
  const a=row.advice;
  return a.action==='play'?a.key+'-'+side(a.x):a.title;
}
function keyChange(prev,row) {
  if (!prev) return isMove(row)||row.active;
  if (row.t<prev.t) return false;
  const dt=row.t-prev.t;
  if (isMove(row)) return cueKey(prev)!==cueKey(row)||dt>=5;
  if (row.advice.origin==='visibility')return false;
  return dt>=3 && (row.advice.title!==prev.advice.title||dt>=9);
}
export class Readout {
  constructor(setup,seek) {
    this.setup=setup;
    this.jump=seek;
    this.tab='calls';
    this.cards=setup.cards;
    this.name=(k,f='normal')=>fmt(k,f,this.cards);
    this.thumbs=[];
    for(let i=0;i<5;i++) {
      const e=make('div','card'+(i===4?' next':''));
      if (i===4)e.append(make('span','upnext','Next'));
      const frame=make('div','thumb');
      const canvas=make('canvas');
      canvas.width=100;canvas.height=120;canvas.hidden=true;
      const cost=make('span','cost'),name=make('span','name','—');
      frame.append(canvas,cost);
      cost.hidden=true;
      e.append(frame,name);
      $('hand').append(e);
      this.thumbs.push({e,canvas,cost,name});
    }
    for(const btn of all('[data-panel]'))btn.onclick=()=>this.switch(btn.dataset.panel);
    $('export').onclick=()=>this.export();
    this.reset();
  }
  reset(known=null,canSeek=true) {
    this.stored=!!known;
    this.seekable=canSeek;
    this.log=[];
    this.seen=[];
    this.lastTime=-10;
    this.live=null;
    this.index=-1;
    this.limit=null;
    this.aimKey='';
    this.rowSignature='';
    this.handSignature='';
    this.logButtons=[];
    if (known) {
      for(const row of known) this.record(row);
    }
    this.list();
    this.pending('Reading the match…','Keep the clock, field and hand visible.');
  }
  pending(title,reason) {
    this.live=null;
    $('aim').hidden=true;
    $('pins').replaceChildren();
    this.aimKey='';
    this.text(title,'',reason);
    $('flags').hidden=true;
    $('clock').textContent='–:––';
    $('elixir').textContent='–';
    $('phase').textContent='–';
    $('activeDeck').firstElementChild.textContent='Deck settings';
    this.handSignature='';
    for(const c of this.thumbs) {
      c.canvas.hidden=c.cost.hidden=true;
      c.e.classList.remove('active');
      c.name.textContent='—';c.e.removeAttribute('title');
    }
    if (this.tab!=='calls') this.details();
  }
  switch(name) {
    this.tab=name;
    for (const btn of all('[data-panel]')) {
      const active=btn.dataset.panel===name;
      btn.setAttribute('aria-pressed',active);
      $(btn.dataset.panel).hidden=!active;
    }
    if (name!=='calls')this.details();
    else this.highlight(this.lastTime,true);
  }
  text(title,where,reason) {
    const sig=[title,where,reason].join(' ');
    if(sig===this.rowSignature)return;
    this.rowSignature=sig;
    $('title').textContent=title;
    $('title').classList.toggle('long-title',title.length>13);
    $('place').hidden=!where;
    $('place').lastElementChild.textContent=where||'';
    $('why').textContent=reason;
  }
  observe(row,frame,markers,force=false) {
    if (!row.active) {
      this.pending(row.phase==='calibrating'?'Checking the frame':'Looking for a battle',row.reason);
      this.highlight(row.t);
      return;
    }
    this.live=row;
    const a=row.advice;
    this.text(a.title,a.where,a.reason);
    $('clock').textContent=row.clock;
    $('elixir').textContent=Math.floor(row.elixir);
    $('phase').textContent=row.phase+'×';
    $('activeDeck').firstElementChild.textContent=row.inferred?'Detected deck · '+Object.keys(row.deck).length+'/8':'Selected deck';
    const warnings=[...row.limitations];
    if (row.ability && row.ability!==a.reason)warnings.push(row.ability);
    const msg=warnings.join(' · ');
    $('flags').hidden=!msg;
    if(msg && $('flags').textContent!==msg)$('flags').replaceChildren(icon('caution'),make('span','',msg));
    this.showHand(row,frame,force);
    this.mark(row,markers);
    if(!this.stored && this.record(row))this.list();
    this.highlight(row.t);
    if(this.tab!=='calls')this.details();
  }
  showHand(row,frame,force) {
    const selected=isMove(row)?row.advice.slot:0;
    const sig=row.hand.map(c=>c.key+c.form).join('/')+':'+selected;
    const changed=this.handSignature!==sig;
    if (!changed&&!force&&Math.abs(row.t-this.thumbTime)<.75)return;
    this.thumbTime=row.t;
    this.handSignature=sig;
    row.hand.forEach((card,i)=>{
      const {e,canvas,cost,name}=this.thumbs[i];
      const meta=this.cards[card.key];
      const visible=Boolean(meta&&frame&&row.hand_boxes?.[i]);
      e.classList.toggle('active',i+1===selected);
      name.classList.toggle('unknown',!meta);
      name.textContent=meta?.name||'Unclear';
      cost.textContent=card.key==='mirror'?'?':card.key==='spirit-empress'?(row.elixir>=6?6:3):meta?.cost;
      cost.hidden=!meta;
      e.title=(i<4?'Slot '+(i+1):'Next')+' · '+this.name(card.key,card.form)+(card.key?' · reading score '+percent(card.score):'');
      canvas.hidden=!visible;
      if (visible) {
        const [x,y,w,h]=row.hand_boxes[i];
        const ctx=canvas.getContext('2d',{alpha:false});
        ctx.drawImage(frame,x*frame.width,y*frame.height,w*frame.width,h*frame.height,0,0,canvas.width,canvas.height);
      }
    });
  }
  mark(row,markers) {
    const see=Boolean(row?.point);
    const aim=$('aim');
    aim.hidden=!see;
    if(see) {
      const sig=row.advice.key+' '+side(row.advice.x);
      aim.style.left=100*row.point[0]+'%';
      aim.style.top=100*row.point[1]+'%';
      $('paper').title=pointLabel(row.advice);
      if (sig!==this.aimKey) {
        aim.classList.remove('spot');
        void aim.offsetWidth;
        aim.classList.add('spot');
      }
      this.aimKey=sig;
    } else {this.aimKey='';$('paper').removeAttribute('title')}
    $('pins').replaceChildren();
    if (markers && row?.actors) {
      for(const unit of row.actors) {
        const pin=make('span',unit.key?(unit.enemy?'enemy':''):'unknown');
        pin.style.left=100*unit.point[0]+'%';
        pin.style.top=100*unit.point[1]+'%';
        $('pins').append(pin);
      }
    }
  }
  record(row) {
    if (!row.active)return false;
    if (row.last_play && !this.seen.some(x=>x.key===row.last_play&&Math.abs(row.t-x.t)<1.6))this.seen.push({key:row.last_play,t:row.t});
    let k=this.log.length;
    while (k>0 && this.log[k-1].t>row.t)k--;
    if (Math.abs((this.log[k]?.t??Infinity)-row.t)<.22 || !keyChange(this.log[k-1],row))return false;
    this.log.splice(k,0,row);
    if(this.log.length>1500)this.log.shift();
    return true;
  }
  list() {
    const block=$('calls');
    const old=block.scrollTop;
    this.index=-1;
    $('ticks').replaceChildren();
    this.logButtons=this.log.map((row,i)=>{
      const a=row.advice;
      const el=make(this.seekable?'button':'div','logline');
      const symbol=isMove(row)?(a.urgency==='defend'||a.action==='ability'?'defend':'aim'):'wait';
      const hint=a.where||row.clock+' · '+Math.floor(row.elixir)+' elixir';
      el.append(make('time','',clock(row.t)),icon(symbol),make('b','',a.title),make('span','hint',hint));
      el.title=a.reason;
      if (this.seekable) {
        el.append(icon('right'));
        el.onclick=()=>{this.jump(row.t,row);this.highlight(row.t,true)};
      }
      if (isMove(row)&&this.duration>0) {
        const tick=make('span');
        tick.style.left=(100*row.t/this.duration)+'%';
        $('ticks').append(tick);
      }
      return el;
    });
    if(this.logButtons.length)block.replaceChildren(...this.logButtons);
    else block.replaceChildren(make('p','blank','Play a battle to collect coaching decisions here.'));
    $('export').disabled=!this.log.length;
    block.scrollTop=old;
  }
  highlight(t,force=false) {
    this.lastTime=t;
    let idx=this.log.length-1;
    while(idx>=0&&this.log[idx].t>t+.012)idx--;
    if(idx===this.index&&!force)return;
    this.logButtons[this.index]?.classList.remove('now');
    this.logButtons[this.index]?.removeAttribute('aria-current');
    this.index=idx;
    const el=this.logButtons[idx];
    if (!el)return;
    el.classList.add('now');
    el.setAttribute('aria-current','true');
    const block=$('calls');
    if(!block.hidden && (force||!block.contains(document.activeElement))) {
      const top=el.getBoundingClientRect().top-block.getBoundingClientRect().top+block.scrollTop;
      if(force || top<block.scrollTop || top+el.offsetHeight>block.scrollTop+block.clientHeight) {
        block.scrollTop=Math.max(0,top-Math.floor((block.clientHeight/el.offsetHeight-1)/2)*el.offsetHeight);
      }
    }
  }
  details() {
    const row=this.live,tab=$(this.tab),parts=[];
    if (!row)return tab.replaceChildren(make('p','blank','Waiting for a clear view of the match.'));
    if(this.tab==='opponent') {
      const seen=Object.entries(row.enemy_deck);
      parts.push(make('h3','','Seen so far · '+seen.length+'/8'));
      const chips=make('div','chips');
      for(const [card,f] of seen)chips.append(make('span','',this.name(card,f)));
      if (!seen.length)parts.push(paragraph('Waiting for a clear opposing troop or a visible opponent hand.'));
      else parts.push(chips);
      if(row.enemy_elixir!=null)parts.push(line('Visible elixir',row.enemy_elixir+' / 10'));
      if(row.sightings.length)parts.push(line(row.tv?'Recent plays':'Recent sightings',row.sightings.map(k=>this.name(k)).join(' → ')));
      if(row.reply){
        const play=row.reply;
        parts.push(make('h3','','Response pattern'),line(this.name(play.after)+' → '+this.name(play.key),percent(play.probability)));
        parts.push(paragraph('Estimated chance of this reply within four seconds in similar match logs. It can appear here only when the card is in your hand.'));
      }
      if(row.next_play?.length){
        parts.push(make('h3','','Possible next play'));
        for(const pred of row.next_play)parts.push(line(this.name(pred.key),percent(pred.probability)));
        parts.push(paragraph('Estimated from recent plays. The chances assume a complete history. Missed plays can change the forecast.'));
      }
      if(row.forecast.length) {
        parts.push(make('h3','','Possible remaining cards'),paragraph('Model estimates of deck membership. Play order is unknown.'));
        for(const pred of row.forecast)parts.push(line(this.name(pred.key),percent(pred.probability)));
      } else if(seen.length<8) parts.push(paragraph('No hidden card clears the forecast threshold yet.'));
      if (!row.tv) parts.push(paragraph('In player view, similar or spawned troops can make the opponent deck uncertain.'));
      else parts.push(paragraph('Replay view includes both hands. Advice is for the bottom player.'));
    } else {
      if (row.point)parts.push(line('Placement',pointLabel(row.advice)));
      const fmtHP=i=>row.hp[i]!=null?row.hp[i].toLocaleString('en-US'):'—';
      parts.push(line('Your towers · left / right',fmtHP(1)+' / '+fmtHP(2)),line('Their towers · left / right',fmtHP(4)+' / '+fmtHP(5)));
      if(row.hp[0]!=null||row.hp[3]!=null)parts.push(line('King HP · you / them',fmtHP(0)+' / '+fmtHP(3)));
      parts.push(make('h3','','Detected units · '+row.actors.length));
      if(!row.actors.length)parts.push(paragraph('No distinct unit is visible to the detector.'));
      for(const u of row.actors) {
        const entry=line((u.enemy?'Opponent · ':'You · ')+(u.key?this.name(u.key,u.form):'Unclear troop'),side(u.x)+' · '+(u.air?'Air':'Ground')+(u.bar!=null?' · ~'+percent(u.bar)+' HP':''));
        entry.firstElementChild.className=u.key?(u.enemy?'foe':'mine'):'unknown';
        parts.push(entry);
      }
      if(row.association) {
        const a=row.association;
        parts.push(paragraph('In '+a.after.toLocaleString()+' of '+a.opportunities.toLocaleString()+' training examples, players with '+this.name(a.play)+' in their deck used it within four seconds of '+this.name(a.enemy)+'. Success depends on the situation.'));
      }
      parts.push(paragraph('The target marks a suggested tile. Unit health is an estimate from visible bars. Turn on markers to show friendly, opposing and unidentified units in aqua, red and amber.'));
    }
    tab.replaceChildren(...parts);
  }
  showDeck(edit) {
    const row=this.live;
    const cards=Object.entries(row?.deck||{});
    const parts=cards.map(([k,f],i)=>line((i+1)+' · '+this.name(k,f),this.cards[k]?.cost+' elixir'));
    const desc=row?.inferred?'The reader adapts when it sees cards outside the selected deck. Some forms only appear when charged.':'The selected deck supplies context. The visible cards and elixir determine what you can play.';
    modal('Deck in this match',paragraph(desc),...parts,option('stack','Edit preferred deck','Applies to new analyses',edit));
  }
  export() {
    if(!this.log.length)return notify('There are no decisions yet.');
    const rows=[['Recording time (s)','Match clock','Elixir','Action','Call','Slot','Column (1 = left)','Row (1 = home)','Placement','Reason','Source','In hand','Next','What the player played within 3s','Warnings','Predicted opponent card','Model score']];
    for(const r of this.log){
      const a=r.advice;
      const played=this.seen.filter(x=>x.t>=r.t&&x.t<r.t+3).sort((l,r)=>l.t-r.t)[0];
      rows.push([r.t,r.clock,r.elixir,a.action,a.title,a.action==='play'?a.slot:'',a.x==null?'':a.x+.5,a.y==null?'':a.y+.5,a.where,a.reason,a.origin,joinName(r.hand.slice(0,4),this.cards),this.name(r.hand[4].key),played?this.name(played.key):'',r.limitations.join(' / '),r.next_play?.length?this.name(r.next_play[0].key):'',r.next_play?.[0]?.probability??'']);
    }
    download('Skycoach review.csv',rows);
  }
}
