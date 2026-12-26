import {$,all,make,icon,notify,store,restore,equal,percent} from './ui.js';
const formLabel={normal:'Standard',evo:'Evolution',hero:'Hero'};
const byName=(a,b)=>a[1].name.localeCompare(b[1].name);
const simplify=t=>t.toLowerCase().replace(/[^a-z0-9]/g,'');
const copy=d=>({cards:[...d.cards],forms:[...d.forms]});
const mana=(key,c)=>key==='mirror'?'?':key==='spirit-empress'?'3/6':String(c.cost);

export class Deck {
  constructor(setup,onApply){
    this.cards=setup.cards;
    this.decks=setup.decks;
    this.sorted=Object.entries(this.cards).sort(byName);
    this.onApply=onApply;
    this.preferred=restore('deck',copy(this.decks[0]));
    if (this.preferred!==null&&!this.valid(this.preferred))this.preferred=copy(this.decks[0]);
    this.slot=0;
    this.saved=null;
    for(const d of this.decks)$('preset').add(new Option(d.name,d.slug));
    for(const i of [1,2,3,4,5,6,7])$('cost').add(new Option(i+(i===7?'+':'')+' elixir',i));
    $('preset').onchange=e=>this.load(this.decks.find(d=>d.slug===e.target.value)||this.saved);
    $('resetDeck').onclick=()=>this.load(this.decks[0]);
    $('autoDeck').onclick=()=>this.apply(null);
    $('useDeck').onclick=()=>this.apply(copy(this.draft));
    for(const e of [$('query'),$('kind'),$('cost')]) e.oninput=()=>this.results();
    $('deckPhoto').onclick=()=>$('deckFile').click();
    $('deckFile').onchange=async e=>{
      const file=e.target.files[0];
      e.target.value='';
      if(file)await this.read(file);
    };
    this.load(this.preferred||this.decks[0]);
  }
  valid(v) {
    return Array.isArray(v?.cards)&&v.cards.length===8&&new Set(v.cards).size===8&&v.cards.every(k=>Object.hasOwn(this.cards,k))&&Array.isArray(v.forms)&&v.forms.length===8&&v.forms.every((f,i)=>this.variants(v.cards[i]).includes(f));
  }
  variants(key) {
    const c=this.cards[key],out=['normal'];
    if(c.cycles)out.push('evo');
    if(c.hero)out.push('hero');
    return out;
  }
  apply(deck) {
    if(deck&&!this.valid(deck))return notify('Choose eight different cards with supported forms.');
    this.preferred=deck;
    const persisted=store('deck',deck);
    this.onApply(deck);
    this.draw();
    notify(persisted?(deck?'Deck saved. The public example keeps its own cards.':'Automatic deck detection is on.'):'Deck applied for this session.');
  }
  load(deck) {
    if(!deck)return;
    this.slot=0;
    this.draft=copy(deck);
    this.clear();
    this.draw();
  }
  clear(){
    $('query').value=$('kind').value=$('cost').value='';
  }
  select(i) {
    this.slot=i;
    this.clear();
    this.draw();
    if(innerWidth<=760)$('replace').scrollIntoView({block:'start'});
    $('query').focus({preventScroll:true});
  }
  draw() {
    const d=this.draft;
    const preset=this.decks.find(x=>equal(d,copy(x)));
    if(!preset) {
      this.saved=copy(d);
      if(!$('preset').querySelector('[value="custom"]'))$('preset').add(new Option('Custom deck','custom'));
    }
    $('preset').value=preset?.slug||'custom';
    const known=d.cards.filter(k=>k!=='mirror');
    $('avg').textContent=(known.reduce((v,k)=>v+this.cards[k].cost,0)/known.length).toFixed(1);
    $('avg').parentElement.title='Printed elixir costs. Mirror is excluded.';
    $('deckList').replaceChildren();
    d.cards.forEach((k,i)=>{
      const c=this.cards[k],variants=this.variants(k);
      const li=make('li',i===this.slot?'chosen':'');
      const btn=make('button');
      btn.setAttribute('aria-label','Replace '+c.name+' in slot '+(i+1));
      btn.append(make('span','number',i+1),make('span','',c.name));
      btn.title='Choose a replacement';
      btn.onclick=()=>this.select(i);
      const cost=make('span','mana');
      cost.append(icon('drop'),mana(k,c));
      li.append(btn,cost);
      if (variants.length>1) {
        const pick=make('select');
        pick.setAttribute('aria-label',c.name+' form');
        for(const f of variants)pick.add(new Option(formLabel[f],f));
        pick.value=d.forms[i];
        pick.onchange=()=>{
          d.forms[i]=pick.value;
          this.slot=i;
          this.draw();
          $('deckList').children[i].querySelector('select')?.focus({preventScroll:true});
        };
        li.append(pick);
      } else li.append(make('span','form',c.rarity==='champion'?'Champion':'Standard'));
      $('deckList').append(li);
    });
    const summary=$('deckInfo');
    const active=this.preferred?(this.decks.find(d=>equal(copy(d),this.preferred))?.name||'Custom deck'):'Automatic detection';
    summary.replaceChildren(make('strong','','Active · '+active+'. '),'The coach follows the hand it sees and adapts if the footage shows a different deck.');
    const unknown=d.cards.filter(k=>this.cards[k].policy===1);
    if(unknown.length)summary.append(make('span','unknown',' '+unknown.map(k=>this.cards[k].name).join(', ')+' has no trained policy entry.'));
    if (d.forms.filter(f=>f!=='normal').length>2)summary.append(' Check that the selected forms fit your mode.');
    $('replace').textContent='Replace '+this.cards[d.cards[this.slot]].name;
    this.results();
  }
  results(){
    const list=$('library');
    const q=simplify($('query').value),type=$('kind').value,cost=+$('cost').value;
    const matches=this.sorted.filter(([k,c])=>
      (!type||c.kind===type)&&(!cost||(cost===7?c.cost>=7:c.cost===cost)||(k==='spirit-empress'&&[3,6].includes(cost)))&&
      simplify(c.name+k+(c.hero?'hero':'')+(c.cycles?'evo':'')+(c.rarity||'')).includes(q));
    $('count').textContent=matches.length+' of '+this.sorted.length;
    list.replaceChildren();
    if(!matches.length) {
      const reset=make('button','link','Clear search and filters');
      reset.onclick=()=>{this.clear();this.results()};
      list.append(make('p','blank','No cards match these filters.'),reset);
    }
    for(const [k,c] of matches) {
      const slot=this.draft.cards.indexOf(k);
      const btn=make('button'),m=make('span','mana');
      m.append(icon('drop'),mana(k,c));
      const tag=slot!==-1?'In slot '+(slot+1):[c.kind[0].toUpperCase()+c.kind.slice(1),c.hero?'Hero':'',c.cycles?'Evo':''].filter(Boolean).join(' · ');
      btn.append(m,make('b','',c.name),make('small','',tag));
      btn.disabled=slot!==-1;
      btn.title=[c.name,c.air?'Flying':c.kind==='troop'?'Ground':'',c.hits_air?'Hits air':'',c.field?'Named field label':'Hand recognition only or shared field label',c.policy===1?'No trained action entry':''].filter(Boolean).join(' · ');
      btn.onclick=()=>{
        this.draft.cards[this.slot]=k;
        this.draft.forms[this.slot]='normal';
        this.clear();
        this.draw();
        const changed=$('deckList').children[this.slot];
        list.scrollTop=0;
        changed.querySelector('button').focus({preventScroll:true});
        if(innerWidth<=760)changed.scrollIntoView({block:'center'});
      };
      list.append(btn);
    }
  }
  async read(file){
    const btn=$('deckPhoto');btn.disabled=true;
    try{
      const img=await loadImage(file);
      const canvas=document.createElement('canvas');
      const ratio=Math.min(1,1080/img.naturalWidth,2340/img.naturalHeight);
      canvas.width=Math.round(img.naturalWidth*ratio);
      canvas.height=Math.round(img.naturalHeight*ratio);
      canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height);
      const jpeg=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.95));
      const response=await fetch('/api/deck',{method:'POST',headers:{'Content-Type':'image/jpeg'},body:jpeg});
      const d=await response.json();
      if(!response.ok||!this.valid(d))throw new Error(d.error||'That deck could not be read.');
      this.load(d);
      notify('Read eight cards. Verify the forms, then choose “Use this deck”.');
    } catch(e) {notify(e.message||'Could not read the screenshot.')}
    finally{btn.disabled=false}
  }
}
export async function loadImage(file) {
  const url=URL.createObjectURL(file);
  try {
    const img=new Image();
    img.src=url;
    await img.decode();
    return img;
  } catch {throw new Error('Open a JPG, PNG or supported phone screenshot.')}
  finally{URL.revokeObjectURL(url)}
}
