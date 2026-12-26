// Runs the real coach.js, bridge.js and scan.js against a minimal DOM, socket and
// clock. Speech is observed through the native bridge messages.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {registerHooks} from 'node:module';

const stubs={
  'deck.js':'export class Deck{constructor(){this.preferred=null}} export const loadImage=async()=>({})',
  'readout.js':'export class Readout{constructor(){globalThis.view=this;this.shown=null}reset(){this.shown=null}pending(t){this.shown=t}observe(r){this.shown=r.advice?.title??null}list(){}highlight(){}}',
  'report.js':'export function drawResults(){}',
};
registerHooks({load(url,context,next){
  const stub=stubs[url.split('/web/')[1]];
  return stub?{format:'module',source:stub,shortCircuit:true}:next(url,context);
}});

let now=0;
performance.now=()=>now;
const realTimeout=globalThis.setTimeout;
globalThis.setTimeout=(f,ms)=>{const t=realTimeout(f,ms);t.unref();return t};
const tick=async()=>{for(let i=0;i<5;i++)await new Promise(setImmediate)};

function element() {
  const e={
    hidden:false,dataset:{},style:{},children:[],width:540,height:960,
    classList:{add(){},remove(){},toggle(){},contains(){return false}},
    setAttribute(){},getAttribute(){},removeAttribute(){},addEventListener(){},removeEventListener(){},
    append(...children){this.children.push(...children);this.firstElementChild=this.children[0]??null;this.lastElementChild=this.children.at(-1)??null},
    replaceChildren(...children){this.children=children;this.firstElementChild=this.children[0]??null;this.lastElementChild=this.children.at(-1)??null},
    replaceWith(){},querySelector(){return element()},
    getContext:()=>({drawImage(){}}),
    toBlob:done=>done(new Blob(['jpeg'])),
    load(){},click(){},
    showModal(){this.open=true},close(){this.open=false},
  };
  e.firstElementChild=e.lastElementChild=e.parentElement=e;
  return e;
}
async function startMirror() {
  byId('mirrorButton').onclick();
  byId('menuBody').children.at(-1).children[0].onclick();
  await window.receiveNative('connected');
  await tick();
}
const nodes=new Map();
const byId=id=>nodes.get(id)??nodes.set(id,element()).get(id);

const movie=byId('movie');
Object.assign(movie,{paused:true,currentTime:0,duration:60,readyState:4,videoWidth:540,videoHeight:960,playbackRate:1,seeking:false});
let settlePlay;
movie.play=()=>{movie.paused=false;return new Promise((resolve,reject)=>settlePlay={resolve,reject})};
movie.pause=()=>{movie.paused=true;settlePlay?.reject(new DOMException('interrupted by pause','AbortError'))};
movie.requestVideoFrameCallback=f=>{movie.nextFrame=f;return 1};
movie.cancelVideoFrameCallback=()=>{};

const decoders=[];
const sent=[];
const documentListeners={};
globalThis.document={
  getElementById:byId,
  createElement:tag=>{
    const e=element();
    if(tag==='video'){Object.assign(e,{currentTime:0});decoders.push(e)}
    return e;
  },
  createElementNS:element,createTextNode:element,
  querySelector:s=>s==='dialog[open]'?null:element(),
  querySelectorAll:()=>[],addEventListener:(name,listener)=>{documentListeners[name]=listener},body:element(),
};
globalThis.window={
  webkit:{messageHandlers:{coach:{postMessage:m=>sent.push(m)}}},
  addEventListener(){},scrollTo(){},
};
globalThis.localStorage={getItem:k=>k==='sky.voice'?'true':null,setItem(){}};
globalThis.location={host:'127.0.0.1:1',hash:''};
globalThis.ResizeObserver=class{observe(){}};
const sockets=[];
globalThis.WebSocket=class {
  static OPEN=1;
  constructor(){this.readyState=1;this.out=[];this.closed=false;sockets.push(this)}
  send(data){this.out.push(data)}
  close(){this.closed=true;this.readyState=3;this.onclose?.()}
  reply(row){this.onmessage({data:JSON.stringify(row)})}
};
globalThis.fetch=async()=>({ok:true,json:async()=>({cards:{},backend:'test'})});
globalThis.createImageBitmap=async()=>({width:540,height:960,close(){}});

const {Voice}=await import('../web/bridge.js');
const {scanVideo}=await import('../web/scan.js');

const cue=(t,key='zap')=>({type:'read',active:true,t,advice:{action:'play',key,title:key,voice:'Play '+key,origin:'policy'}});
const blank=t=>({type:'read',active:false,t,reason:'unreadable'});
const spoken=()=>sent.filter(m=>m.command==='speak').map(m=>m.value);

test('An unreadable frame stops speech without repeating the same cue',()=>{
  const voice=new Voice();
  sent.length=0;now=100000;
  voice.consider(cue(1));
  now+=250;voice.consider(blank(1.25));
  assert.equal(sent.at(-1).command,'quiet');
  now+=3000;voice.consider(cue(4.25));
  assert.deepEqual(spoken(),['Play zap']);
  now+=7200;voice.consider(cue(11.5));
  assert.equal(spoken().length,2,'the cue may return after the repeat window');
});

await import('../web/coach.js');
await tick();
const live=sockets.at(-1);
live.reply({type:'ready'});

async function importVideo() {
  byId('file').onchange({target:{files:[new File(['x'],'match.mp4',{type:'video/mp4'})],value:''}});
  movie.paused=true;movie.currentTime=0;
  movie.onloadedmetadata();movie.onloadeddata();
  await tick();
}
const token=()=>new Blob([live.out.at(-1)]).slice(0,4).arrayBuffer().then(b=>new DataView(b).getUint32(0,true));
async function answer(row) {
  live.reply({...row,token:await token()});
  await tick();
}
async function frameAt(t) {
  movie.currentTime=t;movie.nextFrame();
  await tick();
}
async function startPlaying() {
  await importVideo();
  await answer(blank(0));
  byId('play').onclick();
  settlePlay.resolve();
  await tick();
}

test('A late reply hides and quiets the old call, and it is not spoken twice',async()=>{
  await startPlaying();
  sent.length=0;now=200000;
  await frameAt(1);
  await answer(cue(1));
  await frameAt(1.2);
  now+=900;movie.currentTime=2.1;
  await answer(cue(1.2));
  assert.equal(view.shown,'Catching up…');
  assert.equal(sent.at(-1).command,'quiet');
  now+=2000;
  await frameAt(4);
  await answer(cue(4));
  assert.deepEqual(spoken(),['Play zap']);
});

test('Changing playback speed does not replay the current cue',async()=>{
  await startPlaying();
  sent.length=0;now=300000;
  await frameAt(1);
  await answer(cue(1));
  byId('speed').onchange({target:{value:'1.25'}});
  now+=3000;
  await frameAt(2);
  await answer(cue(2));
  assert.deepEqual(spoken(),['Play zap']);
});

test('A reply for a frame before a seek is discarded',async()=>{
  await startPlaying();
  now=400000;
  await frameAt(1);
  const old=await token();
  byId('ahead').onclick();
  movie.onseeked();
  await tick();
  sent.length=0;
  live.reply({...cue(1,'stale'),token:old});
  assert.notEqual(view.shown,'stale');
  await answer(cue(movie.currentTime,'fresh'));
  assert.equal(view.shown,'fresh');
});

test('Pausing while playback is still starting shows no playback error',async()=>{
  await importVideo();
  byId('notice').firstElementChild=element();
  byId('play').onclick();
  byId('importButton').onclick();
  await tick();
  assert.ok(!byId('notice').firstElementChild.textContent);
});

test('Cancelling a scan closes its reader and ignores the late reply',async()=>{
  const job=new AbortController();
  let updates=0;
  const running=scanVideo('blob:x',2,(_,canvas)=>canvas,()=>updates++,null,job.signal);
  const outcome=assert.rejects(running,{name:'AbortError'});
  const socket=sockets.at(-1);
  socket.reply({type:'ready'});
  await tick();
  decoders.at(-1).onloadeddata();
  await tick();
  const frames=socket.out.length;
  job.abort();
  await outcome;
  socket.reply(cue(0));
  await tick();
  assert.equal(socket.closed,true);
  assert.equal(socket.out.length,frames);
  assert.equal(updates,0);
});

test('Hiding the page pauses recordings but not mirror coaching',async()=>{
  await startMirror();
  sent.length=0;
  document.hidden=true;
  documentListeners.visibilitychange();
  assert.notEqual(sent.at(-1)?.command,'pause');
  await importVideo();
  await answer(blank(0));
  byId('play').onclick();
  settlePlay.resolve();
  await tick();
  documentListeners.visibilitychange();
  assert.equal(sent.filter(m=>m.command==='pause').at(-1)?.value,true);
  document.hidden=false;
});

test('Mirror staleness follows frame arrival and reconnect clears its timer',async()=>{
  await startMirror();
  let decoded;
  const original=Uint8Array.fromBase64;
  Uint8Array.fromBase64=value=>{decoded=value;return new Uint8Array([1,2,3])};
  await window.receiveNative('frame','AQID');
  assert.equal(decoded,'AQID');
  await new Promise(resolve=>realTimeout(resolve,900));
  assert.equal(view.shown,'Waiting for video');

  await window.receiveNative('frame','AQID');
  live.close();
  await tick();
  assert.equal(view.shown,'Reconnecting…');
  await new Promise(resolve=>realTimeout(resolve,900));
  assert.equal(view.shown,'Reconnecting…');
  Uint8Array.fromBase64=original;
});
