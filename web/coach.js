import {$,all,icon,paintIcons,clock,clamp,notify,restore,store,native,send,make,option,link,paragraph,modal,actionButton,line} from './ui.js';
import {Deck,loadImage} from './deck.js';
import {FrameLink,Voice} from './bridge.js';
import {Readout} from './readout.js';
import {drawResults} from './report.js';
import {scanVideo} from './scan.js';
import {review} from './review.js';

paintIcons();
const movie=$('movie'), display=$('surface'),paper=$('paper'),stage=$('stage');
const edges=['Left','Right','Top','Bottom'];
const noEdges=()=>[0,0,0,0];
const isManual=v=>v.some(x=>x>0);
let setup,view,deck,voice,transport;
const saved={practice:[],bridge:[]};
let cache=[],active=null,sequence=0,playing=false,picker=false,scanner=null;
let importId=0;
let displayMarkers=!!restore('markers',false);
let lastRequest=-10,lastObservation=-10,presented=-1,hasFrame=false,scrub=false,startPlayback=false;
let lastMs=0,lastServer=0,late=0,timer,dragTimer,staleTimer,videoCallback,frameArrivals=0,frameDrawn=0;
const MAX_AGE=540;
const CACHE_START=498;
const currentTime=()=>active?.kind==='mirror'?(performance.now()-active.started)/1000:(active?.kind==='image'?0:movie.currentTime||0);
const engineText=()=>setup?.backend||'Local models';
const isCoach=()=>$('coach').hidden===false;
const inDialog=()=>!!document.querySelector('dialog[open]');
const sourceName=()=>active?.name||'Choose footage';

function fit() {
  if(!hasFrame)return;
  const factor=Math.min(stage.clientWidth/display.width,stage.clientHeight/display.height);
  paper.style.width=Math.floor(display.width*factor)+'px';
  paper.style.height=Math.floor(display.height*factor)+'px';
}
new ResizeObserver(fit).observe(stage);
function status() {
  let txt=transport?.ready?'Local analysis ('+engineText()+')':'Connecting to local analyzer…';
  if(active?.stored)txt=active.scanned?'Local scan ('+cache.length.toLocaleString()+' frames)':'Demo replay with saved analysis';
  else if(lastMs>0&&transport?.ready)txt+=' / '+Math.round(lastMs)+' ms';
  $('engine').textContent=txt;
}
function setPlayback(on) {
  playing=on;
  cancelWatch();
  if(on)watch();
  if(!on)voice?.reset();
  const play=$('play');
  play.replaceChildren(icon(on?'pause':'play'));
  play.setAttribute('aria-label',on?'Pause':'Play');
  if(active?.kind==='mirror'&&native)send('pause',!on);
}
function pause() {
  if(!movie.paused)movie.pause();
  clearTimeout(staleTimer);
  setPlayback(false);
}
function floatCoach(enabled) {
  document.body.classList.toggle('floating',enabled);
  $('float').setAttribute('aria-pressed',enabled);
  const text=enabled?'Restore full workspace':'Float the coach';
  $('float').title=text;
  $('float').setAttribute('aria-label',text);
  if(enabled)full(false);
  send('float',enabled);
  if(!enabled)requestAnimationFrame(fit);
}
function stopSession() {
  sequence++;
  importId++;
  scanner?.abort();
  pause();
  if(document.body.classList.contains('floating'))floatCoach(false);
  if(active?.kind==='mirror') {
    if(native)send('stop');
    for(const track of active.stream?.getTracks()||[])track.stop();
  }
  if(picker){picker=false;if(native)send('stop')}
  const previous=active;
  previous?.latest?.close?.();
  active=null;
  cache=[];
  movie.onloadedmetadata=movie.onloadeddata=movie.onseeked=movie.onerror=null;
  movie.srcObject=null;
  movie.removeAttribute('src');
  movie.load();
  if(previous?.url)URL.revokeObjectURL(previous.url);
  hasFrame=false;display.width=540;display.height=960;
  paper.hidden=true;
  clearTimeout(timer);
  $('emptyStage').hidden=false;
  $('emptyStage').lastElementChild.textContent='Import a recording or choose a mirrored window.';
  if(transport)transport.reset(deck.preferred);
  if(view) {
    view.reset();
    view.pending('Ready for footage','Open a recorded battle, a screenshot or a mirrored iPhone window.');
  }
  lastRequest=-10;lastObservation=-10;lastMs=0;late=0;presented=-1;
  scrub=false;
  controls();
  status();
}
function setSource(config) {
  stopSession();
  const id=sequence;
  active={...config,id,started:performance.now(),edges:noEdges(),autoBounds:null};
  cache=config.stored?saved[config.sample]:[];
  movie.playbackRate=1;
  if(view)view.reset(active.stored?cache:null,active.kind==='video');
  $('emptyStage').lastElementChild.textContent='Opening '+active.name+'…';
  controls();
  status();
  return id;
}
function controls() {
  const isVideo=active?.kind==='video',live=active?.kind==='mirror';
  $('fileName').textContent=sourceName();
  $('fileName').title=sourceName();
  $('stop').hidden=!live;
  $('float').hidden=!live||!native;
  $('mirrorButton').disabled=!!live||picker;
  $('calibrate').disabled=!active||!hasFrame;
  $('expand').disabled=!active;
  $('markers').setAttribute('aria-pressed',displayMarkers);
  $('strip').hidden=!isVideo;
  $('scan').hidden=!isVideo||active.stored||!Number.isFinite(movie.duration)||!hasFrame;
  $('recap').hidden=!isVideo||!active?.stored||!cache.length||!hasFrame;
  for(const id of ['back','ahead','step'])$(id).disabled=!isVideo;
  $('speed').parentElement.hidden=!isVideo;
  $('play').disabled=!isVideo&&!live;
  $('length').textContent=isVideo&&Number.isFinite(movie.duration)?clock(movie.duration):'';
  $('current').textContent=live?'Mirror':active?.kind==='image'?'Screenshot':'0:00';
  if (!isVideo)$('progress').style.width='0';
  $('play').title=live?'Pause or resume coaching':'Play or pause (Space)';
}
function updateTime(t) {
  if(!active||scrub)return;
  if(active.kind==='video'&&movie.duration>0) {
    $('progress').style.width=100*t/movie.duration+'%';
    $('position').value=t;
    $('current').textContent=clock(t);
    $('position').setAttribute('aria-valuetext',clock(t)+' of '+clock(movie.duration));
  } else if(active.kind==='mirror')$('current').textContent=(playing?'Mirroring · ':'Paused · ')+clock(t);
}
function resetSession(clear=false) {
  lastRequest=lastObservation=-10;presented=-1;
  voice.reset();transport.reset(deck.preferred);
  if(clear)view.reset(active?.stored?cache:null,active?.kind==='video');
  else view.pending('Reading the frame…','Checking the clock, hand and arena.');
}
async function toggle() {
  if(!active||active.kind==='image'||scrub)return;
  if(playing)return pause();
  if(active.kind==='mirror'&&native){
    setPlayback(true);resetSession();
    return;
  }
  if(movie.ended)seek(0);
  const id=sequence;
  try {
    await movie.play();
    if(id===sequence&&!movie.paused)setPlayback(true);
  }catch(e) {
    // pause(), a seek or new footage can interrupt a pending play request.
    if(id===sequence&&e.name!=='AbortError')notify('Could not start playback. Check the video format and try again.');
  }
}
function seek(t,row=null) {
  if(active?.kind!=='video'||!Number.isFinite(movie.duration))return;
  pause();
  active.frozen=row;
  const destination=clamp(t+(row?.active?0.006:0),0,Math.max(0,movie.duration-.01));
  if(!active.stored)resetSession();
  else presented=-1;
  if(Math.abs(movie.currentTime-destination)<.0001){
    onSeek();
    return;
  }
  movie.currentTime=destination;
  updateTime(destination);
}
function onSeek() {
  if(!active||scrub||movie.seeking||movie.readyState<2)return;
  const frozen=active.frozen;active.frozen=null;
  const t=currentTime();
  draw(movie,t,true,null,frozen);
  updateTime(t);
}
function frameSource(){
  if(!active)return null;
  return active.image||active.latest||((movie.readyState>=2&&movie.videoWidth)?movie:null);
}
function size(source){return [source.videoWidth||source.naturalWidth||source.width,source.videoHeight||source.naturalHeight||source.height]}
function automatic(source,w,h) {
  if(w/h<=.65)return [0,0,w,h];
  // Find a portrait surrounded by black matte. A broadcast with art on both
  // sides defaults to the middle 9:16 and can be reframed in the crop sheet.
  const s=document.createElement('canvas');s.width=400;s.height=28;
  const ctx=s.getContext('2d',{willReadFrequently:true});
  ctx.drawImage(source,0,h*.21,w,h*.58,0,0,400,28);
  const pixels=ctx.getImageData(0,0,400,28).data;
  let x0=400,x1=-1;
  for(let x=0;x<400;x++){
    let n=0;
    for(let y=0;y<28;y++) {
      const a=(400*y+x)*4;
      n+=Math.max(pixels[a],pixels[a+1],pixels[a+2])>30;
    }
    if(n>8){x0=Math.min(x0,x);x1=x}
  }
  const span=(x1+1-x0)/400*w;
  return (span/h>.41&&span/h<.63)?[x0*w/400,0,span,h]:[(w-h*9/16)/2,0,h*9/16,h];
}
function cropBounds(source,w,h) {
  const [l,r,t,b]=active.edges.map(v=>v/100);
  if(isManual(active.edges))return [l*w,t*h,(1-l-r)*w,(1-t-b)*h];
  if(!active.autoBounds||active.autoW!==w||active.autoH!==h){
    active.autoBounds=automatic(source,w,h);
    active.autoW=w;active.autoH=h;
  }
  return active.autoBounds;
}
function paint(source,output){
  const [w,h]=size(source);
  const [x,y,cw,ch]=cropBounds(source,w,h);
  const scale=Math.min(1,1440/cw,1640/ch);
  const width=Math.round(cw*scale),height=Math.round(ch*scale);
  if(output.width!==width||output.height!==height) {
    output.width=width;output.height=height;
    if(hasFrame&&output===display)fit();
  }
  const ctx=output.getContext('2d',{alpha:false});
  ctx.drawImage(source,x,y,cw,ch,0,0,width,height);
  return width===w&&height===h&&x===0&&y===0;
}
function lookup(t) {
  let lo=0,hi=cache.length;
  while(lo+1<hi){
    const mid=(lo+hi)>>>1;
    if(cache[mid].t<=t+.0007)lo=mid;
    else hi=mid;
  }
  return lo;
}
function draw(source,t,force=false,original=null,frozen=null){
  if(!active||!source||!size(source).every(Boolean))return;
  const exact=paint(source,display);
  if (!hasFrame){
    hasFrame=true;
    paper.hidden=false;$('emptyStage').hidden=true;
    controls();fit();
  }
  updateTime(t);
  if(active.stored&&cache.length){
    const idx=lookup(t);
    if(presented===idx&&!force)return;
    const row=cache[idx];
    if(!row)return;
    presented=idx;
    view.observe(row,display,displayMarkers,force);
    if(playing&&!force&&movie.playbackRate<=1.5)voice.consider(row);
    return;
  }
  if(frozen&&Math.abs(frozen.t-t)<.12) {
    view.observe(frozen,display,displayMarkers,true);lastObservation=t;lastRequest=t;
    return;
  }
  // ScreenCaptureKit already limits the native feed. A second sampling
  // timer would drop every other frame at a regular capture cadence.
  if((force||(active.kind==='mirror'&&native)||t-lastRequest>=.08)&&transport.ready&&!transport.busy) {
    lastRequest=t;
    transport.push(display,t,exact?original:null);
  }
  if(t-lastObservation>.65*Math.max(1,movie.playbackRate)&&lastObservation>=0) {
    lastObservation=-1;
    view.pending('Catching up…','Old suggestions are hidden while the next frame is being read.');
    voice.hush();
  }
}
function received(row,frame,ms) {
  if(!active||active.stored||scrub)return;
  const t=currentTime();
  const lag=Math.abs(t-row.t)*1000/Math.max(1,movie.playbackRate);
  lastMs=ms;
  lastServer=row.ms||0;
  status();
  if(playing&&(ms>MAX_AGE||lag>MAX_AGE)){
    late++;
    view.pending('Catching up…','This frame arrived late. Old calls have been discarded.');
    voice.hush();
    return;
  }
  lastObservation=row.t;
  view.observe(row,frame,displayMarkers,true);
  if(playing&&isCoach()&&movie.playbackRate<=1.5)voice.consider(row);
}
function connected(ready) {
  status();
  if (!active||active.stored)return;
  if(!ready) {
    clearTimeout(staleTimer);
    voice.hush();view.pending('Reconnecting…','Waiting for the local reader.');
  } else if(hasFrame&&!playing)draw(frameSource(),currentTime(),true);
}
function armMirrorStaleTimer() {
  clearTimeout(staleTimer);
  staleTimer=setTimeout(()=>{
    // While the reader reconnects, keep saying so.
    if(active?.kind!=='mirror'||!playing||!transport?.ready)return;
    view.pending('Waiting for video','The mirrored window has stopped updating.');
    voice.hush();
  },850);
}
function cancelWatch() {
  clearTimeout(timer);
  if(videoCallback!==undefined)movie.cancelVideoFrameCallback?.(videoCallback);
  videoCallback=undefined;
}
function watch() {
  if(!playing||!active||active.kind==='image'||(active.kind==='mirror'&&native))return;
  const id=sequence;
  const onFrame=()=>{
    if(active?.kind==='mirror')armMirrorStaleTimer();
    if(!playing||sequence!==id)return;
    if(!movie.seeking&&!scrub&&movie.readyState>=2)draw(movie,currentTime());
    watch();
  };
  if(typeof movie.requestVideoFrameCallback==='function')
    videoCallback=movie.requestVideoFrameCallback(onFrame);
  else timer=setTimeout(onFrame,35);
}
function openMovie(source,name,stored=false,stream=null,sample=null) {
  const id=setSource({kind:stream?'mirror':'video',name,stored,stream,sample,url:typeof source==='string'&&source.startsWith('blob:')?source:null});
  $('speed').value='1';movie.playbackRate=1;
  movie.onerror=()=>{
    if(id!==sequence)return;
    stopSession();
    notify('Could not open that recording. Try H.264 MP4 or a QuickTime movie supported by this Mac.');
  };
  movie.onloadedmetadata=()=>{
    if(sequence!==id)return;
    if(!stream&&Number.isFinite(movie.duration)) {
      $('position').max=movie.duration;
      controls();
      if(stored)movie.currentTime=cache[Math.min(sample==='bridge'?240:CACHE_START,cache.length-1)].t+.01;
    }
  };
  movie.onloadeddata=()=>{
    if(id!==sequence)return;
    if(!movie.seeking)onSeek();
    if(stream)toggle();
    cancelWatch();watch();
  };
  movie.onseeked=onSeek;
  if(stream){
    movie.srcObject=stream;
    stream.getVideoTracks()[0].onended=()=>{if(sequence===id)stopSession()};
  } else movie.src=source;
}
function practice(fresh=false,sample='practice',navigate=true){
  if(navigate)showCoach();
  if(!setup[sample])return notify('The sample is missing. Import a recording to start.');
  openMovie('/api/'+sample+'.mp4',sample==='bridge'?'Golden Knight replay':'Practice replay',!fresh&&saved[sample]?.length>0,null,sample);
}
function openDemo(){
  if(setup.practice||setup.bridge){
    full(false);
    view.switch('calls');
    practice(false,setup.practice?'practice':'bridge');
  } else {
    modal('Demo replay',paragraph('The demo is not installed. Run “bash tools/setup.sh --examples” from the Skycoach folder, then reopen the app.'));
  }
}
async function openFile(file) {
  if(!file)return;
  const request=++importId;
  if(file.type.startsWith('image/')||/\.(png|heic|jpg|jpeg|webp)$/i.test(file.name)) {
    if(!$('deck').hidden) {await deck.read(file);return}
    try {
      const image=await loadImage(file);
      if(request!==importId)return;
      showCoach();setSource({kind:'image',name:file.name,image});
      draw(image,0,true);
    } catch(e) {if(request===importId)notify(e.message)}
    return;
  }
  if(!file.type.startsWith('video/')&&!/\.(mov|mp4|m4v|webm)$/i.test(file.name))return notify('Choose a video or an image.');
  showCoach();openMovie(URL.createObjectURL(file),file.name);
}
function full(value) {
  document.querySelector('.screen').classList.toggle('enlarged',value);
  $('expand').setAttribute('aria-pressed',value);
  $('expand').setAttribute('aria-label',value?'Restore workspace':'Enlarge footage');
  $('expand').replaceChildren(icon(value?'collapse':'expand'));
  fit();
}

async function chooseMirror() {
  if(picker||active?.kind==='mirror')return;
  showCoach();pause();
  picker=true;controls();
  if(native){send('pick');return}
  if(!navigator.mediaDevices?.getDisplayMedia) {
    picker=false;controls();
    notify('Window capture requires the Mac app or a browser that supports screen sharing.');
    return;
  }
  try {
    const stream=await navigator.mediaDevices.getDisplayMedia({video:{displaySurface:'window',frameRate:{ideal:10,max:15}},audio:false,selfBrowserSurface:'exclude'});
    const kind=stream.getVideoTracks()[0].getSettings().displaySurface;
    if(!picker||kind&&kind!=='window') {
      stream.getTracks().forEach(track=>track.stop());
      if(picker)notify('Choose one window to keep the rest of the desktop private.');
      return;
    }
    picker=false;
    openMovie(null,'Mirrored window',false,stream);
  } catch(e) {
    if(e.name!=='NotAllowedError')notify('Window capture failed. Check screen sharing permission or import a recording.');
  } finally {picker=false;controls()}
}
function mirrorPrompt() {
  pause();
  modal('Mirror an iPhone',
    paragraph('Open iPhone Mirroring on your Mac, start a replay or practice session, then choose just that window. Leave the entire phone screen visible.'),
    paragraph('Frames stay on this Mac. Use Stop to end capture. Skycoach never taps the phone.'),
    paragraph('Use only where coaching is allowed. Supercell can penalize third-party assistance that provides an unfair advantage.'),
    link('Read the fair play rules','https://supercell.com/en/safe-and-fair-play/'),
    actionButton('Choose window',chooseMirror));
}
window.receiveNative=async(event,value)=>{
  if(event==='unfloat') {floatCoach(false);notify(value);return}
  if(event==='connected'){
    if(!picker){send('stop');return}
    picker=false;
    setSource({kind:'mirror',name:'Mirrored window'});
    playing=true;
    setPlayback(true);controls();
    $('emptyStage').lastElementChild.textContent='Waiting for the selected window…';
    return;
  }
  if(event==='cancel'){picker=false;controls();return}
  if(event==='failure'||event==='ended'){
    picker=false;
    if(active?.kind==='mirror')stopSession();
    controls();
    notify(value||'Window sharing ended.');
    return;
  }
  if(event!=='frame'||active?.kind!=='mirror'||!playing)return;
  armMirrorStaleTimer();
  if(inDialog()||!isCoach())return;
  const id=sequence,arrival=++frameArrivals;
  try {
    let bytes;
    if(typeof Uint8Array.fromBase64==='function')bytes=Uint8Array.fromBase64(value);
    else {
      const raw=atob(value);
      bytes=new Uint8Array(raw.length);
      for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
    }
    const blob=new Blob([bytes],{type:'image/jpeg'});
    const bitmap=await createImageBitmap(blob);
    // Decoding can finish out of order. Never replace a newer frame with an older one.
    if(id!==sequence||!playing||inDialog()||arrival<frameDrawn){bitmap.close();return}
    frameDrawn=arrival;
    active.latest?.close?.();
    active.latest=bitmap;
    draw(bitmap,currentTime(),false,blob);
  } catch {
    if(id===sequence)notify('The shared frame could not be read. Try choosing the window again.');
  }
};
function recap(){
  if(!active?.stored||!cache.length)return;
  pause();
  const result=review(cache);
  if(!result.active) {
    modal('Recording review',paragraph('No battle was readable in the scan. Adjust the crop so all four cards, the elixir bar and the clock are visible.'));
    return;
  }
  const stat=(title,value)=>{
    const entry=line(title,String(value));
    entry.classList.add('review-stat');
    return entry;
  };
  const parts=[stat('Plays detected',result.playCount),
    stat('Same card as the coach',result.choices.length?result.matching+' of '+result.choices.length:'No comparisons'),
    stat('At full elixir for 1.5s or longer',result.cap.toFixed(1)+'s')];
  const jump=row=>()=>seek(row.t,row);
  if(result.longest) {
    const {row,duration}=result.longest;
    parts.push(option('drop',clock(row.t)+' · Full for '+duration.toFixed(1)+'s',
      'Look for a low-cost play that keeps your main defense available.',jump(row)));
  }
  if(result.notable.length)parts.push(make('h3','','Revisit these plays'));
  for(const {row,observed,same} of result.notable) {
    const a=row.advice;
    const heading=clock(row.t)+' · '+a.title;
    const detail=(same?'Same card':'Recording played '+view.name(observed))+(a.where?' · '+a.where:'');
    parts.push(option(same?'check':'aim',heading,detail,jump(row)));
  }
  parts.push(paragraph('Each comparison uses the last card suggested in the three seconds before a detected play. A different choice can still be good. Times refer to the recording.'));
  modal('Recording review',...parts);
}
async function scanAll(){
  if(scanner||active?.kind!=='video'||!movie.duration||!Number.isFinite(movie.duration)||!hasFrame)return;
  pause();
  const job=new AbortController();
  const session=active;
  const startAt=movie.currentTime;
  const progress=make('progress','scanProgress');
  const state=make('p','scanState','Starting the local reader…');
  progress.setAttribute('aria-label','Recording analyzed');
  const menu=$('menu');
  const close=()=>{if(!menu.open)job.abort()};
  scanner=job;
  modal('Scanning recording',paragraph('Reading four frames per second from the beginning. Your movie stays on this Mac.'),progress,state,
    actionButton('Cancel scan',close));
  menu.addEventListener('close',close);
  try{
    const rows=await scanVideo(movie.src,movie.duration,paint,(n,total,t,seconds)=>{
      progress.max=total;progress.value=n;
      const eta=n>12?Math.ceil((total-n)*seconds/n):0;
      state.textContent=clock(t)+' of '+clock(movie.duration)+' · '+Math.round(n*100/total)+'%'+(eta>1?' · About '+clock(eta)+' left':'');
    },deck.preferred,job.signal);
    if(job.signal.aborted||active!==session)return;
    const first=rows.find(r=>r.active);
    if(!first)throw new Error('No clear battle found. Adjust the crop so the entire phone is visible.');
    cache=rows;
    active.stored=true;
    active.scanned=true;
    view.reset(cache,true);
    view.switch('calls');
    controls();status();
    const idx=lookup(startAt);
    seek(cache[idx].active?startAt:first.t);
    notify('Scan finished. Select a timeline entry to review the play.');
  }catch(error){
    if(!job.signal.aborted&&active===session)notify(error.message);
  }finally{
    menu.removeEventListener('close',close);
    if(scanner===job)scanner=null;
    if(menu.open&&state.isConnected)menu.close();
  }
}
function showSources(){
  pause();
  const options=[option('open','Import recording','Open a local movie or battle screenshot',()=>$('file').click())];
  if(active?.kind==='mirror')options.push(option('stop','Stop capture','Release the selected window',stopSession));
  else options.push(option('mirror','Mirror iPhone','Analyze a single window on this Mac',mirrorPrompt));
  if(active?.kind==='video'&&hasFrame)options.push(option('model',active.scanned?'Scan recording again':'Scan full recording','Build a timeline using the selected deck and crop',scanAll));
  if(setup.practice) {
    options.push(option('film','Public practice replay','P.E.K.K.A bridge spam from TV Royale',()=>practice()));
    if(active?.sample&&active.stored)options.push(option('model','Analyze example again','Run the local models as this recording plays',()=>practice(true,active.sample)));
  }
  if(setup.bridge)options.push(option('film','Golden Knight vs. bait','Battle Ram replaces Royal Ghost in the Bridge Spam deck',()=>practice(false,'bridge')));
  if(active)options.push(option('x','Close footage','Clear this session and timeline',stopSession));
  modal('Footage',...options);
}
function information(){
  pause();
  const parts=[paragraph('Match analysis runs on this Mac. Camera, microphone, game login and cloud credentials are not needed.'),
    line('Battlefield detector',setup.backend),line('Action policy','Plan C · Entity V2'),line('Deck catalog',Object.keys(setup.cards).length+' base cards')];
  if(active?.scanned)parts.push(paragraph('These decisions come from the full scan of your video. The timeline is kept in memory until you change sources. Export a CSV to keep a copy.'));
  else if(active?.stored)parts.push(paragraph('The example uses saved decisions from one full pass of the local models. Choose “Analyze example again” in Footage to measure a new pass.'));
  else if(lastMs)parts.push(line('Latest frame to reply',Math.round(lastMs)+' ms'),line('Decode and analysis',Math.round(lastServer)+' ms'),line('Discarded late replies',late),
    paragraph('The timer includes frame copying, JPEG encoding and local analysis. Source capture, display refresh and speech playback are excluded.'));
  parts.push(option('chart','See benchmark details','Accuracy, delay and simulated matches',()=>location.hash='results'));
  modal('Local analysis',...parts);
}
function fairPlay(){
  pause();
  const attribution=paragraph('This material is unofficial and is not endorsed by Supercell. For more information see Supercell’s ');
  attribution.append(link('Fan Content Policy','https://supercell.com/en/fan-content-policy/'),'.');
  modal('Practice & fair play',
    paragraph('Review a recording or a replay through iPhone Mirroring. Use coaching only in permitted practice settings. Third-party assistance in a competitive match can put your account at risk.'),
    link('Supercell’s safe and fair play rules','https://supercell.com/en/safe-and-fair-play/'),
    make('h3','','How to review a match'),
    paragraph('Play or pause with Space. Use the arrow keys to jump five seconds and the period key to step forward. Click any timeline entry to revisit it. At speeds above 1.5×, voice pauses and analysis samples fewer moments.'),
    paragraph('The target is a suggestion. Missed troops, incorrect costs, cropped bars and unavailable abilities can affect advice. The coach has no access to hidden game state.'),
    link('Public TV Royale replay source','https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays'),
    link('Golden Knight replay source','https://huggingface.co/datasets/josefbednar/alphaclash-replays'),
    attribution);
}
function cropDialog() {
  pause();
  const frame=frameSource();
  if(!frame||!active)return;
  const [w,h]=size(frame),preview=$('preview');
  const scale=Math.min(1,1200/Math.max(w,h));
  preview.width=Math.round(w*scale);
  preview.height=Math.round(h*scale);
  preview.getContext('2d').drawImage(frame,0,0,preview.width,preview.height);
  let values=active.edges.slice();
  const auto=automatic(frame,w,h);
  const reset=()=>{
    values=[auto[0]*100/w,100-(auto[0]+auto[2])*100/w,0,0].map(x=>+x.toFixed(1));
    refresh();
  };
  function refresh() {
    const [l,r,t,b]=values;
    $('outline').style.inset=t+'% '+r+'% '+b+'% '+l+'%';
    all('input',$('crop')).forEach((input,i)=>{
      input.value=values[i];input.previousElementSibling.value=values[i]+'%';
    });
    $('cropSave').disabled=(100-l-r)*w/100<140||(100-t-b)*h/100<200;
  }
  $('crop').querySelector('.edges').replaceChildren();
  edges.forEach((name,i)=>{
    const label=make('label','',name),input=make('input'),output=make('output');
    input.type='range';input.min=0;input.max=88;input.step=.1;
    input.setAttribute('aria-label',name+' crop');
    input.oninput=()=>{
      values[i]=Math.min(+input.value,+(94-values[i^1]).toFixed(1));
      refresh();
    };
    label.append(output,input);$('crop').querySelector('.edges').append(label);
  });
  if(!isManual(values))reset();
  else refresh();
  $('cropReset').onclick=reset;
  $('cropSave').onclick=()=>{
    $('crop').close();
    if(!active)return;
    active.edges=values;
    active.stored=false;
    active.scanned=false;
    cache=[];
    resetSession(true);
    controls();
    draw(frameSource(),currentTime(),true);
    status();
    notify('Crop applied. Analysis restarted from this frame.');
  };
  $('crop').showModal();
}
function showCoach(){if(!isCoach())location.hash='coach'}
function go() {
  const section=location.hash==='#results'?'results':location.hash==='#deck'?'deck':'coach';
  if(section!=='coach'){
    pause();full(false);
    if(document.body.classList.contains('floating'))floatCoach(false);
  }
  for(const pane of ['coach','deck','results'])$(pane).hidden=pane!==section;
  for(const a of all('nav a')){
    if(a.hash==='#'+section)a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
  window.scrollTo(0,0);fit();
  if(section==='coach'&&view)view.highlight(view.lastTime,true);
}
function bind() {
  for(const btn of all('dialog .close'))btn.onclick=()=>btn.closest('dialog').close();
  for(const dialog of all('dialog'))dialog.addEventListener('click',e=>{
    const r=dialog.getBoundingClientRect();
    if(e.target===dialog&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))dialog.close();
  });
  $('notice').querySelector('button').onclick=()=>notify('');
  $('importButton').onclick=()=>{pause();$('file').click()};
  $('demo').onclick=openDemo;
  $('file').onchange=e=>{const file=e.target.files[0];e.target.value='';openFile(file)};
  $('mirrorButton').onclick=mirrorPrompt;
  $('stop').onclick=stopSession;
  $('float').onclick=()=>floatCoach(!document.body.classList.contains('floating'));
  $('play').onclick=toggle;
  $('sources').onclick=showSources;
  $('scan').onclick=scanAll;
  $('recap').onclick=recap;
  $('about').onclick=fairPlay;
  $('status').onclick=information;
  $('activeDeck').onclick=()=>{pause();view.showDeck(()=>location.hash='deck')};
  $('calibrate').onclick=cropDialog;
  $('markers').onclick=()=>{
    displayMarkers=!displayMarkers;
    store('markers',displayMarkers);
    if(view.live)view.mark(view.live,displayMarkers);
    $('markers').setAttribute('aria-pressed',displayMarkers);
  };
  $('expand').onclick=()=>full($('expand').getAttribute('aria-pressed')!=='true');
  $('speed').onchange=e=>{movie.playbackRate=+e.target.value;voice.hush()};
  $('back').onclick=()=>seek(currentTime()-5);
  $('ahead').onclick=()=>seek(currentTime()+5);
  $('step').onclick=()=>seek(active?.stored?(cache[lookup(currentTime())+1]?.t??movie.duration):currentTime()+.25);
  paper.onclick=()=>{if($('expand').getAttribute('aria-pressed')==='true')full(false);else toggle()};
  movie.onended=()=>{setPlayback(false);updateTime(movie.duration)};
  movie.onpause=()=>{if(playing&&active?.kind==='video')setPlayback(false)};
  $('position').oninput=e=>{
    if(!scrub){startPlayback=playing;pause();scrub=true}
    const t=+e.target.value;
    $('current').textContent=clock(t);
    $('progress').style.width=100*t/movie.duration+'%';
    movie.currentTime=t;
    if (active?.stored) view.highlight(t);
  };
  const finishSeek=()=>{
    if(!scrub)return;
    const t=+$('position').value;
    scrub=false;seek(t);
    if(startPlayback)toggle();
    startPlayback=false;
  };
  // Releasing at the initial position can suppress the range change event.
  $('position').onchange=finishSeek;
  $('position').onblur=finishSeek;
  $('position').addEventListener('pointercancel',finishSeek);
  window.addEventListener('pointerup',finishSeek);
  window.addEventListener('hashchange',go);
  document.addEventListener('keydown',e=>{
    if(inDialog()||e.metaKey||e.altKey||e.ctrlKey||!isCoach())return;
    if(e.key==='Escape'){
      if(document.body.classList.contains('floating'))floatCoach(false);
      else full(false);
      return;
    }
    if(/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
    if(e.code==='Space'&&!['BUTTON','A'].includes(e.target.tagName)){e.preventDefault();toggle()}
    if(active?.kind!=='video')return;
    if(['ArrowLeft','ArrowRight','.'].includes(e.key)){
      e.preventDefault();
      $(e.key==='.'?'step':e.key==='ArrowLeft'?'back':'ahead').click();
    }
  });
  // The Mac app keeps coaching while iPhone Mirroring covers it. A hidden browser tab stops delivering frames.
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&!(active?.kind==='mirror'&&native))pause()});
  document.addEventListener('dragover',e=>{
    if(!e.dataTransfer?.types.includes('Files'))return;
    e.preventDefault();document.body.classList.add('dropping');
    clearTimeout(dragTimer);dragTimer=setTimeout(()=>document.body.classList.remove('dropping'),300);
  });
  document.addEventListener('drop',e=>{
    e.preventDefault();document.body.classList.remove('dropping');
    if(!inDialog())openFile(e.dataTransfer?.files[0]);
  });
  window.addEventListener('pagehide',()=>{stopSession();transport.close()},{once:true});
}
async function init() {
  try {
    const res=await fetch('/api/setup');
    setup=await res.json();
    if(!res.ok)throw new Error(setup.error);
    await Promise.all(['practice','bridge'].map(async sample=>{
      if(!(sample==='practice'?setup.indexed:setup.bridge_indexed))return;
      try {
        const response=await fetch('/api/'+sample+'.jsonl');
        const rows=(await response.text()).trim().split('\n').map(line=>JSON.parse(line));
        if(rows.length&&rows.every((r,i)=>Number.isFinite(r.t)&&(!i||r.t>rows[i-1].t)))saved[sample]=rows;
      } catch {notify('Saved analysis was unavailable. The replay will be read locally.')}
    }));
    voice=new Voice();
    view=new Readout(setup,seek);
    deck=new Deck(setup,()=>{
      showCoach();
      if(active?.scanned) {
        active.scanned=active.stored=false;cache=[];controls();status();
        notify('Deck updated. Scan again to rebuild the timeline.');
      }
      if(active&&!active.stored){
        resetSession(true);if(hasFrame)draw(frameSource(),currentTime(),true);
      } else transport.reset(deck.preferred);
    });
    transport=new FrameLink(received,connected);
    transport.deck=deck.preferred;
    drawResults(setup);
    bind();go();
    if(setup.practice||setup.bridge)practice(false,setup.practice?'practice':'bridge',false);
    else stopSession();
  } catch(e) {
    $('engine').textContent='Analysis unavailable';
    $('title').textContent='Could not start';
    $('why').textContent=e.message||'Reopen the app to try again.';
    $('emptyStage').lastElementChild.textContent='Local analysis did not load.';
    const reload=make('button','secondary','Try again');reload.onclick=()=>location.reload();
    $('emptyStage').append(reload);
    console.error(e);
  }
}
init();
