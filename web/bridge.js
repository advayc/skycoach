import {$,icon,native,send,notify,store,restore} from './ui.js';

export class FrameLink {
  constructor(onFrame,onStatus){
    this.token=1;
    this.epoch=0;
    this.onFrame=onFrame;
    this.onStatus=onStatus;
    this.deck=null;
    this.delay=500;
    this.ready=false;
    this.frame=document.createElement('canvas');
    this.frame.width=0;
    this.connect();
  }
  connect(){
    clearTimeout(this.retryTimer);
    const socket=new WebSocket('ws://'+location.host+'/read');
    this.socket=socket;
    socket.onmessage=event=>{
      if(this.socket!==socket)return;
      const row=JSON.parse(event.data);
      if(row.type==='ready') {
        this.ready=true;
        this.reset(this.deck);
        this.onStatus(true);
        this.delay=500;
        return;
      }
      if(row.type==='reset')return;
      const packet=this.busy;
      if(!packet) {
        if(row.type==='error')notify(row.message);
        return;
      }
      if(row.token!=null && row.token!==packet.id)return;
      clearTimeout(this.watchdog);
      this.busy=null;
      if(packet.epoch!==this.epoch)return;
      const delta=performance.now()-packet.started;
      const response=row.type==='error'?{active:false,reason:row.message,t:packet.t,phase:'error'}:row;
      this.onFrame(response,this.frame,delta);
    };
    socket.onclose=()=>{
      if(this.socket!==socket)return;
      this.ready=false;this.busy=null;this.epoch++;
      clearTimeout(this.watchdog);
      this.onStatus(false);
      this.retryTimer=setTimeout(()=>this.connect(),this.delay);
      this.delay=Math.min(this.delay*2,5000);
    };
    socket.onerror=()=>socket.close();
  }
  reset(deck){
    this.deck=deck;
    this.epoch++;
    this.busy=null;
    clearTimeout(this.watchdog);
    if(this.ready&&this.socket.readyState===WebSocket.OPEN)this.socket.send(JSON.stringify({type:'reset',deck}));
  }
  async push(canvas,t,original=null) {
    if(!this.ready||this.busy||this.socket.readyState!==WebSocket.OPEN||!canvas.width)return false;
    const packet={epoch:this.epoch,id:this.token++>>>0,started:performance.now(),t};
    this.busy=packet;
    const copy=this.frame;
    if(copy.width!==canvas.width||copy.height!==canvas.height){copy.width=canvas.width;copy.height=canvas.height}
    copy.getContext('2d',{alpha:false}).drawImage(canvas,0,0);
    try {
      const data=original||await new Promise(r=>copy.toBlob(r,'image/jpeg',.925));
      if(!data||data.size>2599988)throw new Error('That frame is too large. Try a narrower crop.');
      if(this.busy!==packet||this.epoch!==packet.epoch)return false;
      const bytes=new ArrayBuffer(12);
      const header=new DataView(bytes);
      header.setUint32(0,packet.id,true);header.setFloat64(4,t,true);
      this.socket.send(new Blob([bytes,data]));
      this.watchdog=setTimeout(()=>{if(this.busy===packet)this.socket.close()},10000);
      return true;
    } catch(err) {
      if(this.busy===packet){
        this.busy=null;
        this.onFrame({active:false,t,phase:'error',reason:err.message},copy,0);
      }
      return false;
    }
  }
  close(){
    clearTimeout(this.retryTimer);clearTimeout(this.watchdog);
    this.socket.onclose=null;this.socket.close();this.ready=false;
  }
}
export class Voice {
  constructor(){
    this.on=!!restore('voice',false);
    this.synth=window.speechSynthesis;
    this.reset();
    $('listen').onclick=()=>{
      if(!this.on&&!native&&!this.localVoice())return notify('No local English voice is available. Install a system voice to enable speech.');
      this.on=!this.on;
      store('voice',this.on);
      this.reset();
      this.refresh();
      if(this.on)this.say('Voice on.');
    };
    this.refresh();
    if(!native)this.synth?.getVoices();
  }
  localVoice() {
    return this.synth?.getVoices().find(v=>v.lang.startsWith('en')&&v.localService);
  }
  refresh() {
    $('listen').setAttribute('aria-pressed',this.on);
    $('listen').replaceChildren(icon(this.on?'sound':'mute'),document.createTextNode(this.on?'Voice on':'Voice off'));
  }
  // Stop talking about a frame that is no longer current, but remember what was
  // said so a brief gap in the same footage does not repeat it.
  hush() {
    if(native)send('quiet');
    else this.synth?.cancel();
    this.lastKey=null;
  }
  reset() {
    this.hush();
    this.last=-1e8;
    this.guard=new Map();
  }
  say(text) {
    if(native)send('speak',text);
    else {
      const local=this.localVoice();
      if(!local)return;
      this.synth.cancel();
      const utterance=new SpeechSynthesisUtterance(text);
      utterance.voice=local;utterance.rate=1.12;
      this.synth.speak(utterance);
    }
  }
  consider(row) {
    if(!this.on)return;
    if(!row.active) {
      if(this.lastKey)this.hush();
      return;
    }
    const a=row.advice;
    const now=performance.now();
    const key=a.key ? a.action+'-'+a.key : a.origin;
    let text=a.voice;
    if (!text&&a.origin==='ability')text='Check ability.';
    if(!text||!key)return;
    const urgent=(a.urgency==='defend'||a.action==='ability'||a.origin==='finish')&&key!==this.lastKey;
    if(now-this.last<(urgent?1500:2800)||now-(this.guard.get(key)??-10000)<7200)return;
    this.last=now;this.guard.set(key,now);this.lastKey=key;
    this.say(text);
  }
}
