// A second decoder keeps the visible player at the user's chosen frame.
// The selected file is never uploaded or duplicated on disk. There is at most
// one local read and one pending video seek. Cancel discards this entire pass.
import {FrameLink} from './bridge.js';

export async function scanVideo(src, duration, prepare, update, deck, signal) {
  const decoder = document.createElement('video');
  decoder.muted = true;
  decoder.playsInline = true;
  decoder.preload = 'auto';
  const canvas = document.createElement('canvas');
  const step = .25;
  const rows = [];
  let complete, failed, timer, link;
  let ready = false;
  const stopped = new DOMException('Scan stopped', 'AbortError');
  const fail = reason => failed?.(reason);
  const stop = () => fail(stopped);
  const failedMedia = () => fail(new Error('Could not decode this recording.'));
  const started = performance.now();

  function wait(start) {
    if (signal.aborted) throw stopped;
    return new Promise((resolve, reject) => {
      complete=resolve;
      failed=reject;
      timer=setTimeout(()=>reject(new Error('The recording stopped responding. Try opening it again.')),15000);
      start();
    }).finally(()=>{
      complete=null;
      failed=null;
      clearTimeout(timer);
    });
  }
  signal.addEventListener('abort',stop);
  decoder.onerror=failedMedia;
  try {
    await wait(()=>{
      link = new FrameLink(row => {
        if(row.phase==='error')fail(new Error(row.reason));
        else complete?.(row);
      },online=>{
        if(!online) {
          ready=false;
          fail(new Error('The local reader disconnected.'));
          return;
        }
        ready=true;
        complete?.();
      });
      link.deck=deck;
    });
    await wait(()=>{
      decoder.onloadeddata=()=>complete?.();
      decoder.src=src;
    });
    decoder.onloadeddata=null;
    const count=Math.ceil(duration/step-.00001);
    if(!Number.isSafeInteger(count)||count<1)throw new Error('This movie has no readable duration.');
    for(let i=0;i<count;i++) {
      const t=i*step;
      if(i>0) {
        await wait(()=>{
          decoder.onseeked=()=>complete?.();
          decoder.currentTime=t;
        });
        decoder.onseeked=null;
      }
      if(!ready)throw new Error('The local reader disconnected.');
      prepare(decoder,canvas);
      const row = await wait(()=>{
        link.push(canvas,t).then(ok=>{
          if(!ok)fail(new Error('Could not read this frame. Check the crop and try again.'));
        }).catch(fail);
      });
      rows.push(row);
      if(i%3===0||i===count-1)update(rows.length,count,t,(performance.now()-started)/1000);
    }
    return rows;
  } finally {
    signal.removeEventListener('abort',stop);
    clearTimeout(timer);
    link?.close();
    decoder.onloadeddata=decoder.onseeked=decoder.onerror=null;
    decoder.removeAttribute('src');
    decoder.load();
    canvas.width=0;
  }
}
