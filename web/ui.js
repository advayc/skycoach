const glyphs = {
  float:'M4 4h16v16H4zM12 12h6v6h-6zM4 8h16',
  coach: 'M4 13V11a8 8 0 1 1 16 0v5a4 4 0 0 1-4 4h-3 M4 11H3v6h4v-6H4 M20 11h-3v6h3',
  stack:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
  chart:'M4 4v16h17M8 15v-4m5 4V5m5 10V8',
  mirror:'M7 2h7a2 2 0 0 1 2 2v5M5 17V4a2 2 0 0 1 2-2M11 22H7a2 2 0 0 1-2-2v-3M9 19h1M13 12h7a1 1 0 0 1 1 1v7a1 1 0 0 1-1 1h-7a1 1 0 0 1-1-1v-7a1 1 0 0 1 1-1Z',
  open:'M3 15v4a1 1 0 0 0 1 1h16a1 1 0 0 0 1-1v-4M12 15V3M6.5 8.5 12 3l5.5 5.5',
  down:'m6 9 6 6 6-6',right:'m9 6 6 6-6 6',
  x:'m6 6 12 12M6 18 18 6',
  film:'M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM3 9h18M9 4 6 9m9-5-3 5m8-5-3 5',
  focus:'M3 9V5a2 2 0 0 1 2-2h4m6 0h4a2 2 0 0 1 2 2v4M3 15v4a2 2 0 0 0 2 2h4m6 0h4a2 2 0 0 0 2-2v-4M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
  crop:'M6 2v14a2 2 0 0 0 2 2h14M2 6h14a2 2 0 0 1 2 2v14',
  expand:'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',collapse:'M9 4v5H4m11-5v5h5M4 15h5v5m6 0v-5h5',
  play:'M6 4 20 12 6 20Z',pause:'M6 4h4v16H6zM14 4h4v16h-4z',stop:'M4 4h16v16H4z',
  back:'M8 2 4 6l4 4M4 6h9a8 8 0 1 1-8 10m10-6h-4v3a2.2 2.2 0 1 1-.2 3.5',
  ahead:'m16 2 4 4-4 4m4-4h-9a8 8 0 1 0 8 10m-6-6H9v3a2.2 2.2 0 1 1-.2 3.5',
  step:'m5 5 10 7-10 7zm14 0v14',
  timer:'M9 2h6m-3 3V2m6 5 2-2M4 13a8 8 0 1 0 16 0 8 8 0 1 0-16 0m8 0 3-4',
  drop:'M12 2c-1 2-7 8-7 13a7 7 0 0 0 14 0c0-5-6-11-7-13Z',
  mute:'M3 9h4l5-5v16l-5-5H3zM16 10l5 5m0-5-5 5',
  sound:'M3 9h4l5-5v16l-5-5H3zM16 8a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14',
  aim:'M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0m-2 0h5m10 0h5M12 2v5m0 10v5m-1-10a1 1 0 1 0 2 0 1 1 0 1 0-2 0',
  download:'M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5',
  check:'m4 12 5 5L20 6',reset:'M3 4v6h6M4 10a8.5 8.5 0 1 1 1 7',
  search:'M3 10a7 7 0 1 0 14 0 7 7 0 0 0-14 0m12 5 6 6',
  help:'M2 12a10 10 0 1 0 20 0 10 10 0 0 0-20 0m7-3a3 3 0 1 1 4 3c-1 .5-1 1-1 2m0 3v.1',
  caution:'M12 3 2 20h20ZM12 9v5m0 3v.1',
  defend:'m12 3 8 3v5c0 5-3 8-8 10-5-2-8-5-8-10V6z',
  wait:'M6 3h12M6 21h12M7 3c0 6 2 7 5 9-3 2-5 3-5 9m10 0c0-6-2-7-5-9 3-2 5-3 5-9',
  photo:'M5 4H19a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM3 17l5-5 4 4 4-6 5 7M7 9a1 1 0 1 0 2 0 1 1 0 0 0-2 0',
  speech:'M4 5h16v12H9l-5 4V5Zm4 4h8m-8 4h5',
  model:'M5 5h14v14H5zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 9h6v6H9z',
};
export const $=id=>document.getElementById(id);
export const all=(selector,node=document)=>[...node.querySelectorAll(selector)];
export function make(tag,cls='',text='') {
  const e=document.createElement(tag);
  if (cls) e.className=cls;
  if (text!=='' && text!==undefined) e.textContent=String(text);
  return e;
}
export function icon(name,cls='') {
  const ns='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(ns,'svg'),path=document.createElementNS(ns,'path');
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  if(cls) svg.setAttribute('class',cls);
  path.setAttribute('stroke','currentColor');
  path.setAttribute('stroke-linejoin','round');
  path.setAttribute('stroke-linecap','round');
  path.setAttribute('stroke-width','1.8');
  path.setAttribute('fill',['play','pause','drop','stop'].includes(name)?'currentColor':'none');
  path.setAttribute('d',glyphs[name]);
  svg.append(path);
  return svg;
}
export function paintIcons() {
  for (const e of all('[data-i]')) e.replaceWith(icon(e.dataset.i,e.className));
}
export const native = window.webkit?.messageHandlers?.coach;
export function send(command,value='') {native?.postMessage({command,value})}
export function clock(t) {
  const s=Math.max(0,Math.floor(t||0));
  return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');
}
export const clamp=(v,low,high)=>Math.min(high,Math.max(low,v));
export const percent=v=>Math.round(v*100)+'%';
export function line(left,right) {
  const el=make('div','data');
  el.append(make('span','',left),make('span','',right));
  return el;
}
export function option(name,heading,text,action) {
  const b=make('button','full'),details=make('span');
  details.append(make('b','',heading));
  if(text)details.append(make('small','',text));
  b.append(icon(name),details);
  b.onclick=()=>{$('menu').close();action()};
  return b;
}
export function modal(title,...parts) {
  $('menuTitle').textContent=title;
  $('menuBody').replaceChildren(...parts);
  if (!$('menu').open) $('menu').showModal();
  $('menu').scrollTop=0;
}
export function paragraph(text){return make('p','',text)}
export function link(name,url) {
  const a=make('a','',name);
  a.href=url;
  a.rel='noopener noreferrer';
  if (!native) a.target='_blank';
  return a;
}
let timer;
export function notify(text) {
  clearTimeout(timer);
  $('notice').firstElementChild.textContent=text;
  $('notice').hidden=!text;
  if (text) timer=setTimeout(()=>notify(''),6200);
}
export function store(key,value) {
  const data=JSON.stringify(value);
  if (native && window.skyPreferences) {
    send('prefs',{key,data});
    window.skyPreferences[key]=data;
  }
  try { localStorage.setItem('sky.'+key,data);return true }
  catch {return false}
}
export function restore(key,backup) {
  try { return JSON.parse(localStorage.getItem('sky.'+key)??window.skyPreferences?.[key]??JSON.stringify(backup)) }
  catch {return backup}
}
export function download(name,rows) {
  const csv=rows.map(row=>row.map(value=>'"'+String(value??'').replaceAll('"','""')+'"').join(',')).join('\r\n');
  if (native) {send('export',csv);return}
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'}));
  const a=make('a');a.href=url;a.download=name;
  document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),4000);
}
export function actionButton(text,handler) {
  const b=make('button','primary',text);
  b.onclick=()=>{$('menu').close();handler()};
  const controls=make('div','ack');controls.append(b);
  return controls;
}
export const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
