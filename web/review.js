// This module only sees completed analyses. No future event reaches the live reader.
export function review(rows) {
  const choices=[], holds=[];
  let start=null, prev=null, playCount=0, active=0, last=null, before=[];
  const finish=()=>{
    if(start&&prev&&prev.t-start.t>=1.5) holds.push({row:start,duration:prev.t-start.t});
    start=null;
  };
  for(const row of rows) {
    const continuous=prev&&row.active&&row.t-prev.t<.65&&row.t>prev.t&&row.seconds>=prev.seconds&&row.seconds-prev.seconds<5;
    if(!continuous) {
      finish();
      before=[];last=null;
    }
    if(!row.active) {prev=null;continue}
    active++;
    if(row.elixir>=10&&row.seconds>=5)start??=row;
    else finish();
    before=before.filter(x=>row.t-x.t<=3.0);
    if(row.last_play&&(!last||last.key!==row.last_play||row.t-last.t>=1.6)) {
      playCount++;
      // Compare with the most recent actionable recommendation BEFORE the
      // actual hand change. Its card must still have been in the same hand.
      const call=before.at(-1);
      if(call&&call.hand.slice(0,4).some(c=>c.key===row.last_play)) {
        choices.push({row:call,observed:row.last_play,playedAt:row.t,
          same:row.last_play===call.advice.key});
      }
      last={t:row.t,key:row.last_play};
      before=[];
    }
    if(row.advice.action==='play')before.push(row);
    prev=row;
  }
  finish();
  const cap=holds.reduce((n,x)=>n+x.duration,0);
  const matching=choices.filter(x=>x.same).length;
  const notable=[];
  const rank=x=>(x.same?0:2)+Math.min(1,x.row.danger||0)+.01*(x.row.elixir||0);
  for(const item of [...choices].sort((a,b)=>rank(b)-rank(a))) {
    if(notable.some(x=>Math.abs(item.row.t-x.row.t)<6))continue;
    notable.push(item);
    if(notable.length===4)break;
  }
  return {active,playCount,matching,cap,choices,
    longest:holds.sort((a,b)=>b.duration-a.duration)[0],
    notable:notable.sort((a,b)=>a.row.t-b.row.t)};
}
