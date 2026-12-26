import { test } from 'node:test';
import assert from 'node:assert/strict';
import { review } from '../web/review.js';

function frame(t, choice=null, observed=null) {
  return {t, active:true, seconds: 10 + Math.floor(t), danger:.55, elixir:10,
    hand:['pekka','zap','bandit','fireball'].map(key=>({key})),
    advice:choice?{action:'play',key:choice}:{action:'wait'},last_play:observed};
}
test('Compares only an earlier call with an observed card, at most once per change',()=>{
  const sample=[frame(0,'pekka'),frame(.25,'zap'),frame(.5,'fireball','zap'),frame(.75,null,'zap'),frame(1,null,'bandit')];
  const a=review(sample);
  assert.equal(a.playCount,2);
  assert.equal(a.matching,1);
  assert.equal(a.choices.length,2);
  assert.deepEqual(a.choices.map(x=>x.row.advice.key),['zap','fireball']);
});
test('Abstains across missing frames, deck changes, time gaps and seeks',()=>{
  for(const middle of [{active:false,t:.25},frame(3),{...frame(.25),seconds:130}]) {
    assert.equal(review([frame(0,'pekka'),middle,frame(.5,null,'bandit')]).choices.length,0);
  }
  assert.equal(review([frame(0,'zap'),frame(.5,null,'miner')]).choices.length,0);
});
test('Ignores short caps and does not count beyond the final frame',()=>{
  const sample=Array.from({length:22},(_,i)=>frame(.25*i));
  sample[5].elixir=8;
  sample[15].elixir=9;
  const a=review(sample);
  assert.equal(a.cap,2);
  assert.equal(a.longest.row.t,1.5);
});
test('Never derives a review from footage outside a match',()=>{
  assert.equal(review([{active:false,t:1},{active:false,t:2}]).active,0);
});
test('Does not reuse a recommendation older than three seconds',()=>{
  const a=Array.from({length:17},(_,i)=>frame(.25*i,i===0?'pekka':null,i===16?'pekka':null));
  assert.equal(review(a).choices.length,0);
});
