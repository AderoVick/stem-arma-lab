const {test}=require('node:test');
const assert=require('node:assert/strict');
const {sampleDays,counts,evaluateTopic}=require('../assets/topics.js');
const days=sampleDays(require('node:fs').readFileSync('data/sample_text.csv','utf8'));
test('complete calendar periods only',()=>{
  assert.equal(days.length,730);
  assert.equal(counts(days,'traffic','week').length,104);
  const monthly=counts(days,'traffic','month');
  assert.equal(monthly.length,23);
  assert.equal(monthly[1].days,29);
  assert.equal(new Date(monthly.at(-1).start).toISOString().slice(0,10),'2025-11-01');
});
test('prior four forecast excludes its target and error is computed out of sample',()=>{
  const series=Array.from({length:16},(_,i)=>({value:i}));
  const result=evaluateTopic(series);
  assert.equal(result.recent[0].average,1.5);
  assert.equal(result.avgError,2.5);
  assert.equal(result.lastError,1);
  assert.equal(result.next,13.5);
  series[15].value=1000;
  assert.equal(evaluateTopic(series).recent.at(-1).average,12.5);
});
test('gaps are not silently treated as zero',()=>{
  assert.throws(()=>sampleDays('date,text\n2025-02-01,a\n2025-02-03,b'));
});
