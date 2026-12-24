'use strict';
// The checked-in synthetic sample contains one document per consecutive day.
// Use calendar boundaries, excluding an unfinished week or month at either end.
function sampleDays(csv) {
  const lines = csv.trim().split(/\r?\n/);
  if(lines.shift()!=='date,text') throw Error('Expected date and text');
  let previous;
  return lines.map(line=>{
    const stamp = line.slice(0,10), date=new Date(stamp+'T00:00:00Z');
    if(line[10]!==','||date.toISOString().slice(0,10)!==stamp||(previous&&date-previous!==86400000))throw Error('Expected daily sample');
    previous=date;
    return {date,tokens:line.slice(11).toLowerCase().match(/[a-z]+/g)||[]};
  });
}
function counts(days,word,frequency) {
  const groups=[];
  for(const {date,tokens} of days) {
    const m=date.getUTCMonth(), y=date.getUTCFullYear();
    const weekday=(date.getUTCDay()+6)%7;
    const month=frequency==='month';
    const start=month ? Date.UTC(y,m,1):date.getTime()-weekday*86400000;
    const n=month ? new Date(Date.UTC(y,m+1,0)).getUTCDate():7;
    if(!groups.length||groups.at(-1).start!==start)groups.push({start,n,days:0,value:0});
    const group=groups.at(-1);
    group.days++;
    group.value+=tokens.filter(token=>token===word).length;
  }
  return groups.filter(g=>g.days===g.n);
}
function evaluateTopic(series) {
  if(series.length<16)throw Error('At least sixteen complete periods required');
  const previous = series.map(g=>g.value);
  const avg = a=>a.reduce((s,x)=>s+x,0)/a.length;
  const recent=series.slice(-12).map((g,index)=>{
    const i=series.length-12+index;
    return {...g,last:previous[i-1],average:avg(previous.slice(i-4,i))};
  });
  const error=key=>avg(recent.map(g=>Math.abs(g[key]-g.value)));
  return {recent,lastError:error('last'),avgError:error('average'),next:avg(previous.slice(-4)),total:recent.reduce((s,g)=>s+g.value,0)};
}
if(typeof module!=='undefined')module.exports={sampleDays,counts,evaluateTopic};
