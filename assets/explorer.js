'use strict';
(()=>{
  const $=id=>document.getElementById(id);
  let days, url;
  function update(){
    const topic=$('word').value, unit=$('period').value;
    const {recent,lastError,avgError,next,total}=evaluateTopic(counts(days,topic,unit));
    const scale=Math.max(1,...recent.map(p=>Math.max(p.value,p.average)));
    const date=stamp=>new Date(stamp).toLocaleDateString('en-GB',{timeZone:'UTC',month:'short',...(unit==='week'?{day:'numeric'}:{year:'numeric'})});
    $('volume').textContent=total;
    $('range').textContent=date(recent[0].start)+' – '+date(recent.at(-1).start)+(unit==='week'?' · '+new Date(recent.at(-1).start).getUTCFullYear():'');
    $('next').textContent=next.toFixed(2);
    $('unit').textContent='Next '+unit+' estimate';
    $('bars').replaceChildren();
    const inspect=p=>{$('inspect').textContent=(unit==='week'?'Week of ':'')+date(p.start)+' · '+p.value+' mentions · '+p.average.toFixed(2)+' predicted';};
    recent.forEach((p,i)=>{
      const b=document.createElement('button');
      b.type='button';
      b.innerHTML='<span><i></i><b></b></span><small></small>';
      b.querySelector('i').style.height=p.value/scale*100+'%';
      b.querySelector('b').style.bottom=p.average/scale*100+'%';
      b.querySelector('small').textContent=i%3===0?(unit==='week'?date(p.start):date(p.start).slice(0,3)):'';
      b.setAttribute('aria-label',date(p.start)+' observed '+p.value+', predicted '+p.average.toFixed(2));
      b.onpointerenter=b.onfocus=b.onclick=()=>inspect(p);
      $('bars').append(b);
    });
    inspect(recent.at(-1));
    $('errors').textContent='Mean absolute error across 12 '+unit+'s was '+avgError.toFixed(2)+' mentions using the prior four periods and '+lastError.toFixed(2)+' using only the last period.';
    const content=['period_start,exact_word,observed,prior_four_mean,last_value',...recent.map(p=>[new Date(p.start).toISOString().slice(0,10),topic,p.value,p.average,p.last].join(','))].join('\r\n');
    if(url) URL.revokeObjectURL(url);
    url=URL.createObjectURL(new Blob([content],{type:'text/csv'}));
    $('series').href=url;
    $('series').download=topic+'-'+unit+'ly.csv';
  }
  fetch('data/sample_text.csv').then(r=>{if(!r.ok)throw Error();return r.text()}).then(csv=>{
    days=sampleDays(csv);
    $('word').onchange=$('period').onchange=update;
    update();
    $('explore-content').hidden=false;
    $('wait').hidden=true;
  }).catch(()=>{$('wait').textContent='The sample could not load. Open the dashboard or try refreshing the page.';});
})();
