'use strict';
// These diagnostics always refer to the original model input, even after caption edits.
const evidenceView=(()=>{
 let lastResult, report=null, reading=null, selected=-1, checks=false;
 const enabled=()=>!$('evidence').hidden;
 function el(parent,tag,cls,text){
  const n=document.createElement(tag);n.className=cls;n.textContent=text;parent.append(n);return n
 }
 const fix=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—';
 const signed=n=>Number.isFinite(n)?(n>0?'+':'')+n.toFixed(2):'—';
 const timing=r=>stamp(r.start)+' – '+stamp(r.end);
 function init(){
  $('proofChecks').onclick=()=>switchPage(true);
  $('proofWords').onclick=()=>switchPage(false);
  $('spanChoice').onchange=()=>chooseSpan($('spanChoice').selectedIndex,true);
  $('sourceChoice').onchange=()=>chooseSource($('sourceChoice').selectedIndex,true)
 }
 function refresh(){
  const available=results?.evidence?.length;
  $('proofBody').hidden=!available;$('proofEmpty').hidden=!!available;
  if(!available){
   $('proofEmpty').textContent=results?results.tracked+' of '+results.count+' frames tracked. Choose a continuous shot with visible lips to compare words and their timing.':
    'Analyze a clip to review each word. Select one utterance of up to 14 seconds to test how the ranking changes with small adjustments.';
  }
  if(lastResult===results)return;
  lastResult=results;report=reading=null;selected=-1;checks=false;
  $('spanChoice').replaceChildren();$('wordDetails').replaceChildren();
  if(!available)return;
  for(const [i,r] of results.evidence.entries())$('spanChoice').add(new Option(timing(r),i));
  chooseSpan(0,false)
 }
 function open(){
  if(!results?.evidence?.length||busy)return;
  v.pause();picking=false;
  const i=results.evidence.findIndex(r=>v.currentTime>=r.start&&v.currentTime<r.end);
  if(i>=0&&results.evidence[i]!==report)chooseSpan(i,false);
  if(!checks&&reading?.words.length)pick(Math.max(0,selected),true);
  else update()
 }
 function chooseSpan(i,jump){
  report=results.evidence[i];$('spanChoice').selectedIndex=i;
  const used=results.comparison?.used;
  $('proofStats').textContent=(used?used+'/'+results.count+' used':report.tracked+'/'+report.checks[0].count+' tracked')+' · '+fix(report.medianWidth,0)+' px';
  $('proofStats').title='Tracked frames used in this interval and median mouth width';
  const sources=$('sourceChoice');sources.replaceChildren();
  for(const [index,r] of report.readings.entries())sources.add(new Option(r.source+'   ·   '+r.text,index));
  $('proofChecks').textContent=report.checks.length>1?'Stability   '+report.leadCount+'/'+report.checks.length:'Diagnostics';
  $('proofChecks').title='How often the original AI leader stays first';
  $('proofSummary').textContent=report.summary;
  const root=$('checkList');root.replaceChildren();
  for(const r of report.checks){
   const row=el(root,'div','rerun','');
   const top=el(row,'div','trialLabel','');
   el(top,'span','',r.label);el(top,'span','',r.blankFrames+'/'+r.count+' blank');
   const title=el(row,'strong',r.options[0]===report.leader?'':'changed',r.options[0]||'No ranked candidate');
   title.title=timing(r);
   if(r.options.length>1)el(row,'div','runnerUp',r.options.slice(1).map((x,k)=>(k+2)+'  '+x).join('   ·   '))
  }
  const ref=report.checks[0];
  $('trialCaution').textContent='The model preferred a blank symbol on '+ref.blankFrames+' of '+ref.count+' frames in the original run. A blank is a decoding step without a new token. It does not indicate silence. '+(report.checks.length>1?'The same footage is reused. Agreement is not an accuracy percentage. ':'')+
   report.weakFrames+' tracked frames had low mouth visibility.';
  chooseSource(0,jump&&!checks);
  switchPage(checks);
  if(jump&&checks){v.pause();seek(report.start)}
 }
 function switchPage(value){
  checks=value;
  $('proofWords').setAttribute('aria-pressed',!value);$('proofChecks').setAttribute('aria-pressed',value);
  $('trialReview').hidden=!value;$('wordReview').hidden=value;$('proofScroll').scrollTop=0
 }
 function chooseSource(index,jump){
  reading=report.readings[index];
  $('sourceChoice').selectedIndex=index;
  $('sourceChoice').title=reading.text;
  $('occurrences').textContent='In '+reading.shortlists+' of '+report.checks.length+' AI shortlists. Select a word to see where the model fitted it to the video.';
  const list=$('wordList');list.replaceChildren();$('wordDetails').replaceChildren();selected=-1;
  if(!reading.words.length){el($('wordDetails'),'p','proofNote',reading.reason||'Alignment unavailable.');return}
  for(const [i,w] of reading.words.entries()){
   const b=el(list,'button','wordAnchor',w.word);b.dataset.t=String(w.t);
   b.title='Review at '+stamp(w.t);b.onclick=()=>pick(i,true)
  }
  pick(0,jump);$('proofScroll').scrollTop=0
 }
 function pick(index,jump){
  const word=reading.words[index];
  if(!word||busy&&jump)return;
  if(selected!==index){
   selected=index;
   for(const [i,btn] of Array.from($('wordList').children).entries())btn.setAttribute('aria-pressed',i===index);
   const host=$('wordDetails');host.replaceChildren();
   const focus=el(host,'div','focusWord','');
   const thumb=el(focus,'canvas','','');thumb.width=320;thumb.height=200;thumb.id='proofThumb';
   const meta=el(focus,'div','focusMeta','');
   el(meta,'strong','',word.word+'  ·  '+stamp(word.t));
   el(meta,'span','',word.found?'Lip gap '+fix(word.gapPct)+'%   ·   '+fix(word.width,0)+' px wide':'Tracking gap');
   el(meta,'span','',word.movement||'Forced alignment point');
   const button=el(meta,'button','compact','Go to frame');button.onclick=()=>pick(index,true);
   const facts=el(host,'div','proofFacts','');
   if(word.tokenRank!=null){
    const top=word.peakLeader?.replaceAll('▁','').toLowerCase();
    const leader=top?'“'+top+'”':word.peakLeader?'a space':'a tie';
    el(facts,'div','eyebrow','Frame check');
    el(facts,'p','', 'Rank '+word.tokenRank.toLocaleString('en-US')+' of '+report.lexicalCount.toLocaleString('en-US')+' text tokens. '+(word.tokenRank===1?'This token ranked first.':'The top text token was '+leader+'.')+(word.peakIsBlank?' The model favored a blank.':''))
    if(word.range?.n>1){
     const span=word.range;
     el(facts,'p','rankSpan',span.n+' runs   ·   '+(span.best===span.worst?'Rank '+span.best+' throughout':'Ranks '+span.best.toLocaleString('en-US')+'–'+span.worst.toLocaleString('en-US')))
    }
   }else el(facts,'p','proofNote','The word spans several model tokens. A single token rank would be misleading.');
   const row=el(facts,'div','deltaLine','');
   el(row,'span','eyebrow','Keep vs. omit');el(row,'strong','',signed(word.delta)+' log units');
   el(facts,'p','',word.detail+(word.samples?.length>1?' Retaining it helped in '+word.kept+' of '+word.samples.length+' runs.':''));
   if(!word.found||word.quality<.42)el(facts,'p','changed',word.found?'Mouth visibility is low at this frame.':'This position used a repeated image during a tracking gap.');
   el(host,'p','proofNote','The proposed text determines the alignment. This point is a review cue, not a measured word onset. Shorter phrases can score better even when words were spoken.')
  }
  if(jump){v.pause();picking=false;seek(word.t);update()}
 }
 function paint(f){
  if(!enabled()||!reading||checks)return;
  const thumb=$('proofThumb'),w=reading.words[selected];
  if(!thumb||!w)return;
  // A frozen anchor preview must never silently show another video frame.
  const fg=thumb.getContext('2d');
  if(f?.t===w.t&&f.found&&v.readyState>=2&&!v.seeking){
   fg.drawImage($('closeup'),0,0,320,200);thumb.dataset.ready='yes'
  }
  if(!thumb.dataset.ready){
   fg.fillStyle='#111529';fg.fillRect(0,0,320,200);fg.fillStyle='#b6bfda';fg.font='28px Consolas';
   fg.textAlign='center';fg.fillText(w.found?stamp(w.t):'Tracking gap',160,110)
  }
 }
 function exportText(){
  const rows=[];
  for(const r of results?.evidence||[]){
   rows.push('', 'EVIDENCE   '+timing(r), r.summary);
   for(const c of r.checks)rows.push(c.label+'   '+c.options.join('  /  ')+'   '+c.blankFrames+'/'+c.count+' blank frames');
   for(const p of r.readings){
    rows.push('',p.source+'   '+p.text, p.reason||p.note);
    for(const w of p.words)rows.push([stamp(w.t),w.word,'Keep vs omit '+signed(w.delta),'Token rank '+(w.tokenRank??'—'),w.range?.n>1?'Ranks '+w.range.best+'–'+w.range.worst+' across '+w.range.n+' runs':'',w.found?'Lip gap '+fix(w.gapPct)+'%':'Tracking gap'].filter(Boolean).join('   '))
   }
  }
  return rows.join('\r\n')
 }
 return {init,refresh,open,paint,exportText,get on(){return enabled()},get words(){return reading?.words||[]}}
})();
