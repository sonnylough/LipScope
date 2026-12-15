'use strict';
const $ = id => document.getElementById(id), v=$('video'), stage=$('stage'), modal=$('modal');
const icon=name=>'<svg class="ico" aria-hidden="true"><use href="icons.svg#'+name+'"/></svg>';
for(const b of document.querySelectorAll('[data-i]')) b.outerHTML=icon(b.dataset.i).replace('class="ico"', 'class="ico"'+(b.id?' id="'+b.id+'"':''));
const theme=getComputedStyle(document.documentElement);
const tint=name=>theme.getPropertyValue('--'+name).trim();
const colors={motion:tint('motion'),accent:tint('accent'),warning:tint('warning'),future:tint('timeline-future'),playhead:tint('playhead')};
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)), pad=n=>String(n).padStart(2,'0');
function stamp(sec, srt=false){
 const x=Math.round(Math.max(0,sec||0)*1000), hr=Math.floor(x/3600000);
 return (hr||srt?pad(hr)+':':'')+pad(Math.floor(x/60000)%60)+':'+pad(Math.floor(x/1000)%60)+(srt?',':'.')+String(x%1000).padStart(3,'0').slice(0,srt?3:2);
}
let busy=false,has=false,source='',duration=0,results=null,lines=[],active=-2,from=0,to=0,target=null,picking=false,dirty=false;
let showCC=true,marks=true,timer=0,wasPlaying=false,drag=false,task=null;
const isPartial=()=>from>.005||to<duration-.005;
function toast(msg){clearTimeout(timer);$('toast').textContent=msg;$('toast').hidden=false;timer=setTimeout(()=>$('toast').hidden=true,5000)}
function update(){
 for(const name of ['play','prev','next','speed','speaker','cc','marks','fs','range','analyze','compare']) $(name).disabled=busy||!has;
 $('compare').textContent=results?.comparison?'View comparison':'Compare expert';
 $('compare').classList.toggle('toggled',!!results?.comparison);
 $('import').disabled=busy;$('add').disabled=busy||!results;$('export').disabled=busy||!results;
 $('analyze').querySelector('span').textContent=(results?'Reanalyze':'Analyze')+(isPartial()?' selection':' video');
 $('speaker').querySelector('span').textContent=picking?'Cancel selection':target?'Speaker selected':'Auto speaker';
 $('speaker').classList.toggle('toggled',!!target||picking);
 $('range').querySelector('span').textContent=isPartial()?stamp(from)+' – '+stamp(to):'Full video';
 $('range').classList.toggle('toggled',isPartial());
 $('pickTip').hidden=!picking;stage.classList.toggle('picking',picking);
 $('busy').hidden=!busy;$('empty').hidden=has||busy;stage.classList.toggle('loaded',has);
 $('resolution').hidden=!has;$('total').textContent=stamp(duration);
 $('summary').textContent=results?(results.tracked+' / '+results.count+' frames tracked  ·  '+lines.length+' caption'+(lines.length===1?'':'s')):'';
 $('scrub').setAttribute('aria-valuemax',duration);
 $('cc').classList.toggle('toggled',showCC);$('marks').classList.toggle('toggled',marks);
 $('cc').setAttribute('aria-pressed',showCC);$('marks').setAttribute('aria-pressed',marks);
 $('filename').textContent=source||'English lip reading';$('filename').title=source;
 $('hint').textContent=results&&lines.length?'% compares these choices. Open Evidence to check the wording.':'AI drafts can miss or confuse similar-looking words.';
 motionView.refresh();
 evidenceView.refresh();
 paint();
}
function renderLines(){
 const root=$('lines');root.replaceChildren();active=-2;
 if(!lines.length){
  let title='Waiting for a video',txt='Import a clear view of someone speaking English. The model reads mouth movements without sound.';
  if(has){title='Ready to analyze';txt='Click Analyze video to compare the top three English readings. In a group shot, choose the speaker first.'}
  if(results){
   const explanations={
    no_face:['No face tracked','Use Auto speaker to select a face at the start of the range. Try a closer shot showing the full face.'],
    short_track:['Tracking was interrupted','The mouth was visible for too few frames. Choose a continuous shot with the lips clearly in view.'],
    low_motion:['Too little lip movement','A face was tracked, but the lips barely moved. Check the highlighted speaker and try a longer speaking segment.'],
    no_words:['No clear English reading','The model saw movement but could not resolve English words. Try a closer, front-facing clip of one speaker.']
   };
   [title,txt]=explanations[results.reason]||['No captions','Add a manual caption with + or run a new analysis.']
  }
  root.innerHTML='<div class="placeholder"><h3>'+title+'</h3>'+txt+'</div>';
 }
 lines.forEach((line,i)=>{
   const el=document.createElement('div');el.className='line';el.tabIndex=0;el.setAttribute('role','group');
   const label=document.createElement('div');label.className='stamp';label.textContent=stamp(line.start)+' – '+stamp(line.end);
   if(line.edited||line.quality<.42){const t=document.createElement('small');t.textContent=line.edited?'Edited':'Low visibility';t.className=line.edited?'editTag':'';label.append(t)}
   const p=document.createElement('p');
   for(const word of line.text.split(/(\s+)/)){
     if(!line.edited&&line.review?.includes(word.toLowerCase())){
       let mark=document.createElement('mark');mark.title='Uncertain model output';mark.textContent=word;p.append(mark)
     } else p.append(document.createTextNode(word));
   }
   const edit=document.createElement('button');edit.className='icon flat';edit.title='Edit caption';edit.setAttribute('aria-label','Edit caption '+(i+1));edit.innerHTML=icon('Pencil');
   edit.onclick=e=>{e.stopPropagation();if(!busy)editLine(i)};
   el.append(label,p,edit);root.append(el);
   if(line.alternatives?.length){
    const panel=document.createElement('div');panel.className='choices';el.classList.add('ranked');
    const tag=document.createElement('span');tag.className='choiceCount';tag.textContent=line.alternatives.length+' readings';label.append(tag);
    for(const [rank,choice] of line.alternatives.entries()){
      const b=document.createElement('button');b.className='reading';b.type='button';
      const chosen=line.text===choice.text;
      b.setAttribute('aria-pressed',String(chosen));b.title='Use this reading in the subtitle';
      const n=document.createElement('span');n.textContent=rank+1;
      const words=document.createElement('span');words.textContent=choice.text;
      const share=document.createElement('strong');share.textContent=choice.share===0?'<0.1%':choice.share.toFixed(1)+'%';
      b.append(n,words,share);b.style.setProperty('--weight',choice.share+'%');
      b.onclick=e=>{
        e.stopPropagation();if(busy)return;
        if(!chosen){
         if(line.edited&&!confirm('Replace your edited caption with this AI reading?'))return;
         line.text=choice.text;line.edited=false;line.selectedRank=rank+1;dirty=true;
        }
        v.pause();picking=false;seek(line.start);renderLines()
      };
      panel.append(b)
    }
    el.append(panel)
   }
   el.onclick=()=>{if(!busy){picking=false;seek(line.start);update();v.play().catch(()=>{})}};
   el.onkeydown=e=>{if(e.target===el&&e.key==='Enter')el.click()};
 });
 update()
}
function mesh(){
 const c=$('mesh'), g=c.getContext('2d');g.clearRect(0,0,720,340);
 const meshPaint=g.createLinearGradient(60,80,656,254);
 meshPaint.addColorStop(0,'#98beff');meshPaint.addColorStop(.52,'#cfacff');meshPaint.addColorStop(1,'#f2bcf7');
 const curve=(x,row)=>{
  const n=Math.abs(x),s=Math.pow(Math.max(0,1-x*x),1.12);
  const crest=(.79+.31*Math.exp(-Math.pow((n-.29)/.2,2)));
  const a=165-92*crest*s+7*n,b=167-17*s+5*n,d=167+27*s+5*n,e=170+92*Math.pow(1-x*x,1.32)+2*n;
  return row<=5?a+(b-a)*row/5:d+(e-d)*(row-6)/5;
 };
 for(let row=0;row<=11;row++){
  const path=new Path2D();
  for(let i=0;i<=32;i++){
   let x=i/16-1,y=curve(x,row),X=360+286*x;
   path.lineTo(X,y);
   if(row!==5&&row<11){
    g.strokeStyle='rgba(167,160,255,.37)';g.lineWidth=1.55;
    g.beginPath();g.moveTo(X,y);g.lineTo(X,curve(x,row+1));g.lineTo(X+(i<32?17.875:0),curve(Math.min(1,x+1/16),row));g.stroke()
   }
   if([0,5,6,11].includes(row)&&i%2===0){g.fillStyle=(row===5||row===6)?colors.accent:colors.motion;g.beginPath();g.arc(X,y,3.8,0,7);g.fill()}
  }
  g.strokeStyle=[0,5,6,11].includes(row)?meshPaint:'#9a91df94';g.lineWidth=2.3;g.stroke(path)
 }
 for(const x of [29,658]){g.fillStyle='#c4abff88';g.fillRect(x,171,32,2)}
}
function context(canvas){
 const d=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
 if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
   canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)
 }
 const g=canvas.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);return [g,w,h]
}
function box(){
 const w=stage.clientWidth,h=stage.clientHeight,k=Math.min(w/(v.videoWidth||1),h/(v.videoHeight||1)),W=k*v.videoWidth,H=k*v.videoHeight;
 return [(w-W)/2,(h-H)/2,W,H]
}
function brackets(g,x,y,w,h,color,l=17){
 g.save();g.shadowColor='#110c2b';g.shadowBlur=3;g.strokeStyle=color;g.lineWidth=1.9;
 for(const dx of [0,1])for(const dy of [0,1]){
   const a=x+dx*w,b=y+dy*h;g.beginPath();g.moveTo(a+(1-2*dx)*l,b);g.lineTo(a,b);g.lineTo(a,b+(1-2*dy)*l);g.stroke()
 }
 g.restore();
}
function contour(g,points,transform,dots=false){
 g.beginPath();points.forEach(([x,y])=>g.lineTo(...transform(x,y)));g.closePath();g.strokeStyle='#0e102594';g.lineWidth=dots?5:3.3;g.stroke();g.strokeStyle='#a4caff';g.lineWidth=dots?2.6:1.65;g.stroke();
 if(dots){g.fillStyle=colors.accent;for(let i=0;i<points.length;i+=2){g.beginPath();g.arc(...transform(...points[i]),3,0,7);g.fill()}}
}
function paint(){
 const t=v.currentTime||0;$('current').textContent=stamp(t);$('scrub').setAttribute('aria-valuenow',t);
 const j=results?Math.floor((t-results.start)*25+.0001):-1;
 const f=results?.frames[j],tracked=f?.found;
 let label=has?'Ready to analyze':'Awaiting video';
 if(results)label=tracked?'Tracking':f?'Tracking gap':'Outside range';
 $('trackingState').textContent=label;$('trackingState').classList.toggle('good',!!tracked);
 $('opening').textContent=tracked?Math.round(f.open*100)+'%':'—';$('quality').textContent=tracked?(f.quality>.72?'High':f.quality>=.42?'Fair':'Low'):'—';
 $('openBar').style.width=(tracked?Math.min(100,f.open*100):0)+'%';$('qBar').style.width=(tracked?f.quality*100:0)+'%';
 $('badgeText').textContent=!has?'SOURCE VIDEO':picking?'SELECT SPEAKER':tracked?'LIPS TRACKED':f?'TRACKING GAP':results?'PREVIEW':'SILENT PREVIEW';
 const [g]=context($('overlay')),[x,y,w,h]=box(),z=$('closeup').getContext('2d');z.clearRect(0,0,480,300);
 $('zoomHint').style.visibility=tracked?'hidden':'visible';
 if(tracked&&v.readyState>=2){
  let [rx,ry,rw,rh]=f.roi;
  z.drawImage(v,rx*v.videoWidth,ry*v.videoHeight,rw*v.videoWidth,rh*v.videoHeight,0,0,480,300);
  if(marks&&!picking){
   let [a,b,c,d]=f.face;
   brackets(g,x+a*w,y+b*h,c*w,d*h,colors.accent,Math.min(19,c*w*.18));
   const pos=(a,b)=>[x+a*w,y+b*h],zoom=(a,b)=>[(a-rx)/rw*480,(b-ry)/rh*300];
   contour(g,f.lips,pos);contour(z,f.lips,zoom,true);contour(z,f.inner,zoom);
   const cx=x+rx*w,cy=y+(ry+rh*.4)*h;
   if(motionView.on)motionView.overlay(g,pos,j);
   else if(cx>x+84){g.beginPath();g.moveTo(cx+rw*w*.12,cy);g.lineTo(cx-8,cy-16);g.lineTo(cx-26,cy-16);g.strokeStyle=colors.motion;g.lineWidth=1;g.stroke();g.fillStyle='#10132eeb';g.fillRect(cx-77,cy-26,51,20);g.fillStyle=colors.motion;g.font='600 11px Consolas';g.fillText('MOUTH',cx-68,cy-12)}
  }
 }
 if(target&&!picking&&Math.abs(t-from)<.02){
  const px=x+target[0]*w,py=y+target[1]*h;brackets(g,px-28,py-28,56,56,colors.accent,10);
  g.beginPath();g.arc(px,py,4,0,7);g.fillStyle=colors.accent;g.fill()
 }
 const idx=lines.findIndex(l=>t>=l.start-.0001&&t<l.end-.0001);
 if(active!==idx){
  active=idx;
  const list=$('lines');list.querySelector('.active')?.classList.remove('active');
  if(idx>=0){
    const row=list.children[idx];row.classList.add('active');
    let r=row.getBoundingClientRect(),p=list.getBoundingClientRect();
    if(r.top<p.top||r.bottom>p.bottom)list.scrollTop+=r.top-p.top-5;
  }
 }
 $('sub').hidden=!showCC||idx<0||picking||busy;
 $('sub').classList.toggle('above',!!(evidenceView.on&&tracked&&f.roi[1]+f.roi[3]>.78));
 if(idx>=0){
  const caption=(evidenceView.on?'Caption · ':'')+lines[idx].text;
  if($('sub').textContent!==caption)$('sub').textContent=caption;
 }
 if(motionView.on)motionView.sync(j);
 evidenceView.paint(f);
 wave(t);
}
function timelineBounds(){
 return (motionView.on||evidenceView.on)&&results&&Math.abs(results.start-from)<.025&&Math.abs(results.end-to)<.025
   ?[results.start,results.end-results.start]:[0,duration||1]
}
function wave(t){
 const [g,w,h]=context($('wave'));if(!w||!h)return;
 const [offset,dur]=timelineBounds(),y=(h-20)/2,scale=w/dur;
 t-=offset;
 const steps=[.1,.2,.5,1,2,5,10,15,20,30,60,120,300,600,1200,1800,3600,7200];
 const step=steps.find(s=>s*scale>=68)||Math.ceil(dur/8);
 g.font='11px Consolas';g.fillStyle='#a6aac9';
 const tickCount=duration?Math.ceil(dur/step):Math.max(1,Math.floor(w/94));
 for(let i=0;i<=tickCount;i++){
  const x=duration?i*step*scale:i*w/tickCount;if(x>w)break;
  g.fillStyle='#2a3049';g.fillRect(Math.round(x),6,1,h-27);g.fillStyle='#aeb4d2';
   const s=Number((offset+step*i).toFixed(2)),txt=duration?(s>=60?Math.floor(s/60)+'m '+(s%60?Number((s%60).toFixed(2))+'s':''):s+'s'):(i===0?'0s':'');
  if(x+g.measureText(txt).width<w)g.fillText(txt,x+2,h-3)
 }
 if(isPartial()){
   g.fillStyle='#8d70fc29';g.fillRect((from-offset)*scale,0,(to-from)*scale,h-17);
   g.fillStyle=colors.accent;for(let a of [from,to])g.fillRect((a-offset)*scale,2,1,h-21)
 }
 if(evidenceView.on){
  g.fillStyle=colors.accent;
  for(const word of evidenceView.words){const x=(word.t-offset)*scale;g.fillRect(x-2,1,4,7)}
 }else if(motionView.on){
  g.fillStyle=colors.accent;
  for(const e of motionView.filtered){const x=(e.t-offset)*scale;g.beginPath();g.moveTo(x-4,1);g.lineTo(x+4,1);g.lineTo(x,8);g.fill()}
 }else for(const line of lines){g.fillStyle='#cea2ff9e';g.fillRect(line.start*scale,2,Math.max(1,(line.end-line.start)*scale-2),3)}
 const n=results?.frames.length||0;
 for(let x=0;x<w;x+=3){
  const a=Math.floor((x/scale+offset-(results?.start||0))*25),b=Math.max(a+1,Math.ceil(((x+3)/scale+offset-(results?.start||0))*25));
  let m=0,found=false;
  if(a<n&&b>0&&n){
   for(let k=Math.max(0,a);k<Math.min(b,n);k++){let f=results.frames[k];if(f.found){found=true;m=Math.max(m,.82*f.motion+Math.min(.18,f.open*.5))}}
   g.fillStyle=found?(x<t*scale?colors.motion:colors.future):colors.warning;
   let amp=found?2+m*Math.max(3,y-9):5;g.fillRect(x,y-amp,2,amp*2)
  }else{g.fillStyle='#40486e';g.fillRect(x,y-1,1.8,2.5)}
 }
 if(t<-.0001||t>dur+.0001)return;
 const px=clamp(t*scale,1,w-1);g.fillStyle=colors.playhead;g.fillRect(px,2,1.5,h-19);g.beginPath();g.moveTo(px-5,0);g.lineTo(px+6,0);g.lineTo(px+.5,7);g.fill();
}
function seek(t){if(!has)return;v.currentTime=clamp(t,0,Math.max(0,duration-.0001));paint()}
function step(n){v.pause();seek((Math.floor(v.currentTime*25+.0001)+n)/25+.0002)}
function toggle(){if(busy||!has)return;picking=false;update();if(v.paused){if(v.ended||v.currentTime>=duration-.001)seek(0);v.play().catch(()=>toast('Unable to start playback.'))}else v.pause()}
function tick(){paint();if(!v.paused)requestAnimationFrame(tick)}
v.onplay=()=>{$('play').innerHTML=icon('Pause');tick()};v.onpause=()=>{$('play').innerHTML=icon('Play');paint()};
v.onloadeddata=v.onseeked=v.ontimeupdate=()=>{if(v.paused)paint()};
$('play').onclick=toggle;$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('speed').onchange=e=>v.playbackRate=Number(e.target.value);
$('marks').onclick=()=>{marks=!marks;update()};$('cc').onclick=()=>{showCC=!showCC;update()};
$('fs').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('viewer').requestFullscreen();
$('speaker').onclick=()=>{
 v.pause();if(target){target=null;picking=false;toast('Automatic selection restored. Analyze again to update the transcript.')}
 else{picking=!picking;if(picking)seek(from)}update()
};
stage.onclick=e=>{
 if(busy||!has||e.target.closest('button'))return;
 if(!picking){toggle();return}
 const r=stage.getBoundingClientRect(),[x,y,w,h]=box(),a=(e.clientX-r.left-x)/w,b=(e.clientY-r.top-y)/h;
 if(a<0||a>1||b<0||b>1)return;
 target=[a,b];picking=false;update();toast('Speaker marked. Run analysis to track this face.')
};
function scrub(e){
 const r=$('scrub').getBoundingClientRect(),[offset,dur]=timelineBounds();
 const t=offset+clamp((e.clientX-r.left)/r.width,0,1)*dur;
 seek(Math.floor(Math.min(offset+dur-.04,t)*25+.0001)/25)
}
$('scrub').onpointerdown=e=>{if(!has||busy)return;wasPlaying=!v.paused;v.pause();picking=false;update();drag=true;$('scrub').setPointerCapture(e.pointerId);scrub(e)};
$('scrub').onpointermove=e=>{if(drag)scrub(e)};
$('scrub').onlostpointercapture=()=>{if(drag&&wasPlaying)v.play();drag=false};
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){picking=false;menu(false);update();return}
 if(modal.open||e.target.matches('select,input,textarea')||busy||e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key.toLowerCase()==='o'){$('file').click();return}
 if(!has)return;
 const action={' ':toggle,ArrowLeft:()=>step(-1),ArrowRight:()=>step(1),c:()=>$('cc').click(),f:()=>$('fs').click(),m:()=>$('marks').click()};
 const fn=action[e.key]||action[e.key.toLowerCase()];if(fn){e.preventDefault();fn()}
});
function dialog(title,html,save,okText,extra){
 v.pause();$('title').textContent=title;$('content').innerHTML=html+'<div id="err" role="alert"></div>';
 const btn=(txt,cls,handler)=>{let b=document.createElement('button');b.type='button';b.className=cls;b.textContent=txt;b.onclick=handler;$('actions').append(b);return b};
 $('actions').replaceChildren();
 if(extra)btn(extra[0],extra[2]||'danger',extra[1]);
 if(save)btn('Cancel','flat',()=>modal.close());
 btn(okText||'Done','primary',null).type='submit';
 $('form').onsubmit=e=>{e.preventDefault();if(!save||save()!==false)modal.close()};modal.showModal();
}
$('close').onclick=()=>modal.close();
function times(a,b){return '<div class="fieldRow"><label>Start (seconds)<input id="begin" type="number" step="0.001" min="0" max="'+duration+'" required value="'+a.toFixed(3)+'"></label><label>End (seconds)<input id="end" type="number" step="0.001" min="0" max="'+duration+'" required value="'+b.toFixed(3)+'"></label></div>'}
function readTimes(min=0.04){
 let a=Number($('begin').value),b=Number($('end').value);
 if(a<0||b>duration+.001||b-a<min-.00001){$('err').textContent='Choose a range of at least '+min+' seconds inside this video.';return null}return [a,b]
}
$('range').onclick=()=>dialog('Analysis range','<p>Choose which part of the video to read. Caption times stay relative to the full video.</p>'+times(from,to)+'<p>Playhead at '+v.currentTime.toFixed(2)+' s · Duration '+duration.toFixed(2)+' s</p>',()=>{
 const r=readTimes(.4);if(!r)return false;from=Math.round(r[0]*25)/25;to=Math.round(r[1]*25)/25;
 target=null;picking=false;seek(from);update();if(results)toast('Run analysis to apply the new range.')
},'Apply range',['Full video',()=>{$('begin').value=0;$('end').value=duration},'flat']);
function editLine(i){
 const old=lines[i],now=Math.floor(v.currentTime*25)/25,after=lines.find(l=>l.start>now);
 const start=old?.start??now,end=old?.end??Math.min(duration,now+2,after?.start??Infinity);
 dialog(old?'Edit caption':'Add caption',times(start,end)+'<label>English text<textarea id="entry" maxlength="500" required></textarea></label>',()=>{
  const r=readTimes(),text=$('entry').value.trim().replace(/\s+/g,' ');if(!r)return false;
  if(!text){$('err').textContent='Enter caption text.';return false}
  if(lines.some(l=>l!==old&&l.start<r[1]&&l.end>r[0])){$('err').textContent='This overlaps another caption. Adjust the time range.';return false}
  const next={...old,start:r[0],end:r[1],text,edited:true,review:[],selectedRank:null};
  if(old&&(r[0]!==old.start||r[1]!==old.end))delete next.alternatives;
  if(old)lines[i]=next;else lines.push(next);
  lines.sort((a,b)=>a.start-b.start);dirty=true;renderLines();seek(r[0])
 },'Save caption',old?['Delete',()=>{lines.splice(i,1);dirty=true;modal.close();renderLines()}]:null);
 $('entry').value=old?.text||'';$('entry').focus()
}
$('add').onclick=()=>editLine(-1);
function expertForm(){
 const selection=isPartial()&&to-from<=14;
 const a=selection?from:duration<=14?0:Math.min(Math.floor(v.currentTime*25)/25,Math.max(0,duration-1));
 const b=selection?to:duration<=14?duration:Math.min(duration,a+4);
 const prior=results?.comparison;
 dialog('Compare an expert reading',
  '<p>Choose one utterance between 0.4 and 14 seconds. To follow a specific speaker, set the range and click their face using Auto speaker first.</p>'+
  times(a,b)+'<label>Expert’s English reading<textarea id="expertText" maxlength="180" required placeholder="Enter the proposed words"></textarea></label>'+
  '<p>The AI ranks its own options first. It then compares your phrase against the same frames. This replaces the current analysis.</p>',()=>{
    const range=readTimes(.4),phrase=$('expertText').value.trim().replace(/\s+/g,' ');
    if(!range)return false;
    if(range[1]-range[0]>14.00001){$('err').textContent='Limit the selection to 14 seconds.';return false}
    if(!/[A-Za-z]/.test(phrase)){$('err').textContent='Enter the proposed words in English.';return false}
    if(dirty&&!confirm('Replace your edited captions with the comparison?'))return false;
    dirty=false;from=Math.round(range[0]*25)/25;to=Math.round(range[1]*25)/25;seek(from);
    processVideo(null,phrase);
  },'Compare readings');
 $('expertText').value=prior?.expert||'';$('expertText').focus()
}
function comparisonView(){
 const r=results?.comparison;if(!r)return;
 dialog('Expert comparison','<div id="comparisonBody"></div>',null,'Review video',
 ['New comparison',()=>{modal.close();expertForm()},'flat']);
 const host=$('comparisonBody');
 const put=(tag,cls,txt,parent=host)=>{const el=document.createElement(tag);el.className=cls;el.textContent=txt;parent.append(el);return el};
 put('div','cmpMeta',stamp(r.start)+' – '+stamp(r.end)+'   ·   '+r.used+' / '+r.total+' frames used');
 put('div','eyebrow','Independent AI reading');
 put('strong','cmpLead',r.ai||'No ranked reading');
 put('div','eyebrow','Expert reading');
 put('strong','cmpLead',r.expert);
 if(r.choices?.length){
  put('div','eyebrow','Relative model weights');
  for(const [i,entry] of r.choices.entries()){
    const row=put('div','cmpRow'+(entry.isExpert?' expertRow':''),'');
    put('span','',String(i+1),row);put('span','',entry.text,row);
    put('small','',entry.isExpert?(entry.isAI?'BOTH':'EXPERT'):'AI',row);
    put('strong','',entry.shareLabel,row);
  }
 }
 const ev=results.evidence?.[0];
 put('p','cmpVerdict',ev?.summary||r.conclusion);
 if(r.observations){
   const o=r.observations;
   put('p','cmpNote',o.lipChanges+' lip changes across '+o.movements+' movement observations in this interval. These are timing cues only. They do not change the word scores.');
   const review=put('button','compact','Inspect movements');
   review.type='button';review.onclick=()=>{modal.close();motionView.show(true);seek(r.start)}
 }
 if(ev){
   const inspect=put('button','compact','Review words');inspect.id='inspectEvidence';
   inspect.type='button';inspect.onclick=()=>{modal.close();motionView.show('evidence')}
 }
 if(r.caution)put('p','cmpWarning',r.caution);
 put('p','cmpNote','These weights compare only the listed readings. Even a correct sentence can score below 0.1%. This does not establish what was said.');
}
$('compare').onclick=()=>results?.comparison?comparisonView():expertForm();
$('help').onclick=()=>dialog('Using LipScope',
 '<p><strong>1. Import a video.</strong> Use a well-lit close-up with a clear view of the lips. A local, silent 25 fps copy is used for playback and analysis.</p>'+
 '<p><strong>2. Choose the speaker.</strong> The default tracks the largest visible face at the start. For a group shot, set the range first, then click Auto speaker and pick a face. Analyze separate shots individually.</p>'+
 '<p><strong>3. Compare readings.</strong> Click a line to replay it and see the top three options. The percentages compare only those options. All three may be wrong. Click one to use it, or edit with the pencil.</p>'+
 '<p><strong>4. Compare expert.</strong> Pick a single utterance and enter an independent English interpretation. The comparison uses the longest usable span. Export TXT or JSON to keep the rankings.</p>'+
 '<p><strong>5. Behavior.</strong> Inspect movement estimates and click an observation to pause on its key frame. Frame data explains units. The timeline zooms into the analyzed range. Export CSV for measurements or JSON for the event log and landmarks.</p>'+
 '<p><strong>6. Evidence.</strong> Inspect the original readings regardless of caption edits. Select an aligned word to seek to the model’s peak. A positive log difference favors retaining it, a negative value favors omitting it. Each token can be a word, a word part or a boundary. Stability checks repeat the same footage with slight crop and boundary changes for selections up to 14 seconds.</p>'+
 '<p>Visibility measures image quality. Mouth opening is the lip gap relative to mouth width. Neither measures accuracy. Dotted words have weaker model signals. Facial motion alone can be ambiguous.</p>'+
 '<p><kbd>Space</kbd> Play / pause &nbsp; <kbd>←</kbd> <kbd>→</kbd> Frame step<br><kbd>M</kbd> Tracking &nbsp; <kbd>C</kbd> Captions &nbsp; <kbd>F</kbd> Full screen</p>'+
 '<p>English · Non-commercial research only. Use footage you have permission to analyze. All processing stays on this computer.</p>');
function menu(on){$('menu').hidden=!on;$('export').setAttribute('aria-expanded',on)}
$('export').onclick=()=>menu($('menu').hidden);
document.addEventListener('click',e=>{if(!e.target.closest('#exportWrap'))menu(false)});
for(const el of document.querySelectorAll('[data-out]'))el.onclick=()=>{
 menu(false);const type=el.dataset.out;
 if(!lines.length&&!['json','csv'].includes(type)&&!(type==='txt'&&results.comparison))return toast('Add a caption before exporting a transcript.');
 let text='';
 if(type==='csv')text=motionView.csv();
 if(type==='srt')text=lines.map((l,i)=>[i+1,stamp(l.start,true)+' --> '+stamp(l.end,true),l.text,''].join('\r\n')).join('\r\n');
 if(type==='txt')text=['LipScope   |   English visual speech draft',source,'Percentages are relative weights among listed readings, not accuracy.','',...lines.flatMap(l=>[stamp(l.start)+'  '+l.text,...(l.alternatives||[]).map((a,i)=>'  '+(i+1)+'. '+a.share.toFixed(1)+'%  '+a.text),''])].join('\r\n');
 if(type==='txt'&&results.comparison){
   const c=results.comparison;
   text+=['','EXPERT COMPARISON',stamp(c.start)+' – '+stamp(c.end)+'   '+c.used+' / '+c.total+' frames used','Independent AI   '+(c.ai||'—'),'Expert   '+c.expert,...c.choices.map((o,i)=>(i+1)+'. '+o.shareLabel+'   '+o.text+(o.isExpert?'   [expert]':'')),c.conclusion,c.caution||''].join('\r\n')
 }
 if(type==='txt')text+='\r\n'+evidenceView.exportText();
 if(type==='json')text=JSON.stringify({...results,source,language:'en',model:'Auto-AVSR int8 CTC',audioUsed:false,captions:lines});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:type==='json'?'application/json':'text/plain;charset=utf-8'}));
 a.download=(source.replace(/\.[^.]+$/,'')||'video')+'-LipScope.'+type;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),20000);if(type!=='csv')dirty=false
};
async function api(path,body){
 let r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'X-LipScope':'local'},body});
 if(!r.ok)throw Error((await r.json()).message||'Could not complete this operation.');return r.json()
}
function progress(p,title){$('busyTitle').textContent=title;$('percent').textContent=Math.round(p*100)+'%';$('fill').style.width=(p*100)+'%'}
function readyMedia(){
 return new Promise((resolve,reject)=>{
  v.onloadedmetadata=()=>{duration=v.duration;from=0;to=duration;target=null;has=true;v.playbackRate=Number($('speed').value);$('resolution').textContent=v.videoWidth+' × '+v.videoHeight+'  /  25 FPS';resolve()};
  v.onerror=()=>reject(Error('This browser could not play the preview. Open LipScope in Edge or Chrome.'));
  v.src='media?version='+Date.now();v.load()
 })
}
async function processVideo(file,expert=''){
 if(busy)return;
 if(dirty&&!confirm('Replace your edited captions? Export them first if you want to keep them.'))return;
 v.pause();picking=false;busy=true;task=file?'import':'analyze';$('cancel').disabled=false;$('toast').hidden=true;
 progress(0,file?'Importing video':'Starting local AI');update();
 try{
  await api(task,file||JSON.stringify({start:from,end:to,target,expert}));
  while(true){
   const s=await api('status');
   if(s.state==='error')throw Error(s.message);
   if(s.state==='cancelled'){toast('Cancelled.');return}
   if(s.state==='done')break;
   progress(s.progress||0,s.message);
   await new Promise(resolve=>setTimeout(resolve,240))
  }
  if(file){
    await readyMedia();source=file.name;results=null;lines=[];dirty=false
  }else{
    results=await api('result');lines=results.captions.map(l=>({...l}));dirty=false;
    seek(lines[0]?.start??from);
    if(expert&&results.comparison)comparisonView();
  }
 }catch(e){toast(e.message==='Failed to fetch'?'The local session is unavailable. Reopen LipScope.':e.message)}
 finally{busy=false;task=null;renderLines();if(evidenceView.on&&!modal.open&&has)evidenceView.open()}
}
$('cancel').onclick=()=>{$('cancel').disabled=true;$('busyTitle').textContent='Cancelling…';api('cancel','').catch(e=>toast(e.message))};
$('analyze').onclick=()=>processVideo(null);
$('choose').onclick=$('import').onclick=()=>$('file').click();
$('file').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)processVideo(f)};
document.ondragover=e=>{e.preventDefault();if(!busy)$('drop').hidden=false};
document.ondragleave=e=>{if(!e.relatedTarget)$('drop').hidden=true};
document.ondrop=e=>{e.preventDefault();$('drop').hidden=true;const f=e.dataTransfer.files[0];if(f)processVideo(f)};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=true}};
new ResizeObserver(paint).observe(stage);new ResizeObserver(paint).observe($('scrub'));
evidenceView.init();motionView.init();mesh();renderLines();
setInterval(()=>api('ping').catch(()=>{}),20000);
(async()=>{
 try{
  const st=await api('status');
  if(st.media&&!busy){
   await readyMedia();source='Current video';
   if(st.results){
    results=await api('result');lines=results.captions.map(l=>({...l}));
    from=results.start;to=results.end;target=results.target||null;
    const firstMovement=motionView.on?results.behavior?.events?.[0]?.t:null;
    seek(firstMovement??Math.min((results.comparison?.start??lines[0]?.start??from)+.24,to-.04));
   }
   renderLines();if(evidenceView.on)evidenceView.open()
  }
 }catch(e){toast(e.message)}
})();

