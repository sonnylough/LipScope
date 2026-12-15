'use strict';
// Actions and measurements reference the original 25 fps timeline, including gaps.
const motionView = (() => {
 const regions = {all:'All movements',lips:'Lips',head:'Head',eyes:'Eyes',brows:'Eyebrows',
                  corners:'Mouth corners',jaw:'Jaw',shoulders:'Shoulders',torso:'Torso',hands:'Hands'};
 const names = ['Lip gap','Head yaw','Lid gap','Chin shift','Shoulders','Hands'];
 const present=Number.isFinite, fmt=(x,u='',n=1)=>present(x)?x.toFixed(n)+u:'—';
 const pct=x=>fmt(x,'%'), deg=x=>fmt(x,'°');
 const pair=(m,key,unit=pct)=>[unit(m[key+'L']),unit(m[key+'R'])].join('  /  ');
 const average=(a,b)=>present(a)&&present(b)?(a+b)/2:null;
 let on=false, lastResult, filtered=[], previousRow=null, lastStamp=-1;
 function node(parent,tag,cls,text){
  const e=document.createElement(tag);e.className=cls;e.textContent=text;parent.append(e);return e
 }
 function init(){
  for(const [key,text] of Object.entries(regions))$('eventFilter').add(new Option(text,key));
  $('eventFilter').onchange=()=>{list();paint()};
  $('behaviorTab').onclick=()=>show(true);$('readTab').onclick=()=>show(false);
  $('evidenceTab').onclick=()=>show('evidence');
  $('frameData').onclick=details;
  for(const name of names){
   const cell=node($('measureGrid'),'div','','');
   node(cell,'span','',name);node(cell,'strong','','—')
  }
  const view=new URLSearchParams(location.search).get('view');
  if(view==='behavior'||view==='evidence')show(view==='behavior'?true:view)
 }
 function show(value){
  on=value===true;
  const proof=value==='evidence';
  $('readTab').setAttribute('aria-pressed',!on&&!proof);
  $('behaviorTab').setAttribute('aria-pressed',on);
  $('evidenceTab').setAttribute('aria-pressed',proof);
  $('evidence').hidden=!proof;
  $('transcript').classList.toggle('showBehavior',on||proof);
  for(const id of ['lines','hint','add','tracking'])$(id).hidden=on||proof;
  $('behavior').hidden=$('frameData').hidden=document.querySelector('.moment').hidden=!on;
  active=-2;lastStamp=-1;update();
  if(proof)evidenceView.open()
 }
 function refresh(){
  const data=results?.behavior;
  $('frameData').disabled=busy||!data;
  $('behaviorEmpty').hidden=!!data;$('readouts').hidden=!data;
  if(!data)$('behaviorEmpty').textContent=has?'Analyze this shot to inspect the selected speaker’s movements. For body tracking, include the shoulders and arms.':'Import a video and select a speaker to inspect face, lip and body movements.';
  if(lastResult===results)return;
  lastResult=results;lastStamp=-1;filtered=[];previousRow=null;
  $('observations').replaceChildren();$('eventFilter').value='all';
  if(!data)return;
  const s=data.stats;
  $('gestureCounts').textContent='Candidates   ·   '+(s.eyes?s.blinks:'—')+' blinks   /   '+(s.head?s.nods:'—')+' nods   /   '+(s.head?s.shakes:'—')+' shakes';
  $('behaviorNote').textContent=!s.shoulders&&!s.hands?'No reliable upper-body match. Shoulders and hands unavailable.':
    'Matched samples   ·   '+s.shoulders+' shoulders   /   '+s.torso+' torso   /   '+s.hands+' hands';
  list()
 }
 function list(){
  const root=$('observations'),key=$('eventFilter').value;
  root.replaceChildren();previousRow=null;lastStamp=-1;
  filtered=(results?.behavior?.events||[]).filter(e=>key==='all'||e.kind===key);
  $('observationCount').textContent=filtered.length+' observation'+(filtered.length===1?'':'s');
  for(const e of filtered){
   const row=node(root,'button','observation','');
   const line=node(row,'div','eventLine','');
   node(line,'span','eventTime',stamp(e.start)+' – '+stamp(e.end));
   node(line,'span','eventType',regions[e.kind]);
   node(row,'strong','',e.title);
   node(row,'span','eventDetail',e.detail);
   row.title='Inspect the frame at '+stamp(e.t);
   row.onclick=()=>{
    if(busy)return;
    v.pause();picking=false;seek(e.t);update();
    previousRow?.classList.remove('current');previousRow=row;row.classList.add('current')
   }
  }
  if(!filtered.length)node(root,'div','eventEmpty',!results?.tracked?'Select a range where the speaker’s face is visible.':
   'No sustained change met the review threshold here. Use Frame data to inspect individual measurements.');
  root.scrollTop=0
 }
 // Show nearby samples only within two frames of an uninterrupted track.
 function nearby(j){
  if(!results?.frames[j]?.found)return null;
  for(const d of [0,-1,1,-2,2]){
   const f=results.frames[j+d];
   if(f?.bodyMotion&&results.frames[j+Math.trunc(d/2)]?.found)return f
  }
  return null
 }
 function sync(j){
  if(!results?.behavior||j===lastStamp)return;
  lastStamp=j;
  const f=results.frames[j],m=f?.faceMotion||{},s=nearby(j),b=s?.bodyMotion;
  const values=[f?.found?pct(f.open*100):'—',deg(m.yaw),pct(average(m.eyeL,m.eyeR)),
                pct(m.jaw),deg(b?.shoulderTilt),b?.hands?.length||'—'];
  $('frameTime').textContent=f?.found?stamp(f.t):f?'Tracking gap':'Outside range';
  for(const [i,cell] of Array.from($('measureGrid').children).entries()){
    cell.lastChild.textContent=values[i];cell.classList.toggle('blankValue',values[i]==='—');
    cell.title=i>3?(s?'Sample at '+stamp(s.t):'No matched sample'):'Open Frame data for units and side-by-side measurements'
  }
  const t=f?.t??-1;
  let a=0,h=filtered.length;
  while(a<h){const mid=(a+h)>>1;if(filtered[mid].t<t)a=mid+1;else h=mid}
  let index=-1;
  for(const k of [a,a-1])if(filtered[k]&&t>=filtered[k].start&&t<=filtered[k].end){index=k;break}
  const row=$('observations').children[index]||null;
  if(previousRow!==row){
   previousRow?.classList.remove('current');previousRow=row;row?.classList.add('current');
   if(row&&!v.paused&&!$('observations').matches(':hover')){
    const pane=$('observations'),a=row.getBoundingClientRect(),b=pane.getBoundingClientRect();
    if(a.bottom>b.bottom||a.top<b.top)pane.scrollTop+=a.top-b.top
   }
  }
 }
 function details(){
  const j=Math.floor((v.currentTime-results.start)*25+.0001);
  const f=results.frames[j],m=f?.faceMotion||{},s=nearby(j),b=s?.bodyMotion;
  dialog('Frame data','<div id="frameTable"></div>',null,'Return to video');
  const table=$('frameTable');
  const section=t=>node(table,'div','eyebrow',t);
  const row=(name,value)=>{const r=node(table,'div','metricRow','');node(r,'span','',name);node(r,'strong','',value)};
  const note=t=>node(table,'p','cmpNote',t);
  section('Face   ·   '+stamp(f?.t??v.currentTime));
  if(f?.found){
   row('Mouth width / inner gap',fmt(f.mouth_px,' px')+'  /  '+pct(f.open*100));
   row('Yaw / pitch / roll',[m.yaw,m.pitch,m.roll].map(deg).join('  /  '));
   row('Head speed',fmt(m.headSpeed,'°/s'));
   row('Lid gap, L / R',pair(m,'eye'));row('Brow height, L / R',pair(m,'brow'));
   row('Corner lift, L / R',pair(m,'corner'));
   row('Chin shift / speed',pct(m.jaw)+'  /  '+fmt(m.jawSpeed,'%/s'));
   note('L and R follow the screen. Gaps are relative to mouth or eye width. Brow height, corner lift and chin shift use the span between outer eye corners. Chin shift is measured down from the local median.');
   note('Angles are estimates. Positive yaw points right, pitch down and roll clockwise.')
  }else note('No matched face at the playhead. Select a tracked frame for measurements.');
  section('Body'+(s?'   ·   sampled at '+stamp(s.t):''));
  if(b){
   row('Shoulder / torso tilt',deg(b.shoulderTilt)+'  /  '+deg(b.torsoTilt));
   row('Shoulder width',fmt(b.spanPx,' px'));
   for(const hand of b.hands){
    row(hand.side+' wrist speed',fmt(hand.speedPx,' px/s'))
   }
   if(!b.hands.length)note('No hand was linked to this speaker at this sample.');
   note('Body samples are taken about every 0.16 s. Wrist speed is relative to the shoulder, in preview pixels per second.')
  }else note('No nearby sample matched this speaker. Include the upper body and arms in the shot.');
  note('A dash means a measurement is unavailable. Movement can reflect camera changes and cannot verify words, intentions or truthfulness.')
 }
 function overlay(g,pos,j){
  const f=results.frames[j],m=f.faceMotion||{},p=m.points,b=nearby(j)?.bodyMotion;
  g.save();g.lineJoin=g.lineCap='round';
  const line=(points,c,width=1.5)=>{
   if(!points?.length)return;
   g.beginPath();for(const q of points)g.lineTo(...pos(...q));
   g.lineWidth=width+1.8;g.strokeStyle='#0e10257a';g.stroke();
   g.lineWidth=width;g.strokeStyle=c;g.stroke()
  };
  const dot=(q,c,r=2.5)=>{
   g.beginPath();g.arc(...pos(...q),r,0,7);g.fillStyle=c;g.fill();g.lineWidth=1.25;g.strokeStyle='#10132e';g.stroke()
  };
  const tag=(q,text,side,c)=>{
   const [x,y]=pos(...q),[ox,oy,w,h]=box();
   g.font='600 11px Consolas';const width=Math.ceil(g.measureText(text).width)+15;
   const end=x+side*31,left=end+(side<0?-width:0),base=y-17;
   if(left<ox+3||left+width>ox+w-3||base<oy+12||base>oy+h-12)return;
   g.beginPath();g.moveTo(x,y);g.lineTo(x+side*15,base);g.lineTo(end,base);g.strokeStyle=c;g.lineWidth=1;g.stroke();
   g.fillStyle='#10132eec';g.fillRect(left,base-10,width,20);g.fillStyle=c;g.fillText(text,left+7,base+4)
  };
  if(p?.length>=8){
   const [l,r,eyeL,eyeR,nose,lipL,lipR,chin]=p;
   if(present(m.browL))line([l,eyeL],colors.accent);
   if(present(m.browR))line([r,eyeR],colors.accent);
   for(const q of [eyeL,eyeR,chin])dot(q,colors.accent);
   const side=nose[0]>.58?-1:1;
   if(present(m.roll))tag(side>0?eyeR:eyeL,'ROLL '+deg(m.roll),side,colors.accent);
   tag(side<0?lipR:lipL,'GAP '+pct(f.open*100),-side,colors.motion)
  }
  if(b){
   line(b.shoulders,colors.motion,2);for(const q of b.shoulders||[])dot(q,colors.motion,3.5);
   if(b.hips){const mid=a=>a[0].map((x,i)=>(x+a[1][i])/2);line([mid(b.shoulders),mid(b.hips)],colors.motion)}
   for(const hand of b.hands){
    const pts=hand.points;
    if(hand.elbow)line([hand.shoulder,hand.elbow,hand.wrist],colors.accent);
    line(hand.trail,colors.warning,2.5);
    for(const i of [1,5,9,13,17])line([pts[0],...pts.slice(i,i+4)],colors.motion,1);
    dot(hand.wrist,colors.warning,3)
   }
  }
  g.restore()
 }
 function csv(){
  const rows=['time_s,face_tracked,mouth_width_px,lip_gap_pct,yaw_deg,pitch_deg,roll_deg,head_speed_deg_s,lid_l_pct,lid_r_pct,brow_l_pct,brow_r_pct,corner_l_pct,corner_r_pct,chin_shift_pct,chin_speed_pct_s,shoulder_tilt_deg,torso_tilt_deg,shoulder_width_px,left_wrist_x,left_wrist_y,left_wrist_speed_px_s,right_wrist_x,right_wrist_y,right_wrist_speed_px_s'];
  for(const f of results.frames){
   const m=f.faceMotion||{},b=f.bodyMotion;
   const hand=side=>{const h=b?.hands?.find(x=>x.side===side);return [h?.wrist[0],h?.wrist[1],h?.speedPx]};
   rows.push([f.t,+f.found,f.found?f.mouth_px:null,f.found?(100*f.open).toFixed(2):null,m.yaw,m.pitch,m.roll,
    m.headSpeed,m.eyeL,m.eyeR,m.browL,m.browR,m.cornerL,m.cornerR,m.jaw,m.jawSpeed,b?.shoulderTilt,b?.torsoTilt,
    b?.spanPx,...hand('left'),...hand('right')].join(','))
  }
  return rows.join('\r\n')
 }
 return {get on(){return on},get filtered(){return filtered},init,show,refresh,sync,overlay,csv}
})();
