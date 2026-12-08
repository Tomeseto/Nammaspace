const el=id=>document.getElementById(id);
let selected;
async function api(url,body){
  const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const result=await r.json(); if(!r.ok)throw Error(result.error);return result;
}
const settings={fps:'Frames / second',start:'Start (seconds)',seconds:'Duration (0 = all)',resolution:'Longest edge (px)',iterations:'Training steps',budget:'Gaussian budget',seed:'Random seed',eval_every:'Hold out every N',min_sharpness:'Min sharpness'};
function button(text,fn){const b=document.createElement('button');b.textContent=text;b.onclick=()=>Promise.resolve(fn()).catch(e=>el('message').textContent=e.message);return b}
async function refresh(){
 const data=await api('/api'),v=el('video'),prev=v.value;
 v.replaceChildren(...data.videos.map(p=>new Option(p,p)));if(data.videos.includes(prev))v.value=prev;
 if(!el('settings').children.length){
 for(const [key,choices] of Object.entries({selector:['quality','uniform'],matcher:['sequential','exhaustive']})){
 const label=document.createElement('label'),select=document.createElement('select');label.textContent=key==='selector'?'Frame selection':'SIFT matching';select.name=key;select.replaceChildren(...choices.map(c=>new Option(c,c)));label.append(select);el('settings').append(label)}
 const preset=document.createElement('select'),lbl=document.createElement('label');lbl.textContent='Training preset';preset.replaceChildren(...['Balanced','Preview','Detail'].map(s=>new Option(s,s)));preset.onchange=()=>{const v={Balanced:[768,3000,250000],Preview:[640,1000,100000],Detail:[1024,10000,500000]}[preset.value];['resolution','iterations','budget'].forEach((k,i)=>el('config').elements[k].value=v[i])};lbl.append(preset);el('settings').append(lbl);
 for(const [key,label] of Object.entries(settings)){
 const l=document.createElement('label'),i=document.createElement('input');l.textContent=label;i.type='number';i.step='any';i.required=true;i.name=key;i.value=data.defaults[key];l.append(i);el('settings').append(l)}}
 el('runs').replaceChildren(...data.runs.map(m=>button(m.video.split(/[\\/]/).pop()+' · '+m.state+' · '+m.id.slice(0,8),()=>{selected=m.id;return detail()})));
 selected??=data.runs[0]?.id;if(selected)await detail()
}
async function detail(){const m=await api('/runs/'+selected);el('details').hidden=false;el('title').textContent='Experiment '+m.id.slice(0,8);
 el('status').textContent=[m.state,m.stage,m.selected&&m.selected+' selected',m.poses&&m.poses.registered+' registered',m.model&&m.model.gaussians+' Gaussians',m.error].filter(Boolean).join(' · ');
 const actions=el('actions');actions.replaceChildren();
 if(m.model){for(const [s,p] of [['Open viewer','/viewer?id='+m.id],['Export PLY','/runs/'+m.id+'/model.ply']]){const a=document.createElement('a');a.href=p;a.textContent=s;if(s.startsWith('Export'))a.download='model.ply';actions.append(a)}if(m.model.compressed){const a=document.createElement('a');a.href='/runs/'+m.id+'/model.ply.gz';a.download='model.ply.gz';a.textContent='Compressed PLY';actions.append(a)}}
 for(const action of (['running','queued'].includes(m.state)?['cancel']:['failed','cancelled','interrupted','ready'].includes(m.state)?['resume']:[]))actions.append(button(action,async()=>{await api('/'+action,{id:m.id});await refresh()}));
 if(m.model){const report=await(await fetch('/runs/'+m.id+'/report.json')).json(),metric=report.metrics?.at(-1);
 if(metric)el('status').textContent+=' · '+metric.psnr.toFixed(2)+' dB PSNR · '+metric.ssim.toFixed(3)+' SSIM on '+report.held_out+' held-out views'}
 el('log').textContent=m.logs
}
el('upload').onchange=async e=>{try{const f=e.target.files[0];if(!f)return;el('message').textContent='Saving recording locally…';const r=await fetch('/upload/'+f.name.split('.').pop().toLowerCase(),{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:f});const out=await r.json();if(!r.ok)throw Error(out.error);await refresh();el('video').value=out.path;el('message').textContent='Recording ready'}catch(e){el('message').textContent=e.message}};
el('config').onsubmit=async e=>{e.preventDefault();try{const config=Object.fromEntries([...new FormData(e.target)].map(([k,v])=>[k,k in settings?Number(v):v]));selected=(await api('/run',{video:el('video').value,config})).id;await refresh()}catch(e){el('message').textContent=e.message}};
async function poll(){try{await refresh()}catch(e){el('message').textContent=e.message}finally{setTimeout(poll,3000)}}poll();