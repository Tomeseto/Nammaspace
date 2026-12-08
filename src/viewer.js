import * as THREE from 'three';
import {PLYLoader} from '/ply-loader.js';
import {Viewer,SceneFormat} from '/splats.js';
const el=id=>document.getElementById(id), info=el('info');
async function load(){
 const id=new URLSearchParams(location.search).get('id'),base='/runs/'+id;
 const {cameras}=await (await fetch(base+'/dataset.json')).json();
 const vec=a=>new THREE.Vector3(...a);
 function pose(c){const r=c.world_to_camera;return {p:vec(c.center),d:vec(r[2].slice(0,3)),up:vec(r[1].slice(0,3)).negate()}}
 const first=pose(cameras[0]), scene=new THREE.Scene();
 const viewer=new Viewer({rootElement:el('scene'),threeScene:scene,initialCameraPosition:first.p.toArray(),
 initialCameraLookAt:first.p.clone().add(first.d).toArray(),cameraUp:first.up.toArray(),
 sharedMemoryForWorkers:false,gpuAcceleratedSort:false,enableSIMDInSort:false,sceneRevealMode:2});
 await viewer.addSplatScene(base+'/model.ply',{format:SceneFormat.Ply,showLoadingUI:false,splatAlphaRemovalThreshold:1});
 viewer.start();
 const cam=viewer.camera,controls=viewer.controls;
 const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(cameras.map(c=>vec(c.center))),new THREE.LineBasicMaterial({color:0xffa54f}));
 line.visible=false;scene.add(line);
 const setView=c=>{const {p,d,up}=pose(c);cam.position.copy(p);cam.up.copy(up);controls.target.copy(p).add(d);cam.lookAt(controls.target);cam.fov=THREE.MathUtils.radToDeg(2*Math.atan(c.height/(2*c.K[1][1])));cam.updateProjectionMatrix();controls.update()};
 let walk=false,points,playing=false,pathStart=0;
 setView(cameras[0]);
 el('reset').onclick=()=>{playing=false;setView(cameras[0])};
 el('path').onclick=()=>{line.visible=!line.visible};
 el('sparse').onclick=async()=>{try{if(!points){const data=await(await fetch(base+'/landmarks.json')).json();const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(data.xyz,3));g.setAttribute('color',new THREE.Float32BufferAttribute(data.rgb,3));points=new THREE.Points(g,new THREE.PointsMaterial({vertexColors:true,size:.014}));scene.add(points)}else points.visible=!points.visible}catch(e){info.textContent=e.message}};
 if((await(await fetch(base)).json()).mesh){el('mesh').hidden=false;let mesh;
 el('mesh').onclick=async()=>{if(mesh){mesh.visible=!mesh.visible;return}const geometry=await new PLYLoader().loadAsync(base+'/mesh.ply');geometry.computeVertexNormals();mesh=new THREE.Mesh(geometry,new THREE.MeshNormalMaterial({side:THREE.DoubleSide}));scene.add(mesh)}}
 el('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
 el('mode').onclick=()=>{walk=!walk;controls.enabled=!walk;el('mode').textContent=walk?'Orbit':'Walk';if(walk)info.textContent='WASD to move · drag to look'};

 document.addEventListener('mousemove',e=>{if(!walk||!(e.buttons&1))return;cam.rotateOnWorldAxis(cam.up,-e.movementX*.002);cam.rotateX(-e.movementY*.002);controls.target.copy(cam.position).add(cam.getWorldDirection(new THREE.Vector3()))});
 const keys=new Set();onkeydown=e=>{if(document.activeElement.tagName!=='INPUT')keys.add(e.code)};onkeyup=e=>keys.delete(e.code);onblur=()=>keys.clear();
 el('replay').onclick=()=>{playing=!playing;pathStart=performance.now()};
 let last=performance.now(),samples=[];
 function tick(now){const delta=now-last;last=now;if(delta>0)samples.push(delta);
 if(walk){const speed=Math.max(.05,Math.min(20,Number(el('speed').value)||1))*Math.min(delta/1000,.1);
 cam.translateZ(speed*(Number(keys.has('KeyS'))-Number(keys.has('KeyW'))));cam.translateX(speed*(Number(keys.has('KeyD'))-Number(keys.has('KeyA'))));controls.target.copy(cam.position).add(cam.getWorldDirection(new THREE.Vector3()))}
 if(playing){const idx=Math.max(0,Math.floor((now-pathStart)/500));if(idx>=cameras.length)playing=false;else setView(cameras[idx])}
 if(samples.length>=60){samples.sort((a,b)=>a-b);info.textContent='Frame time '+samples[30].toFixed(1)+' ms median · '+samples[56].toFixed(1)+' ms p95';samples=[]}requestAnimationFrame(tick)}
 info.textContent='Scene ready';document.body.dataset.ready='true';requestAnimationFrame(tick);
}
load().catch(e=>{info.textContent='Viewer error · '+e.message;console.error(e)});