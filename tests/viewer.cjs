const { chromium }=require('playwright-core');
const path=require('node:path');
const fs=require('node:fs');
const assert=require('node:assert/strict');
(async()=>{
 const root=path.resolve(__dirname,'..'), base='http://127.0.0.1:'+(process.env.POLYCAM_PORT||8765);
 const exe=process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe';
 const run=process.argv[2];
 assert.match(run,/^[a-f0-9]{32}$/);
 const dir=path.join(root,'data',run);
 const ctx=await chromium.launchPersistentContext(path.join(root,'tools','browser-test'),{
 executablePath:exe,headless:true,viewport:{width:960,height:720},args:['--disable-crash-reporter','--disable-breakpad','--enable-webgl','--enable-unsafe-swiftshader']});
 try{
 const page=ctx.pages()[0],errors=[];page.on('pageerror',e=>errors.push(String(e)));
 await page.goto(base);assert(await page.getByRole('heading',{name:'NammaSpace'}).isVisible());
 await page.goto(base+'/viewer?id='+run);
 await page.waitForFunction(()=>document.body.dataset.ready==='true'||document.querySelector('#info').textContent.startsWith('Viewer error'),{},{timeout:60000});
 assert.equal(await page.locator('body').getAttribute('data-ready'),'true',await page.locator('#info').textContent());
 await page.waitForTimeout(1800);
 const timings=await page.evaluate(async()=>{
 const times=[];let prev=performance.now();
 while(times.length<120){const now=await new Promise(requestAnimationFrame);if(now>prev)times.push(now-prev);prev=now}
 times.sort((a,b)=>a-b);return {samples:times.length,median_ms:times[59],p95_ms:times[113],viewport:[innerWidth,innerHeight],agent:navigator.userAgent}
 });
 fs.writeFileSync(path.join(dir,'viewer-performance.json'),JSON.stringify(timings,null,2));
 const shot=await page.screenshot({path:path.join(dir,'viewer.png')});
 await page.mouse.move(520,360);await page.mouse.down();await page.mouse.move(600,385,{steps:8});await page.mouse.up();
 await page.waitForTimeout(500);
 assert(!shot.equals(await page.screenshot()));
 await page.getByRole('button',{name:'Reset'}).click();
 for(const name of ['Trajectory','Sparse points','Replay path'])await page.getByRole('button',{name}).click();
 await page.waitForTimeout(1000);
 await page.getByRole('button',{name:'Walk',exact:true}).click();
 await page.keyboard.down('KeyW');await page.waitForTimeout(300);await page.keyboard.up('KeyW');
 await page.getByRole('button',{name:'Orbit',exact:true}).click();
 await page.getByRole('button',{name:'Reset'}).click();
 assert.deepEqual(errors,[]);
 console.log('Dashboard, Gaussian viewer, orbit, reset and overlays passed');
 }finally{await ctx.close()}
})().catch(e=>{console.error(e);process.exitCode=1});