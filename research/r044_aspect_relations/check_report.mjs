// Standalone offline smoke test. Only the generated local report is loaded.
import {chromium} from 'playwright';
import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import assert from 'node:assert/strict';

const [folder,target,chrome]=process.argv.slice(2);
const b=await chromium.launch({executablePath:chrome,headless:true});
const page=await b.newPage({viewport:{width:1440,height:960},deviceScaleFactor:1});
const errors=[];
page.on("pageerror",e=>errors.push(String(e)));
page.on("request",r=>{if(!/^(file|blob|data):/.test(r.url()))errors.push(r.url())});
const check=async function(){
 await page.goto(pathToFileURL(path.resolve(folder,target)).href);
 await page.setDefaultTimeout(4500);
 await page.screenshot({path:"desktop.png",fullPage:true});
 assert.deepEqual(errors,[]);
 const view=async name=>page.locator('[data-tab="'+name+'"]').click();
 const choose=async(id,value)=>page.selectOption('#'+id,value);
 const q=async(key,s)=>page.locator('#mainTable [data-key="'+key+'"][data-scope="'+s+'"]').textContent();
 assert.equal(await q("self_consensus","all"),"95.00");
 assert.equal(await q("original","external"),"35.65");
 assert.equal(await q("curvature_late","all"),"89.49");
 assert.equal(await q("relative_late","external"),"3.58");
 assert.equal(await q("curvature_logits","all"),"91.11");
 await choose('category','all');
 assert.equal(await page.locator('#mainTable tbody tr:not(.section)').count(),77);
 await choose('order','all');
 await choose('model','resnet18');
 await page.locator('[data-key="rel_pearson"][data-scope="fgsm_4_255"]').click();
 const r=await page.locator('dialog').innerText();
 assert.match(r,/397/);assert.match(r,/2,245/);
 await page.screenshot({path:'detail.png'});
 await page.keyboard.press('Escape');
 for(const m of ['macro','resnet18','mobilenet_v1','vgg19','vit_tiny_patch16']){
  await choose('model',m);
  for(const metric of ['tpr','auc','tpr5','tpr_all','auc_all']){
   await choose('metric',metric);
   assert.equal(await page.locator('#mainTable tbody tr:not(.section)').count(),77);
   await page.evaluate(()=>{
     for(const row of document.querySelectorAll('#mainTable tbody tr:not(.section)')){
       const key=row.querySelector('th').dataset.key;
       if(row.cells.length!==16)throw Error('wrong row length: '+key+' '+row.cells.length);
       const calc=(scope)=>{
         const list=Object.keys(db.models).slice(1).filter(t=>state.model==='macro'||t===state.model);
         const s=T.cells.filter(x=>x.method===key&&list.includes(x.model)&&scope.includes(x.attack)).map(q=>q[state.metric]);
         if(s.some(q=>q==null))return '—';
         return (s.reduce((a,b)=>a+b)/s.length).toFixed(state.metric.startsWith('auc')?4:2);
       };
       for(const [f,i] of [['six',10],['l2',11],['all',12]]){
         let v=calc(db.scopes[f]),actual=row.cells[i].innerText;
         if(v!==actual&&!(Math.abs(Number(actual)-Number(v))<=(state.metric.startsWith('auc')?.000100001:.01000001)))throw Error(key+' '+f+' '+v+' '+actual);
       }
     }
   });
  }
 }
 await choose('model','macro');await choose('metric','tpr');
 await page.fill('#search','relative_late');
 assert.equal(await page.locator('#mainTable tbody tr:not(.section)').count(),1);
 await page.fill('#search','');
 const tabs=await page.locator("nav button").evaluateAll(els=>els.map(e=>e.dataset.tab));
 if(tabs.includes('ratio')){
   assert(await page.locator('#book').isVisible());
   const book=await page.locator('#book').getAttribute('href');
   assert.equal(book,'检测结果明细.xlsx');
   await fs.access(path.join(folder,book));
 }
 for(const name of tabs.slice(1)){
   await view(name);
   assert.equal(new URL(page.url()).hash,'#'+name);
   if(name==='levels'){
     assert.equal(await page.locator('#levelsTable tbody tr').count(),19);
     const five=page.locator('#levelsTable tbody tr').filter({has:page.locator('[data-level="self_consensus"]')});
     for(const [goal,avg] of [['1','89.68'],['2','93.61'],['5','95.00'],['10','96.14']]){
       await choose('budget',goal);
       assert.equal(await five.locator('td').nth(3).textContent(),avg);
     }
     await choose('budget','2');
     await page.locator('[data-level="curvature_late"]').click();
     assert.equal(await page.locator('#budgetKey').inputValue(),'curvature_late');
     assert.equal(await page.locator('#content table').last().locator('tbody tr').count(),12);
   }
   if(name==='ratio'){
     assert.equal(await page.locator('#ratioTable tbody tr').count(),7);
     const valid=await page.locator('#model option').evaluateAll(l=>l.map(e=>e.value));
     assert(valid.includes("resnet18")&&valid.includes("mobilenet_v1"));
     for(const model of valid){
       await choose('model',model);
       const legend=await page.evaluate(()=>db.supplement.models[state.model]);
       assert((await page.locator('#lead').innerText()).startsWith(legend));
       assert((await page.locator('#coverage').innerText()).endsWith(legend));
       for (const scope of ['four','eight','l2','all','cw','deepfool']){
         await choose('ratioScope',scope);
         const table=await page.evaluate(()=>{
           const rows=[...document.querySelectorAll('#ratioTable tbody tr')];
           const source=T.ratios.filter(r=>r.model===state.model&&r.scope===state.ratioScope);
           const labels=rows.map((r,i)=>[2,4,5,7,9].map((j,k)=>[r.cells[j].innerText,fmt(source[i][['tpr','before_rate','after_rate','fpr','external'][k]])]));
           return labels.flat().every(([a,b])=>a===b)&&rows.length===7;
         });
         assert(table,model+' '+scope);
       }
     }
     await choose('model','mobilenet_v1');await choose('ratioScope','four');
     assert.match(await page.locator('#content').innerText(),/97.74%/);
     assert.match(await page.locator('#content').innerText(),/CW（5 次）/);
     await choose('model','macro');
     const sub=page.waitForEvent('download');await page.locator('#download').click();
     const file=await sub;
     const csv=await fs.readFile(await file.path(),'utf8');
     assert(csv.includes('事后补充验证') && csv.includes('深层五中心比值峰值'));
     if(valid.length<5)assert(!file.suggestedFilename().includes("四模型"));
   }
   if(name==='benign'){
     assert.equal(await page.locator('#content table').first().locator('tbody tr').count(),14);
     assert.equal(await page.locator('#content table').last().locator('tbody tr').count(),8);
     assert.match(await page.locator('#content').innerText(),/9,700/);
   }
   if(name==='shift'){
     assert.equal(await page.locator('#content table').first().locator('tbody tr').count(),20);
     await choose('shiftScope','all');
     assert.match(await page.locator('#content').innerText(),/67,391/);
   }
   const fields=await page.locator("#params select").evaluateAll(els=>els.map(el=>[el.id,el.options[el.options.length-1].value]));
   for(const [k,v] of fields)await choose(k,v);
   const available=await page.locator('#model option').evaluateAll(l=>l.map(e=>e.value));
   await choose('model',available.includes('vgg19')?'vgg19':'resnet18');
   await choose('model','macro');
   let section=await page.locator('#content').innerText();
   assert(!/(undefined|NaN|Infinity|\[object Object\])/.test(section),name);
   assert((await page.locator('#lead').innerText()).startsWith(await page.locator('#model option:checked').textContent()),name);
   assert(await page.locator('#content table').count()>=1,name);
   if(name==='shift') {await choose('method','relative_late'); await choose('shiftScope','four')}
   if(name==='benign'){await choose('normalMethod','relative_late'); await choose('normalSubset','after_rate')}
   if(name==='levels'){await choose('budget','2');await choose('budgetKey','self_consensus')}
   if(name==='ratio'){await choose('ratioScope','four');await choose('ratioBase','relative_late')}
   await page.screenshot({path:name+'.png',fullPage:true});
   const links=await page.locator('a[href]').evaluateAll(els=>els.map(e=>e.getAttribute('href')));
   for(const l of links)await fs.access(path.resolve(folder,l));
 }
 await view('main');
 assert.equal(await page.locator('#model option').count(),5);
 if(tabs.includes('ratio')){
   await page.locator('[data-view="ratio"]').click();
   assert(await page.locator('#ratioTable').isVisible());
   await page.reload();
   assert(await page.locator('#ratioTable').isVisible());
   await view('main');
 }
 await choose('category','key');await choose('order','family');
 const dl=page.waitForEvent('download');await page.locator('#download').click();
 const d=await dl; const f=await d.path();assert((await fs.readFile(f,'utf8')).includes("分类输出"));
 for (const [w,h] of [[1280,800],[390,844]]){
   await view('main');
   await page.setViewportSize({width:w,height:h});
   await page.evaluate(()=>window.scrollTo(0,0));
   await page.screenshot({path:w+'.png',fullPage:true});
   for (const v of tabs){
     await view(v);await page.waitForTimeout(30);
     const test=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,document.querySelector('#content table').offsetWidth]);
     assert(test[0]<=test[1]+1,[v,...test].join(' '));
   }
 }
 assert.deepEqual(errors,[]);
 console.log("OK",tabs,"77 methods x 5 models x 5 metrics, dialogs, downloads, link targets, mobile widths verified");
};
try{await check()}finally{console.log('Page errors',errors);await b.close()}
