// 只读取离线报告。提供本地 Chrome 和 playwright-core 路径即可检查所有选项。
const {chromium}=require('playwright-core');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
const fs=require('node:fs');
const chrome=process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const root=path.resolve(__dirname,'../..');
const report=path.join(root,'docs/studies/20261230_反射网络跨分类器互换/检测报告.html');
const pics=path.join(root,'tmp/r074_report_checks');
const show=process.argv.includes('--screenshots');
const expect=(ok,m)=>{if(!ok)throw new Error(m)};
const failures=[];
(async()=>{
 const browser=await chromium.launch({executablePath:chrome,headless:true,
    args:['--disable-gpu','--no-first-run','--disable-extensions','--disable-background-networking']});
 try{
   const page=await browser.newPage({locale:'zh-CN',viewport:{width:1440,height:1050}});
   page.on('pageerror',e=>failures.push(String(e)));
   page.on('request',r=>{if(!r.url().startsWith('file:'))failures.push(r.url())});
   await page.goto(pathToFileURL(report).href);
   expect(!failures.length,failures.join(','));
   if(show)fs.mkdirSync(pics,{recursive:true});
   for(const w of [1440,960,768,390,320]){
     await page.setViewportSize({width:w,height:w<500?844:1050});
     const check=await page.evaluate(()=>{
       const main=document.documentElement;
       const issue=[...document.querySelectorAll('nav,button,select,h1,h2,h3,legend,fieldset,label,p,.tile,.controlbar')].filter(n=>{
         const r=n.getBoundingClientRect();
         return r.left<-.5||r.right>window.innerWidth+.5;
       });
       return {actual:main.scrollWidth,width:main.clientWidth,issue:issue.map(s=>s.outerHTML.slice(0,100)),
              bad:/undefined|NaN|Infinity|@@RESULTS@@/.test(document.body.innerText),
              header:document.querySelector('#headline').innerText};
     });
     expect(!check.bad&&!check.issue.length&&check.actual<=check.width+1,JSON.stringify(check));
     if(show&&[1440,390].includes(w))await page.screenshot({path:path.join(pics,'page-'+w+'.png'),fullPage:true});
     console.log('viewport',w,'OK');
   }
   await page.setViewportSize({width:1366,height:950});
   const stats=await page.evaluate(()=>{
     const el=id=>document.getElementById(id);
     const d=JSON.parse(el('results').textContent);
     const values=id=>[...el(id).options].map(o=>o.value);
     const set=(id,v)=>{el(id).value=v;el(id).dispatchEvent(new Event('change',{bubbles:true}))};
     const pct=v=>v==null?'—':(100*v).toFixed(2)+'%';
     const check=(test,label)=>{if(!test)throw new Error(label)};
     const rows=id=>[...el(id).tBodies[0].rows];
     let states=0, attacked=0, normal=0;
     for(const t of ['vgg19','resnet18']){
       el('targets').querySelector('[data-value="'+t+'"]').click();
       const [m,n]=t==='vgg19'?['V','R']:['R','V'];
       check(rows('stillWrong').length===8&&!el('rounded')&&rows('decompose').length===16&&rows('matched').length===6,'paired');
       check(rows('vehicles').length===4&&rows('serials').length===12&&rows('transfer').length===12,'contexts');
       for(const seed of values('seed')){
         set('seed',seed);
         for(const kind of values('kind')){
           set('kind',kind);
           const methods=[m,n,'P','F'].map(c=>c+((seed==='1'&&c!=='F')?'2':'')+'_'+kind)
              .concat(['score_state','md']);
           for(const r of values('rule')){
             set('rule',r);
             const q=d.scores[t][r];
             const fields=rows('overview');
             const controls=rows('controls');
             check(fields.length===methods.length&&controls.length===7,'rows');
             methods.forEach((k,i)=>{
               q[k].main.forEach(([rate,au],j)=>{
                 const b=fields[i].cells[j+1];
                 check(b.querySelector('strong').textContent===pct(rate),'main rate');
                 check(b.querySelector('small').textContent==='AUROC '+pct(au),'main area');
               });
               ['normal','wrong',...d.controls.slice(1)].forEach((g,j)=>{
                 const [cnt,hit]=g==='wrong'?q[k].wrong:q[k].fp[g];
                 check(controls[j].cells[i+1].querySelector('small').textContent===hit+' / '+cnt,'FP');
                 normal++;
               });
             });
             const den=rows('transfer');
             d.groups[t].slice(1).forEach((src,j)=>d.tags.slice(0,6).forEach((tag,i)=>{
               const key=src+'__'+tag;
               const [a,b,c]=d.sources[t][key];
               const tr=den[6*j+i];
               check(+tr.cells[2].textContent===a&&+tr.cells[3].textContent===b,'source');
               check(+tr.cells[4].querySelector('strong').textContent===c,'eligible');
               methods.slice(0,3).forEach((method,k)=>{
                  const [cnt,hit]=q[method].cells[key];
                  check(c===cnt&&tr.cells[5+k].querySelector('small').textContent===hit+' / '+cnt,'transfer');
               });
             }));
             for(const source of values('source')){
               set('source',source);
               for(const metric of values('metric')){
                 set('metric',metric);
                 const table=rows('conditions');
                 const tags=source==='direct'?d.tags:d.tags.slice(0,6).map(k=>source+'__'+k);
                 check(table.length===tags.length,'condition count');
                 const index={hit:1,auc:2,matched:3,wrong:4}[metric];
                 table.forEach((tr,i)=>methods.forEach((k,j)=>{
                   const b=tr.cells[[1,2,5,6,7,8][j]];
                   const a=q[k].cells[tags[i]];
                   const isCount=metric==='both'||metric==='hit';
                   const text=isCount?b.querySelector('strong').textContent:b.textContent;
                   const intended=isCount?(a[0]?a[1]/a[0]:null):a[index];
                   const labels=(metric==='both'?pct(a[2])+' / ':'')+pct(intended);
                   check(text===labels,JSON.stringify([t,k,r,metric,tags[i],intended,text]));
                   if(isCount)check(b.querySelector('small').textContent===a[1]+' / '+a[0],'TPR count');
                   attacked++;
                 }));
                 states++;
               }
             }
           }
         }
       }
     }
     el('atfive').click();
     check(el('rule').value==='same_fp'&&el('metric').value==='both','TPR@5%');
     const src=el('results');
     const content=[...document.querySelectorAll('section')].map(x=>x.textContent).join(' ');
     check(!/undefined|NaN|Infinity|@@RESULTS@@/.test(content),'missing value');
     return {states,attacked,normal,evaluation:d.evaluated,bytes:src.textContent.length};
   });
   expect(stats.states===1500&&stats.attacked===60000&&stats.normal===4200,JSON.stringify(stats));
   expect(!failures.length,failures.join(','));
   console.log(stats);
 } finally{
   await browser.close();
 }
})().catch(err=>{console.error(err);process.exitCode=1});
