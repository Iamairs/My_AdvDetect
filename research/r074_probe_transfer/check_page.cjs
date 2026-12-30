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
       check(rows('readers').length===9&&rows('plainReaders').length===6&&rows('pixelGain').length===8,'paired across models');
       for(const [id,isJoint] of [['readers',true],['plainReaders',false]]){
          const a=d.readers.filter(r=>r[1].endsWith('_joint')===isJoint);
          rows(id).forEach((tr,i)=>{
             check(tr.cells[3].textContent===pct(a[i][2])&&tr.cells[4].textContent===pct(a[i][3]),id+' counts');
          });
       }
       const gain=rows('pixelGain'), eq=d.scores[t].same_fp;
       gain.forEach((row,i)=>{
         ['P_joint','score_state','md'].forEach((key,j)=>{
           const score=eq[key],expected=i<3?score.main[i][0]:score.control[i-2];
           check(row.cells[j+1].textContent===pct(expected),'pixel baseline');
         });
       });
       for(const seed of values('seed')){
         set('seed',seed);
         for(const kind of values('kind')){
           set('kind',kind);
           const methods=[m,n,'P','F'].map(c=>c+((seed==='1'&&c!=='F')?'2':'')+'_'+kind)
              .concat(['score_state','md']);
           for(const r of values('rule')){
             set('rule',r);
             const q=d.scores[t][r];
             const headlineText=[...document.querySelectorAll('#headline .read')][t==='vgg19'?0:1].innerText;
             for(const code of [m,n]){
               const method=code+(seed==='1'?'2':'')+'_joint';
               check(headlineText.includes(pct(q[method].main[0][0])),'headline');
             }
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
             methods.forEach((method,i)=>{
               const rec=q[method];
               rows('pairedNoise').forEach((tr,j)=>{
                 const a=rec.pairs[d.controls[j+2]],cell=tr.cells[i+2];
                 check(+tr.cells[1].textContent===a[0]&&a[1]+a[3]-a[4]===a[2],'noise pair size');
                 check(cell.querySelector('strong').textContent==='新增 '+a[3]&&
                       cell.querySelector('small').textContent==='消失 '+a[4],'noise pair count');
               });
               rec.noisy.forEach((v,j)=>{
                 check(rows('noisyRank')[i].cells[j+1].textContent===pct(rec.main[j][1])+' / '+pct(v),'noise rank');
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
                 const bySource=src=>src==='direct'?d.tags:d.tags.slice(0,6).map(k=>src+'__'+k);
                 const tags=source==='all'?d.groups[t].flatMap(bySource):bySource(source);
                 check(table.length===tags.length,'condition count');
                 const after=rows('byResult');
                 check(after.length===4*tags.length,'post status');
                 if(metric==='both'&&kind==='joint'&&r==='same_fp'){
                   tags.forEach((tag,i)=>methods.slice(0,4).forEach((code,j)=>{
                     const [n,h,wrong,yes,unchanged,det]=d.after[t].same_fp[tag][code.split('_')[0]];
                     const v=q[code].cells[tag];
                     check(n===v[0]&&h===v[1]&&unchanged<=wrong&&det<=yes,'post denominator');
                     const tr=after[4*i+j];
                     [[n,h],[n,n-wrong],[wrong,yes],[unchanged,det]].forEach(([den,num],a)=>{
                       check(tr.cells[a+2].querySelector('small').textContent===num+' / '+den,'post ratio');
                     });
                   }));
                 }
                 const index={hit:1,auc:2,matched:3,wrong:4,uniform:7}[metric];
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
     check(el('rule').value==='same_fp'&&el('metric').value==='both'&&rows('conditions').length===20,'TPR@5%');
     const src=el('results');
     const content=[...document.querySelectorAll('section')].map(x=>x.textContent).join(' ');
     check(!/undefined|NaN|Infinity|@@RESULTS@@/.test(content),'missing value');
     return {states,attacked,normal,evaluation:d.evaluated,bytes:src.textContent.length};
   });
   expect(stats.states===2400&&stats.attacked===144000&&stats.normal===4200,JSON.stringify(stats));
   for(const target of ['resnet18','vgg19']){
     await page.evaluate(t=>{location.hash=t+'-tpr5'},target);
     await page.waitForFunction(t=>document.querySelector('#targets [aria-pressed="true"]').dataset.value===t &&
       document.getElementById('kind').value==='joint' && document.getElementById('rule').value==='same_fp' &&
       document.querySelectorAll('#conditions tbody tr').length===20,target,{timeout:5000});
     if(show)await page.screenshot({path:path.join(pics,'tp-'+target+'.png'),fullPage:true});
     const [download]=await Promise.all([page.waitForEvent('download',{timeout:5000}),page.click('#export')]);
     const dump=fs.readFileSync(await download.path(),'utf8');
     const lines=dump.slice(1).trimEnd().split('\r\n');
     expect(dump.charCodeAt(0)===0xfeff&&lines.length===121,'UTF-8 CSV / row count');
     const exported=lines.slice(1).map(line=>line.slice(1,-1).split('","'));
     expect(exported.every(s=>s.length===15&&s[6].includes('TPR@5%')&&+s[10]===1629&&+s[11]===81&&
                (+s[7])>0&&Math.abs(100*s[8]/s[7]-Number(s[9]))<1.e-6),'CSV metrics');
     const vals=await page.evaluate(t=>{
        const d=JSON.parse(document.getElementById('results').textContent);
        const methods=t==='vgg19'?['V_joint','R_joint']:['R_joint','V_joint'];
        methods.push('P_joint','F_joint','score_state','md');
        return d.groups[t].flatMap(src=>(src==='direct'?d.tags:d.tags.slice(0,6)).flatMap(tag=>
          methods.map(method=>d.scores[t].same_fp[method].cells[src==='direct'?tag:src+'__'+tag])));
     },target);
     expect(exported.every(([,,,,,,,n,h,,,,,auc,noisy],i)=>Number(n)===vals[i][0]&&Number(h)===vals[i][1]&&
         Math.abs(+auc-100*vals[i][2])<1e-6&&Math.abs(+noisy-100*vals[i][7])<1e-6),'CSV counts and AUROC');
     console.log('CSV',target,exported.length,'rows OK');
   }
   expect(!failures.length,failures.join(','));
   console.log(stats);
 } finally{
   await browser.close();
 }
})().catch(err=>{console.error(err);process.exitCode=1});
