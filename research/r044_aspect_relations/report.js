"use strict";
const $=id=>document.getElementById(id);
const db=JSON.parse($('data').textContent);
const {methods:M,models:models,attacks,groups,scopes}=db;
const T=Object.fromEntries(Object.entries(db.tables).map(([k,t])=>[k,t.data.map(v=>Object.fromEntries(t.columns.map((c,i)=>[c,v[i]])))]));
delete db.tables;
const modelKeys=Object.keys(models).filter(k=>k!=='macro'), tags=Object.keys(attacks), keys=Object.keys(M);
const base='self_consensus', aspect='original', late='curvature_late', relative='relative_late';
const opts={tpr:'检出率 (%)',auc:'AUROC',tpr5:'TPR@5% (%)',tpr_all:'全缓存报警率 (%)',auc_all:'全缓存 AUROC'};
const badge={all:'八项平均',six:'前六项',four:'4/255 三项',eight:'8/255 三项',l2:'CW 与 DeepFool',normal:'常规误报',external:'新车误报'};
const chapters={main:'检测对比',one:'逐项计数',vehicle:'新车误报',evidence:'方位与邻域',position:'位置与投票',...(db.preview?{}:{shift:'右移一像素',benign:'正常图变换'}),stability:'稳定性'};
const state={tab:'main',model:'macro',metric:'tpr',category:'key',order:'family',search:'',method:late,compare:base,scope:'all',view:'all',branch:base,shiftScope:'four',normalMethod:relative,normalSubset:'after_rate',controlMetric:'tpr',serial:relative,diag:'all',pose:'curve_gap',stable:relative};
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'","&#39;");
const good=x=>typeof x==='number'&&Number.isFinite(x);
const fmt=(x,n=2)=>good(x)?x.toFixed(n):'—', pct=x=>good(x)?fmt(x)+'%':'—', count=x=>good(x)?x.toLocaleString('zh-CN'):'—';
const signed=x=>good(x)?(x>0.000001?'+':'')+fmt(Math.abs(x)<0.000001?0:x):'—';
const mean=a=>a.length&&a.every(good)?a.reduce((x,y)=>x+y,0)/a.length:null;
const avg=(a,k)=>mean(a.map(r=>r[k])), sum=(a,k)=>a.length&&a.every(r=>good(r[k]))?a.reduce((s,r)=>s+r[k],0):null;
const digs=k=>k.startsWith('auc')?4:2;
const modelSet=m=>m==='macro'?modelKeys:[m];
const byModel=(t,m=state.model)=>m==='macro'?t:t.filter(r=>r.model===m);
const cells=new Map(),ext=new Map();
for(const q of T.cells)cells.set([q.method,q.model,q.attack].join('/'),q);
for(const q of T.extra)ext.set([q.method,q.model].join('/'),q);
const lookup=(k,m,t)=>cells.get([k,m,t].join('/'));
const rows=(k,m,v)=>modelSet(m).flatMap(a=>v.map(t=>lookup(k,a,t)));
const extra=(k,m)=>modelSet(m).map(a=>ext.get([k,a].join('/'))).filter(Boolean);
const score=(k,m,v,f)=>avg(rows(k,m,v),f);
const metricName=k=>M[k].display+(({rel_pearson:' (Pearson)',rel_rank:' (Spearman)'})[k]||'');
const note=s=>'<p class="note">'+s+'</p>';
const head=(s,h='')=>'<div class="above"><span>'+s+'</span><span>'+h+'</span></div>';
const info=s=>'<div class="method-note">'+s+'</div>';
const td=(s,cls='')=>'<td class="'+(s==='—'?'miss ': '')+cls+'">'+s+'</td>';
const tr=(a,cls='')=>'<tr class="'+cls+'">'+a.join('')+'</tr>';
const title=s=>'<th scope="row">'+s+'</th>';
const delta=(x,low=false)=>td(signed(x),!good(x)||Math.abs(x)<.005?'':(x*(low?-1:1)>0?'pos':'neg'));
const section=(s,n)=>'<tr class="section"><th colspan="'+n+'"><span>'+esc(s)+'</span></th></tr>';
const tabular=(labels,body,id='')=>'<div class="grid" tabindex="0" role="region" aria-label="'+esc(chapters[state.tab])+'"><table'+(id?' id="'+id+'"':'')+'><thead><tr>'+labels.map(l=>'<th scope="col"'+(Array.isArray(l)?' class="'+l[1]+'"':'')+'>'+(Array.isArray(l)?l[0]:l)+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table></div>';
const block=(title,body)=>'<h2>'+title+'</h2>'+body;
const link=(k,s=metricName(k))=>'<th scope="row" class="click" tabindex="0" data-key="'+k+'" title="查看方法、计数和阈值">'+esc(s)+(M[k].primary?'<span class="mark">主</span>':'')+'</th>';
const ranges=(ls)=>Object.fromEntries(ls.map(k=>[k,metricName(k)]));
const statLine=a=>'<div class="metricline">'+a.map(([name,value])=>'<div><span>'+name+'</span><b>'+value+'</b></div>').join('')+'</div>';
function choose(k,label,choices){
  if(!(state[k] in choices))state[k]=Object.keys(choices)[0];
  return '<label>'+esc(label)+'<select id="'+k+'">'+Object.entries(choices).map(([v,l])=>'<option value="'+esc(v)+'"'+(state[k]===v?' selected':'')+'>'+esc(l)+'</option>').join('')+'</select></label>';
}
function heat(x,k){
  if(!good(x))return '';
  const risk=['fpr','fpr_wrong','external'].includes(k);
  let u=risk?Math.min(1,x/(k==='fpr'?13:40)):k.startsWith('auc')?Math.max(0,2*x-1):x/100;
  const scale=risk?[[255,255,255],[252,237,221],[246,207,168],[231,169,116]]:[[248,251,252],[227,242,242],[177,224,214],[84,173,159],[15,111,105]];
  const p=Math.min(.999999,Math.max(0,u))*(scale.length-1), i=Math.floor(p);
  const c=scale[i].map((v,j)=>Math.round(v+(scale[i+1][j]-v)*(p-i)));
  return 'background:rgb('+c.join(',')+');color:'+(!risk&&u>.82?'white':(risk&&u>.35?'#753510':'#14384a'));
}
function hot(x,k,extraClass=''){
  return '<td style="'+heat(x,k)+'" class="'+extraClass+(good(x)?'':' miss')+'">'+fmt(x,digs(k))+'</td>';
}
function datum(key,scope,v,k,cls,tip){
  if(!good(v))return td('—',cls);
  return '<td tabindex="0" class="click '+cls+'" data-key="'+key+'" data-scope="'+scope+'" style="'+heat(v,k)+'" title="'+esc(tip)+'">'+fmt(v,digs(k))+'</td>';
}
function metricCell(key,m,scope,f,cls=''){
  const subset=scopes[scope]||[scope], b=rows(key,m,subset), x=avg(b,f);
  const details=b.map(r=>{
    const ref=attacks[r.attack]+'　'+models[r.model]+'　';
    if(f==='tpr')return ref+count(r.tp)+' / '+count(r.pos);
    if(f==='tpr_all')return ref+count(Math.round(r.tpr_all*r.n/100))+' / '+count(r.n);
    if(f==='tpr5')return ref+pct(r.tpr5)+'　实际误报 '+pct(r.fpr5);
    return ref+fmt(r[f],4);
  });
  const tip=(details.length>4?'各模型与条件等权，点开逐项查看':details.join('\n'));
  return datum(key,scope,x,f,cls,tip);
}
function riskCell(key,m,f,cls=''){
  const b=f==='external'?extra(key,m):rows(key,m,[tags[0]]);
  const tip=b.map(r=>models[r.model]+'　'+(f==='fpr_wrong'?count(r.wrong_fp)+' / '+count(r.wrong):count(r.fp)+' / '+count(r.n))).join('\n');
  return datum(key,f,avg(b,f==='external'?'fpr':f),f,cls,tip);
}
function listFilters(){
  const q=state.search.trim().toLowerCase();
  let selected=keys.filter(k=>((q&&state.category==='key')||state.category==='all'||(state.category==='key'&&M[k].important)||M[k].family===state.category)
     &&(!q||(k+' '+metricName(k)+' '+M[k].category).toLowerCase().includes(q)));
  const by=k=>state.order==='external'?avg(extra(k,state.model),'fpr'):score(k,state.model,scopes[state.order],state.metric);
  if(state.order!=='family')selected.sort((a,b)=>{
    const x=by(a),y=by(b);
    if(!good(x)||!good(y))return Number(good(y))-Number(good(x));
    return state.order==='external'?x-y:y-x;
  });
  return selected;
}
function main(){
  const m=state.model,f=state.metric, selected=listFilters();
  const columns=['检测方法',['前向<small>次数</small>','cost'],...tags.map((t,i)=>{
    const [name,scale]=attacks[t].replace('AutoAttack','AA').split(' ');
    return [name+(scale?'<small>'+scale+'</small>':''),[0,3,6].includes(i)?'split':''];
  }),['前六项','split summary'],'后两项',['八项平均','summary'],['常规<small>误报 %</small>','split'],'误分<small>误报 %</small>','新车<small>误报 %</small>'];
  let g='',b=[];
  for(const key of selected){
    const it=M[key];
    if(it.family!==g&&state.order==='family'){b.push(section(it.category,columns.length));g=it.family;}
    b.push(tr([link(key),td(it.views||'—','cost'),...tags.map((t,i)=>metricCell(key,m,t,f,[0,3,6].includes(i)?'split':'')),
       metricCell(key,m,'six',f,'split'),metricCell(key,m,'l2',f),metricCell(key,m,'all',f,'summary'),
       riskCell(key,m,'fpr','split'),riskCell(key,m,'fpr_wrong'),riskCell(key,m,'external')],
       key===base?'chosen':it.primary?'main':''));
  }
  const msg={tpr:'检出率使用独立正常折阈值。',auc:'AUROC 按原始分数计算，范围为 0 至 1。',tpr5:'在评价集上扫描阈值，使实际误报 ≤ 5%。此列仅作排序比较。',tpr_all:'全缓存报警率包括未成功的样本。',auc_all:'全缓存 AUROC 包括未成功的样本。'}[f];
  let h=head(selected.length+' / '+keys.length+' 行　'+msg,'<i class="scale"></i>检测值由低到高　<span style="color:#98592c">橙色越深，误报越高</span>');
  if(!b.length)return h+'<div id="no-match">没有匹配的方法。可清空搜索或切换到全部方法。</div>';
  h+=tabular(columns,b,'mainTable');
  h+=note('“主”标记实验前选定的五项分数。点方法或数字查看计数、实现和各折阈值。AA 为 AutoAttack，后两项指 CW 与 DeepFool。前向次数含中心图。历史方法缺少的结果以横线表示。');
  if(f==='tpr'){
    if(!db.preview){
      const perf=v=>T.shift.find(r=>r.model===m&&r.attack==='four'&&r.method===v);
      const shift=perf(relative), peak=perf('curvature_peak');
      h+=info('<strong>'+models[m]+'　/　右移一像素</strong>　4/255 的 '+count(shift.n)+' 次严格配对中，深层二阶与一阶之比检出率从 '+pct(shift.before_rate)+' 降到 '+pct(shift.after_rate)+'，五中心深层峰值从 '+pct(peak.before_rate)+' 变为 '+pct(peak.after_rate)+'。<button type="button" class="jump" data-view="shift">查看配对</button>');
    }
    const a=score(late,m,scopes.six,f),b=score(late,m,scopes.l2,f),p=score(base,m,scopes.l2,f);
    h+=note('<strong>'+models[m]+'</strong>　单深层二阶差分在前六项检出 '+pct(a)+'，在 CW 与 DeepFool 上为 '+pct(b)+'。固定五视图在后两项为 '+pct(p)+'。');
  }
  return h;
}
function details(key,m,scope='all',dialog=false){
  const cur=M[key], pick=tags.includes(scope)?[scope]:(scopes[scope]||tags);
  const a=rows(key,m,pick);
  let html=info(esc(cur.note)+'　<code>'+esc(key)+'</code>'+(cur.exploratory?'　追加对照':''));
  html+=statLine([['检出率',pct(avg(a,'tpr'))],['AUROC',fmt(avg(a,'auc'),4)],['TPR@5%',pct(avg(a,'tpr5'))],['新车误报',pct(avg(extra(key,m),'fpr'))]]);
  if(dialog && state.metric.endsWith('_all') && state.tab==='main'){
    html+=head('全缓存统计（含未成功样本）')+tabular(['分类器','条件','缓存总数','其中成功','报警次数','报警率','全缓存 AUROC'],a.map(r=>tr([title(models[r.model]),td(attacks[r.attack]),td(count(r.n)),td(count(r.pos)),td(good(r.tpr_all)?count(Math.round(r.tpr_all*r.n/100)):'—'),td(pct(r.tpr_all)),td(fmt(r.auc_all,4))])));
  }
  let body=[];
  if(['fpr','fpr_wrong','external'].includes(scope))html+=riskDetails(key,m);
  const headers=['分类器','条件','成功','检出','漏检','检出率','正常图','误报','误报率','AUROC','TPR@5%','扫描误报','新增检出','新增漏检'];
  for(const r of a)body.push(tr([title(models[r.model]),td(attacks[r.attack]),td(count(r.pos)),td(count(r.tp)),td(count(r.pos-r.tp)),hot(r.tpr,'tpr'),td(count(r.n)),td(count(r.fp)),td(pct(r.fpr)),td(fmt(r.auc,4)),td(pct(r.tpr5)),td(pct(r.fpr5)),td(count(r.tp_method_only)),td(count(r.tp_five_only))]));
  html+=head('逐条件判定　/　新增和漏检相对固定五视图','检出率列为 %')+tabular(headers,body);
  if(!['fpr','fpr_wrong','external'].includes(scope))html+=riskDetails(key,m);
  const cuts=byModel(T.threshold,m).filter(r=>r.method===key);
  if(cuts.length){
    html+=head('独立校准阈值','严格大于阈值报警')+tabular(['分类器','评价折','拟合折张数','校准折张数','阈值'],cuts.map(r=>tr([title(models[r.model]),td(r.fold+1),td(r.fit),td(r.cal),td(r.threshold.toPrecision(8))])));
    html+=note('只依赖固定参考库或单图差分的方法无需使用拟合折。表中列出该折可用的正常图张数。');
  }else html+=note('该行取自历史表。没有这组方法的本轮逐图校准分数。');
  return html;
}
function riskDetails(k,m){
  const labels=['分类器','常规误报 / 正常图','常规误报率','误分误报 / 误分图','误分误报率','新车误报 / 新车图','新车误报率'];
  return head('正常图判定')+tabular(labels,modelSet(m).map(n=>{
    const r=lookup(k,n,tags[0]),x=extra(k,n)[0];
    return tr([title(models[n]),td(count(r.fp)+' / '+count(r.n)),td(pct(r.fpr)),
      td(good(r.wrong)?count(r.wrong_fp)+' / '+count(r.wrong):'—'),td(pct(r.fpr_wrong)),
      td(x?count(x.fp)+' / '+count(x.n):'—'),td(pct(x?.fpr))]);
  }));
}
function showDetail(key,scope){
  $('detailTitle').textContent=metricName(key)+'　/　'+(attacks[scope]||badge[scope]||({fpr:'常规误报',fpr_wrong:'误分误报'})[scope]||'八项明细');
  $('detailBody').innerHTML=details(key,state.model,scope,true);
  $('detail').showModal();$('detail').scrollTop=0;
}

function vehicle(){
  const m=state.model,key=state.serial, list=byModel(T.averages), x=byModel(T.types);
  const a=keys.filter(k=>list.some(r=>r.method===k)&&(M[k].important||k===key||state.view==='full'));
  const detail=byModel(T.serial).filter(r=>r.method===key);
  const dtype=['检测方法','常规 BMP2','新车 BMP2','常规 T72','新车 T72','全部新车','新车中分对','车型等权','序列等权'];
  const b=a.map(k=>{
    const f=list.filter(r=>r.method===k);
    const v=(cls,s)=>hot(avg(x.filter(r=>r.method===k&&r.source===s&&r.vehicle===cls),'fpr'),'external');
    return tr([link(k),v('BMP2','normal'),v('BMP2','external'),v('T72','normal'),v('T72','external'),hot(avg(f,'fpr'),'external','summary split'),hot(avg(f,'fpr_correct'),'external'),hot(avg(f,'class_equal'),'external'),hot(avg(f,'serial_equal'),'external')],k===key?'chosen':'');
  });
  const serials=Array.from(new Set(detail.map(r=>r.serial)));
  let h=head('误报率 (%)　/　常规 BMP2 195 张、T72 196 张。新车 BMP2 392 张、T72 2,575 张。','新车共 12 个未见车辆序列')+tabular(dtype,b);
  h+=note('新车中 T72 占 86.8%。按图计算时样本多的车辆影响较大。车型等权取 BMP2 和 T72 两个误报率的平均，序列等权取 12 个序列的平均。“新车中分对”只统计分类器认对的额外车辆图。');
  h+=block(esc(metricName(key))+'，逐车核对',tabular(['车型','序列','每模型图数','误报次数','判定次数','误报率','分对图误报','分对图次数','分对图误报率'],serials.map(s=>{
    const t=detail.filter(r=>r.serial===s);
    const u=t.map(r=>r.correct?100*r.fp_correct/r.correct:null);
    return tr([title(t[0].vehicle),td(esc(s)),td(count(t[0].n)),td(count(sum(t,'fp'))),td(count(sum(t,'n'))),td(pct(avg(t,'fpr'))),td(count(sum(t,'fp_correct'))),td(count(sum(t,'correct'))),td(pct(mean(u)))]);
  })));
  return h+note('次数包含各模型的重复判定。比率先在每个模型内计算，再取平均。');
}
function evidence(){
  const a=byModel(T.diag), k=state.controlMetric;
  const control=T.control.filter(r=>r.model===state.model&&r.metric===k);
  const alt=['fpr','fpr_wrong','external'].includes(k);
  let h=head((alt?'误报对照':'八项对照')+'　/　差值为原方法减去三次对照均值',k==='auc'?'AUROC 原值':'指标为 %，差值为百分点');
  h+=tabular(['对照','原方法','种子 101','种子 202','种子 303','三次平均','差值'],
    control.map(r=>tr([title(esc(r.display)),td(fmt(r.observed,digs(k))),
      ...db.seeds.map(s=>td(fmt(r['seed_'+s],digs(k)))),td(fmt(r.control_mean,digs(k))),k==='auc'?td(fmt(r.delta,4)):delta(r.delta,alt)])));
  h+=note('打乱深层次序保留每层距离分布，破坏浅深两层参考图的对应。打乱方位只在参考预测类内进行。每个种子独立校准，三次平均只平均指标。回归的打乱方位对照在看过前两个模型后补做。');
  const diag=[['normal','常规正常图','all'],['normal','正常分对','correct'],['normal','自然误分','wrong'],['external','未见车辆','all'],...tags.map(t=>[t,attacks[t],'success'])];
  const d=diag.map(([role,label,subset])=>{
    const r=a.filter(v=>v.role===role&&v.subset===subset);
    return tr([title(label),td(count(sum(r,'n'))),td(fmt(avg(r,'pearson'),3)),td(fmt(avg(r,'spearman'),3)),
      ...['early','middle','late'].map(k=>td(pct(avg(r,k+'_within15')))),
      td(pct(avg(r,'late_axis15'))),td(fmt(avg(r,'shared_angle_gap'),3))]);
  });
  h+=block('各层能否反推出真实方位',head('前两列相关系数越高，浅深层的参考关系越接近。方位命中指圆周误差 ≤ 15°。')+
    tabular(['样本','判定次数','Pearson','Spearman','浅层命中','中层命中','深层命中','深层轴线命中','共用方位代价'],d));
  h+=note('轴线命中也允许估计角度相差 180°。这里的成功图只取共同成功子集，常规正常图是全集。下表专门比较同一批底图。');
  const names={pearson:'浅深距离相关',spearman:'浅深排名相关',early_hit:'浅层命中 (%)',middle_hit:'中层命中 (%)',late_hit:'深层命中 (%)',all_hit:'三层都命中 (%)',gap:'共用方位代价',relative:'深层二阶与一阶之比'};
  const p=byModel(T.paired).filter(r=>state.diag==='all'||r.attack===state.diag);
  const pose=byModel(T.pose).filter(r=>state.diag==='all'||r.attack===state.diag);
  h+=block('同一批底图，正常与成功样本逐一配对',head(state.diag==='all'?'八项等权':attacks[state.diag])+
    tabular(['统计量','配对次数','正常图均值','成功图均值','成功图更大','两图相同'],Object.entries(names).map(([v,label])=>{
       const b=p.filter(r=>r.variable===v);
       return tr([title(label),td(count(sum(b,'n'))),td(fmt(avg(b,'normal'),3)),td(fmt(avg(b,'success'),3)),td(pct(avg(b,'increased'))),td(pct(avg(b,'tied')))]);
    })));
  h+=block('如果能知道原图的预测类别',tabular(['曲线分数','使用当前预测类','固定原图预测类','差值（百分点）','补回次数','少检次数'],['curve_gap','curve_tangent'].map(v=>{
    const r=pose.filter(a=>a.method===v);
    return tr([link(v),td(pct(avg(r,'before_rate'))),td(pct(avg(r,'after_rate'))),delta(avg(r,'delta')),td(count(sum(r,'gained'))),td(count(sum(r,'lost')))]);
  })));
  return h+note('仅用于定位选错参考类别的影响。固定原图预测类需要知道干净底图，不能作为实际检测方法。');
}
function position(){
  const a=byModel(T.attribution).filter(r=>r.method===state.branch);
  const d=byModel(T.diag);
  let h=head('使用原融合阈值的报警次数。仅投票指两路响应都没过线、依靠类别冲突才报警。');
  h+=tabular(['样本','判定次数','仅深层','仅输出','两路都触发','仅投票','未报警','总报警'],['normal','wrong',...tags].map(t=>{
    const b=a.filter(r=>r.role===t);
    return tr([title(attacks[t]||{normal:'常规正常图',wrong:'其中自然误分'}[t]),...['n','late_only','output_only','both','vote_only','miss','hits'].map(k=>td(count(sum(b,k)),k==='hits'?'summary':''))]);
  }));
  h+=note('同一张图的两路响应先按是否超过原融合判决线分类，再统计投票独自补回的报警。各列互斥。主表单独使用某一路时重新校准了阈值，计数会不同。');
  h+=block('深层的峰值落在哪里',tabular(['样本','判定次数','中心为峰值','峰值占比均值'],['normal','external',...tags].map(t=>{
    const b=d.filter(r=>r.role===t&&['success','all'].includes(r.subset));
    return tr([title(attacks[t]||{normal:'常规正常图',external:'未见车辆'}[t]),td(count(sum(b,'n'))),td(pct(avg(b,'center_peak'))),td(pct(100*avg(b,'peak_share')))]);
  })));
  h+=note('中心和四个邻位都可以当作新的中心。每个中心都要取上下左右四邻，去重后共 13 个位置。峰值占比是最大的二阶差分均方占五处总和的比例。');
  const group=byModel(T.stable).filter(r=>r.method===state.stable);
  h+=block('五个位置各自保持相同类别时',head(esc(metricName(state.stable))+'　/　正常图五处都分对，成功图五处都分到同一错误类。')+tabular(['条件','原成功次数','保留次数','检出次数','检出率','对应底图误报次数','对应误报率','有效模型数'],tags.map(t=>{
    const b=group.filter(r=>r.attack===t);
    return tr([title(attacks[t]),td(count(sum(b,'original'))),td(count(sum(b,'n'))),td(count(sum(b,'tp'))),td(pct(avg(b,'tpr'))),td(count(sum(b,'paired_fp'))),td(pct(avg(b,'paired_fpr'))),td(b.filter(x=>x.n).length+' / '+b.length)]);
  })));
  return h+note('只要有一个模型的分母为零，四模型平均就留空。CW 和 DeepFool 的部分条件只剩很少样本，不能从中推断整体性能。');
}
function shifted(){
  const m=state.model,k=state.shiftScope,a=T.shift.filter(r=>r.model===m), group=a.filter(r=>r.attack===k);
  const selected=group.find(r=>r.method===state.method)||group.find(r=>r.method===late);
  const method=selected.method;
  const named={...badge,...attacks};
  let h=head(named[k]+'　/　同一批样本，阈值和拟合参数保持不变。','比率为 %，差值为百分点');
  h+=statLine([['原成功次数',count(selected.original)],['严格配对次数',count(selected.n)],['右移后正常图误分',count(selected.clean_wrong)],['底图分对且攻击图恢复正确',count(selected.attack_correct)]]);
  const labels=['检测方法','原位置','右移后','差值','补回','漏掉','正常误报前','正常误报后'];
  h+=tabular(labels,keys.filter(v=>group.some(r=>r.method===v)).map(v=>{
    const q=group.find(r=>r.method===v);
    return tr([link(v),hot(q.before_rate,'tpr'),hot(q.after_rate,'tpr'),delta(q.delta),td(count(q.gained)),td(count(q.lost)),hot(q.fpr_before,'fpr'),hot(q.fpr_after,'fpr')],v===method?'chosen':'');
  }));
  const scarce=a.filter(r=>r.method===method&&tags.includes(r.attack)&&r.valid!==r.cells);
  if(scarce.length)h+=info('分母为零的条件有 '+scarce.map(r=>attacks[r.attack]).join('、')+'。请按模型查看保留数量。');
  h+=note('原成功子集里，先剔除右移后正常底图误分的样本，再剔除右移后攻击图分对的样本。检出率只在剩余的严格配对上比较。正常误报仍用全体正常图。每格按模型与条件等权，任一分母为零则不显示该均值。CW 和 DeepFool 还要求两次历史推理都成功，部分模型只剩个位数，先查看保留量。');
  h+=block(metricName(method)+'，逐条件保留量',tabular(['条件','原成功','底图误分','攻击图恢复','保留','原检出','新检出','原位置 %','右移后 %','差值','补回','漏掉','有效模型'],tags.map(t=>{
    const r=a.find(q=>q.method===method&&q.attack===t);
    return tr([title(attacks[t]),...['original','clean_wrong','attack_correct','n','before','after'].map(k=>td(count(r[k]))),hot(r.before_rate,'tpr'),hot(r.after_rate,'tpr'),delta(r.delta),td(count(r.gained)),td(count(r.lost)),td(r.valid+' / '+r.cells)]);
  })));
  if(m==='macro'){
    const ds=modelKeys.map(model=>tags.map(t=>T.shift.find(r=>r.model===model&&r.method===method&&r.attack===t)));
    h+=block('各模型保留次数',tabular(['分类器',...tags.map(t=>attacks[t].replace('AutoAttack','AA'))],ds.map((row,i)=>tr([title(models[modelKeys[i]]),...row.map(r=>td(count(r.n),r.n<10?'neg':''))]))));
  }
  const peaks=byModel(T.peaks).filter(r=>r.level==='late');
  h+=block('右移后，深层响应峰值是否随图像移动',tabular(['条件','原中心为峰值','新中心为峰值','反向邻位为峰值','原中心峰值次数','其中移到反向邻位'],tags.map(t=>{
    const b=peaks.filter(r=>r.attack===t);
    return tr([title(attacks[t]),td(pct(avg(b,'initial_center'))),td(pct(avg(b,'shifted_center'))),td(pct(avg(b,'opposite'))),td(count(sum(b,'initial_center_n'))),td(pct(avg(b,'follows')))]);
  })));
  return h+note('整张图先向右移动一像素，反向邻位是再向左移动一像素的位置。镜像补边经过两次平移，边缘像素不保证完全还原。');
}
const benignNames={normal:'原图',shift1:'右移一像素',halfpixel:'右移半像素',brightness:'提亮 5%',quantize7:'7 位量化',gaussian4:'加性高斯',speckle:'模拟散斑',benign_mix:'组合变换'};
function benign(){
  const data=byModel(T.benign), names=Object.keys(benignNames);
  const which=state.normalMethod, metric=state.normalSubset;
  const methods=keys.filter(k=>data.some(r=>r.method===k));
  const take=(k,c)=>data.filter(r=>r.method===k&&r.condition===c);
  let h=head('误报率 (%)　/　每个模型都用同一批 2,425 张正常图，沿用原图阈值。',metric==='fpr_correct'?'只看变换后分类正确的图':'统计全部正常图');
  h+=tabular(['检测方法',...Object.values(benignNames)],methods.map(k=>tr([link(k),...names.map(c=>hot(avg(take(k,c),metric),'external',c==='normal'?'summary':''))],k===which?'chosen':'')));
  h+=note('右移一像素采用镜像补边，半像素取右移图与原图的均值。加性高斯噪声的标准差为 4/255。模拟散斑采用相对标准差为 0.10 的乘性高斯噪声，只作敏感性检查。组合变换依次提亮、右移一像素并加入模拟散斑。');
  h+=block(esc(metricName(which))+'，同一批正常图的变化',head('“两次误报”指同一张图变换前后都报警。新增和消失均与原图比较。','差值为百分点')+
    tabular(['变换','判定次数','误报次数','误报率','差值','两次误报','新增误报','消失误报','分对次数','分类准确率','分对图误报','分对图误报率'],names.map(c=>{
      const b=take(which,c);
      return tr([title(benignNames[c]),td(count(sum(b,'n'))),td(count(sum(b,'after'))),td(pct(avg(b,'after_rate'))),delta(avg(b,'delta'),true),td(count(sum(b,'both'))),td(count(sum(b,'gained'))),td(count(sum(b,'lost'))),td(count(sum(b,'correct'))),td(pct(100*sum(b,'correct')/sum(b,'n'))),td(count(sum(b,'correct_fp'))),td(pct(avg(b,'fpr_correct')))]);
    })));
  return h+note('半像素插值会改变分类准确率，不能单独依据误报降低判断方法更好。四模型平均时，次数相加，比率取四个模型的等权平均。每个随机变换只有一个固定种子。');
}
function stability(){
  const scope=state.scope, b=state.compare, m=state.model, low=['normal','external'].includes(scope);
  const select=t=>t.filter(r=>r.model===m&&r.metric===scope&&r.baseline===b);
  const a=select(T.ci),rep=select(T.split);
  const h=head('差值 = 当前方法 − '+metricName(b)+'　/　单位为百分点。',low?'误报越低越好':'检出越高越好');
  const rows=keys.filter(k=>a.some(q=>q.method===k)).map(k=>{
    const x=a.find(r=>r.method===k),y=rep.find(r=>r.method===k);
    return tr([link(k),td(pct(x.point)),delta(x.delta,low),td(signed(x.low)+' 至 '+signed(x.high)),td(pct(y.mean)),delta(y.delta,low),td(signed(y.low)+' 至 '+signed(y.high)),td((low?y.negative:y.positive)+' / '+y.repeats)],k===b?'chosen':'');
  });
  return h+tabular(['检测方法','原划分','差值','配对抽样 95% 区间','重划均值','平均差值','重划差值范围','优于参照'],rows)+note('配对抽样固定原判决，从 470 个采集场景中有放回抽取 1,000 轮。同一场景的底图、条件与模型共用每轮抽样次数。区间取差值的 2.5% 和 97.5% 分位数。')+note('重划把场景重新分成三折，重新估计正常图尺度、岭回归与报警阈值，共 20 次。范围为这 20 个差值的最小值和最大值，平局不算胜出。两种检查都没有重新训练分类器。');
}

function renderContent(){
  const view={main,one:()=>details(state.method,state.model),vehicle,evidence,position,shift:shifted,benign,stability};
  $('content').innerHTML=view[state.tab]();
  $('download').disabled=!$('content').querySelector('table');
}
function toolbar(){
  $('tabs').innerHTML=Object.entries(chapters).map(([v,s])=>'<button data-tab="'+v+'"'+(state.tab===v?' aria-current="page"':'')+'>'+s+'</button>').join('');
  $('right').innerHTML='';
  const shown=keys.filter(k=>T.averages.some(r=>r.method===k));
  let p='';
  switch(state.tab){
    case 'main':
      p=choose('metric','指标',opts)+choose('category','范围',{key:'核心方法和对照',all:'全部 77 行',...groups})+choose('order','排序',{family:'按研究方向',all:'八项从高到低',six:'前六项从高到低',l2:'后两项从高到低',external:'新车误报从低到高'});
      $('right').innerHTML='<label>查找<input type="search" id="search" placeholder="名称或方法编号" value="'+esc(state.search)+'"></label>';
      $('search').addEventListener('input',e=>{state.search=e.target.value;renderContent()});
      break;
    case 'one':p=choose('method','方法',ranges(keys));break;
    case 'vehicle':p=choose('view','范围',{all:'核心方法和对照',full:'全部有分组结果的方法'})+choose('serial','按序列查看',ranges(shown));break;
    case 'position':p=choose('branch','分支统计',ranges([base,'raw']))+choose('stable','同类子集',ranges([...new Set(T.stable.map(r=>r.method))]));break;
    case 'evidence':p=choose('controlMetric','对照指标',{tpr:'八项检出率',auc:'八项 AUROC',fpr:'常规误报',fpr_wrong:'误分误报',external:'新车误报'})+choose('diag','底图配对',{all:'八项平均',...attacks});break;
    case 'shift':p=choose('shiftScope','配对条件',{four:badge.four,eight:badge.eight,l2:badge.l2,all:badge.all,...attacks})+choose('method','逐条件查看',ranges([...new Set(T.shift.map(r=>r.method))]));break;
    case 'benign':p=choose('normalSubset','误报统计',{after_rate:'全部正常图',fpr_correct:'变换后分对的图'})+choose('normalMethod','按变换查看',ranges(keys.filter(k=>T.benign.some(r=>r.method===k))));break;
    case 'stability':p=choose('scope','指标',badge)+choose('compare','对照',ranges([base,aspect,late]));break;
  }
  $('params').innerHTML=p;
  const files={main:['metrics','overall','model','methods'],one:['metrics','calibration','transitions'],vehicle:['vehicles','vehicle_serial','vehicle_averages'],evidence:['controls','diagnostics','paired_features','pose_condition'],position:['attribution','stable_class','diagnostics'],shift:['shift_paired','shift_normal','shift_summary','shift_protocol','shift_peaks'],benign:['normal_checks'],stability:['bootstrap','repeat','repeat_summary']};
  const text={metrics:'逐条件明细',overall:'四模型平均',model:'逐模型平均',methods:'方法说明',calibration:'校准阈值',transitions:'配对得失',vehicles:'分车型',vehicle_serial:'分车辆序列',vehicle_averages:'车型和序列等权',controls:'随机对照',diagnostics:'方位与峰值',paired_features:'同底图配对',pose_condition:'固定原预测类',attribution:'分支计数',stable_class:'同类子集',shift_paired:'位移配对',shift_normal:'位移误报',shift_peaks:'峰值位置',shift_summary:'位移汇总',shift_protocol:'与旧口径核对',normal_checks:'正常变换明细',bootstrap:'抽样区间',repeat:'20 次重划明细',repeat_summary:'重划汇总'};
  $('sources').innerHTML=files[state.tab].map(k=>'<a href="'+k+'.csv" download>'+text[k]+' CSV</a>').join('');
  renderContent();
}
function exportVisible(){
  const lines=[[chapters[state.tab],models[state.model],...[...$('params').querySelectorAll('select')].map(e=>e.selectedOptions[0].textContent)]];
  for(const node of $('content').querySelectorAll('h2,table')){
    if(node.tagName==='H2')lines.push([], [node.textContent]);
    else{
      lines.push([]);
      for(const row of node.rows){
        lines.push([...row.cells].map(cell=>{
          const x=cell.cloneNode(true);
          x.querySelectorAll('.mark').forEach(t=>t.remove());
          x.querySelectorAll('small').forEach(t=>t.before(' '));
          return x.textContent.trim();
        }));
      }
    }
  }
  const csv=lines.map(r=>r.map(v=>'"'+v.replaceAll('"','""')+'"').join(',')).join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  a.download='MSTAR_'+chapters[state.tab]+'_'+models[state.model].replace('/','-')+'.csv';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
$('tabs').addEventListener('click',e=>{
  const k=e.target.dataset.tab;
  if(!k)return;
  state.tab=k;toolbar();$('tabs').querySelector('[aria-current]').scrollIntoView({block:'nearest',inline:'nearest'});
});
$('tools').addEventListener('change',e=>{
  if(e.target.tagName!=='SELECT')return;
  state[e.target.id]=e.target.value;
  renderContent();
});
$('content').addEventListener('click',e=>{
  if(e.target.dataset.view){$('tabs').querySelector('[data-tab="'+e.target.dataset.view+'"]').click();return}
  const c=e.target.closest('[data-key]');
  if(c)showDetail(c.dataset.key,c.dataset.scope||'all');
});
$('content').addEventListener('keydown',e=>{
  if(e.target.matches('[data-key]')&&['Enter',' '].includes(e.key)){e.preventDefault();e.target.click();}
});
$('close').onclick=()=>$('detail').close();
$('detail').onclick=e=>{
  if(e.target!==$('detail'))return;
  const b=e.target.getBoundingClientRect();
  if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)$('detail').close();
};
$('download').onclick=exportVisible;
$('model').innerHTML=Object.entries(models).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
if(db.book){$('book').hidden=false;$('book').href=db.book;$('book').download=db.book;}
if(db.preview)$('type').textContent='主表预览，右移复核进行中';
$('lead').textContent='四模型八项平均，单用输出二阶差分检出 '+pct(score('curvature_logits','macro',tags,'tpr'))+'，固定五视图为 '+pct(score(base,'macro',tags,'tpr'))+'。深层二阶与一阶之比检出 '+pct(score(relative,'macro',tags,'tpr'))+'，新车误报 '+pct(avg(extra(relative,'macro'),'fpr'))+(db.preview?'。':'，但右移后检出率大幅下降。');
toolbar();
