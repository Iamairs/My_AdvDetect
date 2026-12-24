// Input: the typed observations staged by workbook_data.py. No external resources.
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
import fs from 'node:fs/promises';
const input=JSON.parse(await fs.readFile('workbook.json','utf8'));
const W=Workbook.create(), dark='#233B50',accent='#336B87',paper='#F2F2F2',pale='#E8F3F4';
const theme='Helvetica Neue';
const target=process.argv[2]||'preview.xlsx';
const keys=Object.keys(input.names), m=input.models, n=input.names, a=input.attacks;
const list=Object.keys(a), groups={all:'八项检出',six:'前六项检出',l2:'后两项检出',normal:'常规误报',external:'新车误报'};
const r=v=>v==null?null:v/100;
const count='#,##0',pct='0.00%',raw='0.0000',pp='+0.00;-0.00;0.00';
const col=i=>String.fromCharCode(i+65);
const info=[];
const titles=['四模型对比','分模型检出','逐条件计数','分车型误报','方位与邻域','随机对照','投票贡献',...(input.shift.length?['右移配对']:[]),...(input.benign.length?['正常图变换']:[]),'稳定性','方法说明'];
const sheets=Object.fromEntries(titles.map(t=>[t,W.worksheets.add(t)]));
const use=(name,title,comment,headers,widths,values,formats,freeze=2,roles='input',filters=true)=>{
  const s=sheets[name],first=7,last=6+values.length, right=col(headers.length);
  const x=ref=>s.getRange(ref);
  if(headers.length!==widths.length||values.some(v=>v.length!==headers.length))throw Error(name+' columns');
  s.showGridLines=false;
  x('A1:A'+last).format.columnWidth=2.83203125;
  const all=x('B2:'+right+last);
  all.format.font={name:theme,size:10,color:dark};
  all.format.verticalAlignment='center';
  x('B2').values=[[title]];
  x('B2').format.font={name:theme,size:14,bold:true,color:dark};
  x('B2:'+right+'2').format.borders={bottom:{style:'thin',color:'#91B8C5'}};
  x('B2:'+right+'2').format.rowHeight=22;
  x('B3').values=[[name]];
  x('B3').format.font={name:theme,size:10,bold:true,color:accent};
  x('B5').values=[[comment]];
  x('B5').format.font={name:theme,size:10,italic:true,color:'#4A6773'};
  x('A6').values=[['x']];
  x('A6').format.font={name:theme,size:10,color:'#B8C9CD'};
  x('B6:'+right+'6').values=[headers];
  x('B7:'+right+last).values=values;
  if(filters){
    const t=s.tables.add('B6:'+right+last,true,'Experiment'+(titles.indexOf(name)+1));
    t.style='TableStyleLight1'; t.showFilterButton=true;
  }
  x('B6:'+right+'6').format.fill=paper;
  x('B6:'+right+'6').format.font={name:theme,size:10,bold:true,color:dark};
  x('B6:'+right+'6').format.horizontalAlignment='center';
  x('B5:'+right+last).format.rowHeight=14;
  widths.forEach((v,i)=>{
    const l=col(i+1);
    x(l+6+':'+l+last).format.columnWidth=v;
    const t=x(l+first+':'+l+last);
    t.format.horizontalAlignment=formats[i]?'right':'left';
    if(formats[i])t.setNumberFormat(formats[i]);
  });
  s.freezePanes.freezeRows(6);
  s.freezePanes.freezeColumns(freeze);
  info.push({name,last,right,freeze,roles,filters,title,headers});
  console.log('prepared',name,values.length);
  return x;
};
const attackTitles=list.map(k=>a[k].replace('AutoAttack','AA'));
const marks=['检测方法','ResNet18','MobileNetV1','VGG19','ViT-Tiny/16','八项平均','前六项','后两项','AUROC','TPR@5%','常规误报','误分误报','新车误报'];
const dest=use(titles[0],'MSTAR 对抗样本检测结果','按条件与模型等权。前六项为两档预算，后两项为 CW 和 DeepFool。空白代表历史资料未提供。',marks,[36,13,16,13,14,13,12,12,12,12,13,13,13],
 keys.map(k=>[n[k],...Array(12).fill(null)]),[null,pct,pct,pct,pct,pct,pct,pct,raw,pct,pct,pct,pct],2,'output',false);
const grid=use(titles[1],'各分类器的八项检出率','每行对应一个分类器和一种方法。AA 指 AutoAttack。常规和误分误报取完整正常集。来源为本轮分模型对照矩阵。',
 ['检测方法','分类器',...attackTitles,'前六项','后两项','八项平均','AUROC','TPR@5%','常规误报','误分误报','新车误报'],
 [36,18,...Array(8).fill(16),13,13,14,13,13,14,14,14],
 input.grid.map(q=>[n[q.method],m[q.model],...list.map(k=>r(q[k])),null,null,null,q.auc,r(q.tpr5),r(q.fpr),r(q.fpr_wrong)??'—',r(q.external)??'—']),
 [null,null,...Array(11).fill(pct),raw,...Array(4).fill(pct)],3,'output');
grid('L7:N'+(6+input.grid.length)).formulas=input.grid.map((q,i)=>{
 const j=i+7; return ['=AVERAGE(D'+j+':I'+j+')','=AVERAGE(J'+j+':K'+j+')','=AVERAGE(D'+j+':K'+j+')'];
});
const end=6+input.grid.length;
const ref=l=>"'分模型检出'!$"+l+"$7:$"+l+"$"+end;
const avg=(l,j,more='')=>more?'=AVERAGEIFS('+ref(l)+','+ref('B')+',$B'+j+more+')':'=AVERAGEIF('+ref('B')+',$B'+j+','+ref(l)+')';
const totalBy=Object.fromEntries(input.total.map(q=>[q.method,q]));
dest('C7:N'+(6+keys.length)).formulas=keys.map((key,i)=>{
 const j=i+7,t=totalBy[key];
 const rates=['C','D','E','F'].map(k=>avg('N',j,','+ref('C')+','+k+'$6'));
 return [...rates,'=AVERAGE(C'+j+':F'+j+')',...['L','M','O','P','Q'].map(k=>avg(k,j)),
   t.fpr_wrong==null?'':avg('R',j),t.external==null?'':avg('S',j)];
});
dest('G7:G'+(6+keys.length)).format.font={name:theme,bold:true,size:10,color:dark};
dest('G7:G'+(6+keys.length)).format.fill=pale;
for(const group of ['C7:I','K7:K']){
 const x=dest(group+(keys.length+6));
 x.conditionalFormats.add('colorScale',{colors:['#FFFFFF','#DBEEEE','#8CCBC2'],thresholds:[0,0.65,1]});
}
dest('N7:N'+(6+keys.length)).conditionalFormats.add('colorScale',{colors:['#FFFFFF','#FEF0DA','#EFB985'],thresholds:[0,0.12,0.35]});
dest('B7:B'+(6+keys.length)).format.font={name:theme,size:10,color:dark};
for(let i=0;i<keys.length;i++){
 const current=input.methodInfo[keys[i]],num=i+7;
 if(i>0&&current[0]!==input.methodInfo[keys[i-1]][0])dest('B'+num+':N'+num).format.borders={top:{style:'thin',color:'#A8C4CC'}};
 if(current[3])dest('B'+num).format.font={name:theme,size:10,bold:true,color:accent};
}
use('逐条件计数','独立校准后的检出与误报','新增检出和新增漏检相对固定五视图。扫描阈值只用于比较。来源为逐条件明细和历史五视图对比表。',
 ['检测方法','分类器','条件','成功','检出','检出率','AUROC','TPR@5%','扫描误报','正常图','误报','误报率','误分图','误分报警','误分误报','新增检出','新增漏检','全图报警率','全图 AUROC','来源'],
 [36,18,24,12,12,13,13,13,14,12,11,13,12,14,14,14,14,16,17,17],
 input.detail.map(q=>[n[q.method],m[q.model],a[q.attack],q.pos,q.tp,r(q.tpr),q.auc,r(q.tpr5),r(q.fpr5),q.n,q.fp,r(q.fpr),q.wrong,q.wrong_fp,r(q.fpr_wrong),q.tp_method_only,q.tp_five_only,r(q.tpr_all),q.auc_all,q.source]),
 [null,null,null,count,count,pct,raw,pct,pct,count,count,pct,count,count,pct,count,count,pct,raw,null],3);
use('分车型误报','常规与未见车辆的误报率','未见车辆来自同场景的 12 个额外序列。后 3 列只看分类器分对的正常图。来源为逐车型统计。',
 ['检测方法','分类器','车型','样本来源','正常图','误报','误报率','分对图','分对图误报','分对误报率'],
 [36,18,13,17,13,13,13,13,16,16],input.vehicles.map(q=>[n[q.method],m[q.model],q.vehicle,q.source==='normal'?'常规':'未见车辆',q.n,q.fp,r(q.fpr),q.correct,q.fp_correct,r(q.fpr_correct)]),
 [null,null,null,null,count,count,pct,count,count,pct],3);
const source={...a,normal:'常规正常图',external:'未见车辆',wrong:'自然误分'};
use('方位与邻域','逐层反推方位和跨层距离相关','方位命中允许误差 15°。轴线命中还允许方向相反。来源为逐模型的方位与峰值诊断。',
 ['分类器','样本','子集','判定次数','Pearson','Spearman','浅层命中','中层命中','深层命中','深层轴线命中','共用额外误差','中心为峰值','峰值占比'],
 [18,25,15,14,14,15,15,15,15,18,18,17,15],input.diagnostics.map(q=>[m[q.model],source[q.role],({all:'全部',correct:'分对',wrong:'误分',success:'共同成功'})[q.subset],q.n,q.pearson,q.spearman,r(q.early_within15),r(q.middle_within15),r(q.late_within15),r(q.late_axis15),q.shared_angle_gap,r(q.center_peak),q.peak_share]),
 [null,null,null,count,raw,raw,pct,pct,pct,pct,raw,pct,pct],3);
use('随机对照','真实方位和参考对应关系的贡献','三次独立校准，差值为原方法减对照均值。回归的打乱方位对照为事后补充。来源为随机对照统计。',
 ['对照方式','分类器','指标','原方法','种子 101','种子 202','种子 303','对照均值','差值（百分点）'],
 [38,18,17,15,15,15,15,15,22],
 input.controls.map(q=>[q.display.replaceAll(' · ',' '),m[q.model]||'四模型平均',q.metric==='tpr'?'八项检出':'新车误报',r(q.observed),r(q.seed_101),r(q.seed_202),r(q.seed_303),r(q.control_mean),q.delta]),
 [null,null,null,pct,pct,pct,pct,pct,pp],2);
use('投票贡献','原五视图中各分支的触发次数','按原融合阈值判定。仅投票指两路响应都未过线时投票补回的报警。自然误分属于常规正常图。来源为分支归因。',
 ['方法','分类器','样本','次数','仅深层','仅输出','两路触发','仅投票','未报警','总报警'],
 [32,18,26,13,13,13,16,13,13,13],
 input.attribution.map(q=>[n[q.method],m[q.model],source[q.role],q.n,q.late_only,q.output_only,q.both,q.vote_only,q.miss,q.hits]),
 [null,null,null,...Array(7).fill(count)],3);
if(input.shift.length){
 use('右移配对','整体右移一像素前后相同子集上的判定','先剔除右移后底图误分，再剔除攻击图恢复正确的样本。沿用原拟合参数和阈值。来源为严格配对统计。',
 ['方法','分类器','条件','原成功','底图误分','恢复正确','保留次数','原检出','新检出','补回','漏掉','原检出率','新检出率','差值（百分点）'],
 [36,18,24,13,14,14,14,13,13,12,12,14,14,20],
 input.shift.map(q=>[n[q.method],m[q.model],a[q.attack],q.original,q.clean_wrong,q.attack_correct,q.n,q.before,q.after,q.gained,q.lost,r(q.before_rate),r(q.after_rate),q.delta]),
 [null,null,null,...Array(8).fill(count),pct,pct,pp],3);
}
if(input.benign.length){
 const bn={normal:'原图',shift1:'右移一像素',halfpixel:'右移半像素',brightness:'提亮 5%',quantize7:'7 位量化',gaussian4:'加性高斯 σ=4/255',speckle:'模拟散斑 σ=0.10',benign_mix:'提亮、右移和模拟散斑'};
 const benign=use('正常图变换','正常图变换后的误报变化','沿用原图阈值。新增和消失均与原图相比。半像素取右移图与原图的均值。模拟散斑用乘性高斯噪声。',
 ['方法','分类器','变换','正常图','原误报','变换后误报','两次误报','新增误报','消失误报','原误报率','变换后误报率','差值（百分点）','分对图','分类准确率','分对图误报','分对图误报率'],
 [36,18,31,13,13,16,14,14,14,14,19,21,13,16,16,19],
 input.benign.map(q=>[n[q.method],m[q.model],bn[q.condition],q.n,q.before,q.after,q.both,q.gained,q.lost,r(q.before_rate),r(q.after_rate),q.delta,q.correct,null,q.correct_fp,r(q.fpr_correct)]),
 [null,null,null,...Array(6).fill(count),pct,pct,pp,count,pct,count,pct],3);
 benign('O7:O'+(6+input.benign.length)).formulas=input.benign.map((q,i)=>['=IFERROR(N'+(i+7)+'/E'+(i+7)+',"n.a.")']);
}
use('稳定性','相对固定五视图的配对差值','差值、区间和范围以百分点计。95% 区间来自 1,000 次场景抽样。重划范围来自 20 次重新拟合与校准。',
 ['方法','分类器','指标','原划分','固定五视图','配对差值','区间下限','区间上限','重划均值','平均差值','最小差值','最大差值'],
 [36,18,18,15,16,15,15,15,15,15,15,15],
 input.intervals.map(q=>[n[q.method],m[q.model]||'四模型平均',groups[q.metric],r(q.point),r(q.reference),q.delta_ci,q.low_ci,q.high_ci,r(q.mean),q.delta_repeat,q.low_repeat,q.high_repeat]),
 [null,null,null,pct,pct,pp,pp,pp,pct,pp,pp,pp],3);
const explain=use('方法说明','实验方法与对照口径','随机种子分别列出，共 77 行。前向次数含中心图。新分数只用正常图拟合。历史 LID、DoFA 使用过 PGD 图。',
 ['检测方法','分组','主分数','前向次数','计算方式','方法编号'],
 [36,26,13,14,96,31],keys.map(k=>[n[k],input.methodInfo[k][0],input.methodInfo[k][3]?'是':'',input.methodInfo[k][1],input.methodInfo[k][2],k]),
 [null,null,null,count,null,null],2,'support');
for(let i=0;i<keys.length;i++){
  const t=input.methodInfo[keys[i]][2];
  const size=Array.from(t).reduce((s,c)=>s+(c.codePointAt(0)>255?2:1),0);
  if(size>85){
   explain('F'+(i+7)).format.wrapText=true;
   explain('B'+(i+7)+':G'+(i+7)).format.rowHeight=Math.ceil(size/85)*16;
  }
}
const ranges={'四模型对比':'A1:N27','分模型检出':'A1:S12','逐条件计数':'A1:U11','分车型误报':'A1:K12','方位与邻域':'A1:N11','随机对照':'A1:J12','投票贡献':'A1:K11','右移配对':'A1:O11','正常图变换':'A1:Q14','稳定性':'A1:M11','方法说明':'A1:G11'};
W.recalculate();
for(let i=0;i<keys.length;i++){
 const j=7+i, t=totalBy[keys[i]];
 const vals=dest('G'+j+':N'+j).values[0];
 for(const [index,v] of [[0,r(t.tpr)],[3,t.auc],[4,r(t.tpr5)],[5,r(t.fpr)],[6,r(t.fpr_wrong)],[7,r(t.external)]]){
   const got=vals[index];
   if(v==null ? (got!=null&&got!=='') : typeof got!=='number'||Math.abs(got-v)>1e-10)
    throw Error('Mismatch '+keys[i]+' '+index+' '+got+' '+v);
 }
}
console.log((await W.inspect({kind:'table',range:'四模型对比!B6:N9',include:'values,formulas',tableMaxRows:4,tableMaxCols:13,maxChars:750})).ndjson);
console.log((await W.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:10},summary:'formula check'})).ndjson);
await fs.writeFile('sheetmeta.json',JSON.stringify(info),'utf8');
for(const [i,name] of titles.entries()){
 const b=await W.render({sheetName:name,range:ranges[name],scale:1,format:'png'});
 await fs.writeFile('sheet'+(i+1)+'.png',new Uint8Array(await b.arrayBuffer()));
}
const xlsx=await SpreadsheetFile.exportXlsx(W);
await xlsx.save(target);
console.log('exported',target);
