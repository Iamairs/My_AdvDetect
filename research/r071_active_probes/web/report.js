(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("dataset").textContent);
  const {names, methods, sets, counts} = data;
  const state = {source:"direct", metric:"rate", rule:"k", scope:"main", attack:"avg", sort:"", direction:0};
  const sourceNames = {direct:"ResNet18 直接攻击", vgg19:"VGG19 迁移", vit_tiny_patch16:"ViT-Tiny 迁移", q8:"直接攻击 · 8 位取整后"};
  const sources = ["direct", "vgg19", "vit_tiny_patch16"];
  const attackNames = {fgsm:"FGSM", pgd:"PGD", autoattack:"AutoAttack", cw:"CW", deepfool:"DeepFool"};
  const metricNames = {rate:"检出率", hits:"检出数", auc:"AUROC", equal:"TPR @ 5% FPR",
    empirical1:"TPR @ 1% FPR", fpr95:"FPR @ 95% TPR"};
  const ruleNames = {k:"15° 校准 · 目标误报 5%", k1:"15° 校准 · 目标误报 1%", source:"17° 校准 · 目标误报 5%",
    equal:"评价集 · 误报上限 5%", empirical1:"评价集 · 误报上限 1%"};
  const controlNames = {normal:"普通图", external:"未见车辆", noise_8:"均匀噪声", gaussian4:"高斯噪声",
    speckle:"乘性噪声", brightness:"亮度增加", mistakes:"自然错分", unseen_correct:"未见车分对"};
  const abbreviations = {proj:"条件重采样", md:"预测类 MD",aspect:"方位子空间 · Top-1",aspect_soft:"方位子空间 · 加权",aspect_512:"方位 Top-1 · 512",aspect_soft_512:"方位加权 · 512"};
  const nameOf = key => abbreviations[key] || methods[key].name;
  const methodClass = key => key === "proj" ? "teal" : key === "md" ? "brown" : "";
  const sum = xs => xs.reduce((a,b) => a+b,0);
  const average = xs => sum(xs)/xs.length;
  const pct = (value, digits=2) => {
    const shown = value.toFixed(digits);
    if (value < 100 && Number(shown) === 100) return ">" + (100-10**(-digits)).toFixed(digits) + "%";
    if (value > 0 && Number(shown) === 0) return "<" + (10**(-digits)).toFixed(digits) + "%";
    return shown + "%";
  };
  const ratio = (k,n) => n ? pct(100*k/n) : "—";
  const fmt = v => v.toLocaleString("en-US");
  const cutoff = v => Math.abs(v)<.01 ? v.toPrecision(6) : v.toFixed(6);
  const countPair = (k,n) => `${k}/${n}`;
  const options = (keys,label) => keys.map(k => `<option value="${k}">${label(k)}</option>`).join("");
  const escapeText = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
  const cols = () => sets[state.source];
  const activeRule = () => ["equal","empirical1"].includes(state.metric) ? state.metric : fixed() ? state.rule : "k";
  const fixed = () => ["rate","hits"].includes(state.metric);
  const hasFpr = () => !["auc","fpr95"].includes(state.metric);
  const condition = (tag,compact=false) => {
    const [type,eps] = tag.split("__").pop().split("_");
    const name = compact && type === "autoattack" ? "AA" : attackNames[type];
    return name + (eps ? ` ${eps}/255` : "");
  };
  function withSource(tag) {
    if (controlNames[tag]) return controlNames[tag];
    if (!tag.includes("__")) return condition(tag);
    return sourceNames[tag.split("__")[0]]+" · "+condition(tag);
  }
  function press(id,key,value) {
    for (const b of $(id).querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset[key] === String(value)));
    }
  }
  function onGroup(id,key,callback) {
    $(id).addEventListener("click",event => {
      const button = event.target.closest(`button[data-${key}]`);
      if (!button) return;
      press(id,key,button.dataset[key]);
      callback(button.dataset[key]);
    });
  }
  function stat(key,tag,metric=state.metric,rule=state.rule) {
    const test=methods[key].tests[tag];
    if (metric==="auc") return test.auc;
    if (metric==="fpr95") return 100*test.fp95/counts.normal;
    if (metric==="hits") return test[rule];
    return 100*test[metric==="rate" ? rule : metric]/counts[tag];
  }
  function result(key,col) {
    if (col==="fpr") {
      const n=methods[key].controls.normal[activeRule()];
      return state.metric==="hits" ? n : 100*n/counts.normal;
    }
    if (col!=="avg") return stat(key,col);
    const vals=cols().map(t=>stat(key,t));
    return state.metric==="hits" ? sum(vals) : average(vals);
  }
  function display(key,col) {
    const value=result(key,col);
    if (state.metric!=="hits") return pct(value);
    const n = col==="avg" ? sum(cols().map(t=>counts[t])) : col==="fpr" ? counts.normal : counts[col];
    return countPair(value,n);
  }
  const legacy=[...data.legacy.full,...data.legacy.small];
  const focus=["proj","md",...legacy];
  const main=["proj","md",...data.legacy.full,...names.slice(1,6)];
  const ordered=[...focus,...names.filter(k=>!focus.includes(k))];
  const scopes={
    main, legacy:focus, same:["proj","md",...data.legacy.small,...names.slice(1,6)],
    7:names.slice(0,7), 11:names.slice(0,11), 32:names.slice(0,32), all:ordered
  };
  function visibleKeys(scope,rule) {
    const items=scopes[scope];
    if (rule!=="source") return items.slice();
    if (scope==="main") return scopes.same.slice();
    return items.filter(k=>methods[k].cut.source!=null);
  }
  const sourceWarning="409 张 17° 校准图与三个历史版本的拟合图重叠。这里只列出可独立校准的方法。";
  function overview() {
    const rows=main.slice(0,5).map(m=>{
      const rates=sources.map(s=>average(sets[s].slice(0,6).map(t=>stat(m,t,"rate","k"))));
      return `<tr><th scope="row">${nameOf(m)}</th>${rates.map(v=>
        `<td><span style="--score:${v}%">${escapeText(pct(v))}</span></td>`).join("")}</tr>`;
    });
    $("overviewBars").innerHTML=`<thead><tr><th scope="col">方法</th><th scope="col">直接攻击</th>
      <th scope="col">VGG19 迁移</th><th scope="col">ViT-Tiny 迁移</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  const fitCount=m=>({csrd:2334,aspect:2334,aspect_soft:1705})[m]||512;
  const splitGroups=[sets.direct,sets.direct.slice(0,6),sets.direct.slice(6),sets.vgg19,sets.vit_tiny_patch16];
  const groupLabels=["直接八项","直接六项","CW 与 DeepFool","VGG19 迁移","ViT-Tiny 迁移"];
  function historyValue(m,tags,mode) {
    const rule=mode==="equal"?"equal":"k";
    const hits=sum(tags.map(t=>methods[m].tests[t][rule]));
    const n=sum(tags.map(t=>counts[t]));
    const macro=average(tags.map(t=>stat(m,t,mode==="auc"?"auc":"rate",rule)));
    return {value:mode==="pool"?100*hits/n:macro,hits,n};
  }
  function exportHistory() {
    const mode=$("historyMode").querySelector('[aria-pressed=true]').dataset.history;
    const rule=mode==="equal"?"equal":"k", isAuc=mode==="auc",pooled=mode==="pool";
    const detail={k:"固定阈值 · 条件等权",equal:"同误报数 · 条件等权",pool:"固定阈值 · 按次数合并",auc:"AUROC · 条件等权"}[mode];
    const col=isAuc?"AUROC":"检出率";
    const head=["目标分类器","方法","拟合图数","需真实方位","统计方式","阈值依据",
      ...groupLabels.map(v=>v+col+"（%）")];
    if(!isAuc)head.push("普通图误报率（%）","未见车误报率（%）","普通图误报数","未见车误报数","分数阈值");
    if(pooled)head.push(...groupLabels.flatMap(v=>[v+"检出数",v+"误判数"]));
    const rows=focus.map(m=>{
      const vals=splitGroups.map(tags=>historyValue(m,tags,mode));
      const row=["ResNet18",methods[m].name,fitCount(m),m.startsWith("aspect")?"是":"否",detail,
        isAuc?"无需阈值":ruleNames[rule],...vals.map(v=>v.value.toFixed(6))];
      if(!isAuc) {
        const inputs=["normal","external"],c=methods[m].controls;
        row.push(...inputs.map(t=>(100*c[t][rule]/counts[t]).toFixed(6)),...inputs.map(t=>c[t][rule]),methods[m].cut[rule]);
      }
      if(pooled)row.push(...vals.flatMap(v=>[v.hits,v.n]));
      return row;
    });
    downloadCSV(head,rows,`MSTAR071_历史对照_${mode}.csv`);
  }

  function renderHistory(mode) {
    const isAuc=mode==="auc", pooled=mode==="pool", r=mode==="equal"?"equal":"k";
    const labels=["检测方法","拟合图","直接八项","直接六项","CW 与<br>DeepFool","VGG19<br>迁移","ViT-Tiny<br>迁移"];
    if(!isAuc) labels.push("普通误报","未见车误报");
    const rows=focus.map(m=>{
      const render=tags=>{
        const {value,hits,n}=historyValue(m,tags,mode);
        return escapeText(pct(value))+(pooled?`<small>${countPair(hits,n)}</small>`:"");
      };
      const ctrl=t=>{
        const k=methods[m].controls[t][r];
        return ratio(k,counts[t])+`<small>${countPair(k,counts[t])}</small>`;
      };
      const label=nameOf(m.replace(/_512$/,""))+`<small class="compactFit">拟合 ${fmt(fitCount(m))} 张</small>`;
      const cells=[label,fmt(fitCount(m)),...splitGroups.map(render)];
      if(!isAuc) cells.push(ctrl("normal"),ctrl("external"));
      return {cls:[methodClass(m),data.legacy.small.includes(m)?"reduced":"",m==="csrd"||m==="csrd_512"?"divide":""].join(" "),cells};
    });
    $("historyTable").innerHTML=simpleTable(labels,rows);
    $("historyNote").textContent={
      k:"按 324 张独立普通图定阈值，目标误报率 5%。前五个百分比是各条件等权的检出率，后两列是实测误报率。",
      equal:"在 472 张普通评价图上事后对齐为 23 张误报（4.87%）。只用于同误报比较。各条件等权。",
      pool:"沿用目标误报率 5% 的独立阈值，检出次数直接相加再除以总次数。同一张底图可能计入多次。",
      auc:"每种条件的成功误判图与全部 472 张普通图比较，再等权平均。AUROC 不使用报警阈值。"
    }[mode];
    const interval=g=>data.legacy.intervals.find(v=>v.rule===r&&v.group===g);
    const range=g=>{
      const v=interval(g);
      return `[${v.lo.toFixed(2)}, ${v.hi.toFixed(2)}]`;
    };
    $("historyFinding").textContent={
      k:"加权版在六项直接攻击中检出 2,741/2,741，但在 CW 和 DeepFool 上只检出 173/633。原库 Top-1 版的未见车误报率为 29.30%，加权版升至 46.32%。两版之间同时改变了参考库和打分方式。",
      equal:`原库 Top-1 版比 MD 在两组迁移上分别高 ${interval("vgg19").delta.toFixed(2)} 和 ${interval("vit_tiny_patch16").delta.toFixed(2)} 个百分点。按场景配对重抽 2,000 次，保持阈值不变，差值的 95% 区间为 ${range("vgg19")} 和 ${range("vit_tiny_patch16")} 个百分点，尚不能确认它有稳定优势。`,
      pool:"VGG19 迁移中，8/255 三组占了 654/851 次。原库 Top-1 版在这三组均检出 95% 以上，合并检出率达到 87.54%。六项等权时为 74.64%。",
      auc:"原库 Top-1 版对两组迁移的平均 AUROC 都超过 95%，但独立定阈值后仅检出 74.64% 和 69.29%。分数排序好，仍可能在低误报区间漏检。"
    }[mode];
  }

  function showCoverage() {
    const render=(k,title)=>{
      const item=data.legacy.coverage[k];
      return `<div class="angleLine"><span>${title}</span><div class="rail"><i style="width:${item.q50/1.8}%"></i></div>
        <strong>${item.q50.toFixed(1)}°</strong></div>`;
    };
    $("coverage").innerHTML=`<figcaption>第 32 张参考图的角差中位数</figcaption>
       ${render("aspect","2,334 张")}${render("aspect_512","512 张")}
       <div class="angleScale"><span>0°</span><span>90°</span><span>180°</span></div>`;
  }
  // Historical references and their 512-image fits are separate scoring rules.
  const methodsText = {
    csrd:"跨层共同参照检测。用 2,334 张普通图拟合，每类保留 64 张代表图。后面三个阶段的特征各压到 32 维，用预测类的同一组非负权重重建三层特征，取带正则项的最小误差。无需方位信息。",
    aspect:"早期方位子空间。2,334 张训练图按真实类别分组。给定预测第一名和真实方位角，取最接近的 32 张同类图，拟合三个主方向。统计垂直于子空间的残差，以及沿主方向超出两个标准差的偏差。",
    aspect_soft:"毕设加权版。1,705 张参考图按预测类别分组。对前两名各找 32 个方位近邻，按与真实方位格的角差加权。三层分别估计局部方差，取三层平均残差较小的候选类别。",
    csrd_512:"使用和 MD 相同的 512 张普通图，重新拟合 CSRD 的主成分与代表图。每类有 40 至 65 张图，代表图从每类 64 张改为 32 张。测试不需要方位角。",
    aspect_512:"用同一批 512 张图重估早期方位子空间。预测第一名决定类别，实际方位决定邻域，仍取 32 张参考图、三个主方向。库缩小后，较远方位的参考图也会被纳入。",
    aspect_soft_512:"用同一批 512 张图重估毕设加权版。仍用真实方位、前两类各 32 张参考图、按角差加权和分层软投影，取两个候选中较小的残差。",
    proj:"保留选中小块的行列和，按网络预测的条件概率抽八份细节。比较原图特征到八份均值的均方距离与八份内部方差。每个输入需要一遍采样网络和九份分类器输入。",
    swap:"固定 1,024 对相邻像素。先全部交换，再随机分成两组，分别只交换一组，重复八次。用全交换引起的类别得分变化能量，除以两组响应差的平均能量，取对数。无需训练，计入原图共 18 份分类器输入。",
    cancel:"把 A 区块内的细节削弱一半。网络读取类别得分变化，只能调整 B 区的局部对比度。三种划分下，分别平均补偿前后的变化能量，取补偿后与补偿前的对数比。共七份分类器输入。",
    interact:"选六对相隔的区域，各测单独削弱和一起削弱的响应。用小网络预测联合响应偏离两项和的程度及其方差。根据实际偏差的高斯负对数似然打分，六对取平均。共 19 份分类器输入。",
    conflict:"用网络混合 2 × 2 和 4 × 4 两种局部均值，一路逐步减弱细节，另一路减弱局部结构。取三个强度下两路类别得分的差，算它到正常差值分布的马氏距离平方。共七份分类器输入。",
    invariant:"在每个 2 × 2 小块内生成三个正交的等能量改动方向，保持小块均值。训练网络让普通图的末层特征尽量稳定。检测时取三个方向引起的特征图均方变化的平均。共四份分类器输入。",
    md:"在 512 张正常图上用真实类别拟合十个类中心与共享类内协方差。测试时只取最后一次 ReLU 之前的特征，到预测类别中心的马氏距离平方越大越可疑。只用一份分类器输入。",
    jpeg:"按质量 75 压缩灰度图，计算压缩前后最后阶段完整特征图的欧氏距离。",
    jad:"在同一次 JPEG 处理后，用末阶段特征距离除以首个卷积层的输出距离，衡量变化传到深层后放大了多少。",
    regression:"用正常图前三阶段的通道均值拟合岭回归，预测第四阶段的通道均值。预测与实际深层特征之间的均方误差越大，分数越高。",
    gap:"取分类器第二名减第一名的原始类别得分。两者越接近，分数越高。只需一次分类器前向计算。",
    proj_uniform:"保留同样的可行区间，按均匀分布抽样。候选图数量、随机数、灰度量化与特征打分方式和条件重采样相同。",
    proj_raw:"只计算待测图到八份候选特征均值的均方距离 D，省去方差归一化。",
    proj_loss:"直接测量网络对实际小块取值的交叉熵。可改变的位置取平均，不使用分类器深层特征。",
    swap_all:"只测一次全交换相对原图的类别得分变化能量。",
    swap_feature:"区域同向性的计算改用最后阶段的通道均值，替换原来的十类得分。",
    swap_diff:"只测两组互补交换后类别得分差的平均能量，即同向性分数的分母。",
    cancel_a:"只减弱 A 区的细节，读类别得分的变化能量。",
    cancel_after:"在 B 区补偿后，只测相对原图的类别得分变化能量。",
    cancel_unconditioned:"把反馈给补偿网络的类别得分变化设为零，仍计算补偿后与补偿前的能量对数比。",
    cancel_quiet_raw:"把反馈设为零，只测补偿后的类别得分变化能量。",
    interact_raw:"把联合处理的响应减去两次单独响应之和，取剩余项的平均平方。",
    interact_norm:"按单独处理两区的响应尺度归一化，再计算非线性剩余项的平均平方。",
    interact_single:"只看分别处理两个区域引起的响应尺度。计算两区能量和的平方根，加 0.005 后平方，对六对取平均。",
    conflict_fixed:"将两种局部均值的混合权重固定为 0.5，再用独立拟合的正常响应分布计算距离。",
    conflict_detail:"沿减弱细节的方向做三次不同强度的处理，取类别得分变化的平均平方。",
    conflict_coarse:"沿减弱局部结构的方向做三次不同强度的处理，取类别得分变化的平均平方。",
    invariant_random:"把学到的三个方向替换成等能量的随机正交方向，仍计算末层特征图的平均变化。",
    invariant_shuffled:"把学到的方向沿小块网格错开 7 行、11 列。像素位置保持不变。",
    invariant_relative:"对学习方向和随机方向引起的特征图变化能量作比，再取对数。",
    jpeg_direction:"限制压缩残差的正负幅度后，对 8 × 8 区域随机变号六次。比较统一方向和随机方向引起的末阶段特征变化能量，取对数比。",
    jpeg_limited:"将 JPEG 残差限幅，使向正负两侧改变都不越界，只测沿原方向变化的末阶段特征均方差。"
  };

  function heatColor(value) {
    const palette = state.metric === "fpr95"
      ? [[252,246,238],[246,214,184],[231,164,118],[191,94,54],[140,54,23]]
      : [[241,245,242],[209,235,225],[155,215,197],[59,148,129],[7,98,82]];
    const pos = Math.max(0,Math.min(100,value)) / 25;
    const i = Math.min(3,Math.floor(pos));
    const rgb = palette[i].map((c,j)=>Math.round(c+(palette[i+1][j]-c)*(pos-i)));
    const luminance = sum(rgb.map((c,j)=>{
      const v=c/255;
      return [0.2126,0.7152,0.0722][j] * (v<=.04045 ? v/12.92 : ((v+.055)/1.055)**2.4);
    }));
    return `background:rgb(${rgb.join(",")});color:${luminance<.18 ? "#fff" : "#071e1a"}`;
  }
  function orderKeys() {
    const keys=visibleKeys(state.scope,fixed()?state.rule:"k");
    if (!state.sort || !state.direction) return keys;
    return keys.sort((a,b)=>state.direction*(result(a,state.sort)-result(b,state.sort)));
  }
  function colName(col,short) {
    if (col==="fpr") return state.metric==="hits" ? "误报数" : "误报率";
    if (col==="avg") return state.metric==="hits" ? "检出合计" : (cols().length+" 项平均");
    return condition(col,short);
  }
  function colHeading(col) {
    const direction=col===state.sort ? state.direction : 0;
    const order=direction===0 ? "none" : direction<0 ? "descending" : "ascending";
    const count=col==="avg" ? (state.metric==="hits" ? `${fmt(sum(cols().map(t=>counts[t])))} 次` : "条件等权")
      : col==="fpr" ? `n = ${counts.normal}` : `n = ${counts[col]}`;
    const arrow=direction===0 ? "" : `<span class="sort" aria-hidden="true">${direction>0 ? "↑":"↓"}</span>`;
    const full=colName(col,false);
    return `<th scope="col" aria-sort="${order}"><button class="order" data-sort="${col}" title="${full} · 点击排序" aria-label="${full}，${count}，点击排序">${colName(col,true)}${arrow}<small>${count}</small></button></th>`;
  }
  function cell(key,col) {
    const cls = col==="avg" || col==="fpr" ? col : "";
    const value = result(key,col);
    const fill = cls ? "" : heatColor(state.metric==="hits" ? 100*value/counts[col] : value);
    const warn = col==="fpr" && (state.metric==="hits" ? 100*value/counts.normal : value)>10;
    const label = `${methods[key].name}，${colName(col,false)}，${display(key,col)}，查看详情`;
    return `<td class="${cls}"><button data-method="${key}" data-col="${col}" style="${fill}" class="${warn?"warn":""}" aria-label="${escapeText(label)}">${escapeText(display(key,col))}</button></td>`;
  }
  function methodButton(key) {
    const idx=visibleKeys(state.scope,fixed()?state.rule:"k").indexOf(key);
    const mark= ["proj","md"].includes(key) ? '<i class="identify"></i>' : `<span class="id">${String(idx+1).padStart(2,"0")}</span>`;
    return `<button class="method ${key}" data-method="${key}" data-col="method" title="${methods[key].name} · 查看方法说明">${mark}<span class="title">${nameOf(key)}</span></button>`;
  }
  function matrix(mobile) {
    const tags = mobile ? [state.attack] : [...cols(),"avg"];
    if (hasFpr()) tags.push("fpr");
    const countMode=state.metric==="hits";
    const widths=tags.map(t=>{
      const size=t==="avg" ? (countMode ? 104:91) : (t==="fpr" ? 86:0);
      return !mobile && size ? `<col style="width:${size}px">` : "<col>";
    }).join("");
    const firstCol=mobile ? (hasFpr() ? "45%":"59%") : ["7","11"].includes(state.scope) ? "172px":"194px";
    const unit=countMode ? "报警 / 总数" : metricNames[state.metric]+" (%)";
    const rows=orderKeys().map(key=>{
      const separator=!state.direction && ["csrd","csrd_512","swap","jpeg","proj_uniform","proj_raw"].includes(key);
      const cls=(separator?"groupStart ":"")+(nameOf(key).length>8 ? "long" : "");
      return `<tr class="${cls}" data-row="${key}"><th scope="row">${methodButton(key)}</th>${tags.map(t=>cell(key,t)).join("")}</tr>`;
    }).join("");
    const clear = state.direction ? '<button class="textBtn resetSort" data-sort="clear">恢复顺序</button>' : "";
    return `<table class="matrix${countMode ? " compactNum":""}" aria-label="${sourceNames[state.source]} · ${metricNames[state.metric]}">
      <colgroup><col style="width:${firstCol}">${widths}</colgroup>
      <thead><tr><th scope="col">检测方法 ${clear}<small>${unit}</small></th>${tags.map(colHeading).join("")}</tr></thead>
      <tbody>${rows}</tbody></table>`;
  }
  function descriptor() {
    const detail = fixed() ? ruleNames[state.rule] : state.metric==="auc" ? "无需阈值" : "经验 ROC";
    return [sourceNames[state.source],metricNames[state.metric],detail].join("　·　");
  }
  function tableNotes() {
    const notes={
      rate:"列标题下方为成功误判数。点列名排序，点数字查看检出、漏检与阈值。",
      hits:"分子是报警数，分母是该组样本数。颜色按比例显示，合计按次数累加。",
      auc:"AUROC 与阈值无关。接近满分但未达到 100% 时用 >99.99% 表示。点数字查看四位小数。",
      equal:"根据 472 张评价普通图事后选点，允许最多 23 张误报。结果用于同误报比较。",
      empirical1:"根据 472 张评价普通图事后选点，允许最多 4 张误报。结果用于同误报比较。",
      fpr95:"每列事后单独找出至少检出 95% 时的最小普通误报率。橙色越深，误报越多。"
    };
    const prefix=state.source==="q8" ? "仅统计取整后仍误判的直接攻击。 " : "";
    const keyset=visibleKeys(state.scope, fixed()?state.rule:"k");
    const usesLegacy=keyset.some(m=>legacy.includes(m));
    const scopeMsg=$("scopeNote");
    scopeMsg.hidden=!usesLegacy;
    if (usesLegacy) {
      const reduced=keyset.some(k=>data.legacy.small.includes(k));
      const msg=fixed()&&state.rule==="source" ? sourceWarning : reduced ?
        "标有 512 的三行与 MD 共用 512 张拟合图。方位方法还使用真实方位角。" :
        "CSRD 和 Top-1 用 2,334 张图拟合，加权版用 1,705 张。两版方位子空间都读取真实方位角。";
      scopeMsg.innerHTML=`<span>${msg}</span><a href="#legacy">查看同量对照与方法区别 ↓</a>`;
    }
    $("tableHint").textContent=prefix+notes[state.metric];
    $("scale").classList.toggle("isFpr",state.metric==="fpr95");
    $("printFilter").textContent=descriptor();
    const r=activeRule(), total=sum(cols().map(t=>counts[t]));
    const foot = (usesLegacy ? keyset.filter(k=>legacy.includes(k)).slice(0,3) : ["proj","md"]).map(key=>{
      let phrase;
      const n=result(key,"avg");
      if (state.metric==="auc" || state.metric==="fpr95") phrase=`平均 ${pct(n)}`;
      else {
        const hits=sum(cols().map(t=>methods[key].tests[t][r]));
        const mean=average(cols().map(t=>stat(key,t,"rate",r)));
        phrase=`等权 ${pct(mean)}，合并 ${fmt(hits)}/${fmt(total)}（${ratio(hits,total)}）`;
      }
      return `<span><b>${nameOf(key)}</b>　${escapeText(phrase)}</span>`;
    });
    $("liveSummary").innerHTML=foot.join("");
  }
  function renderTable() {
    const metric=state.metric;
    press("metrics","metric",metric);
    press("sources","source",state.source);
    $("roc").value=["rate","hits","auc"].includes(metric) ? "" : metric;
    $("roc").closest("label").classList.toggle("chosen",!!$("roc").value);
    $("rule").value=state.rule;
    $("rule").disabled=!fixed();
    $("rule").parentElement.hidden=!fixed();
    $("scope").value=state.scope;
    if (state.attack!=="avg" && !cols().includes(state.attack)) state.attack="avg";
    $("chooseAttack").innerHTML=options(["avg",...cols()],t=>colName(t,false));
    $("chooseAttack").value=state.attack;
    $("heat").innerHTML=matrix(false);
    $("smallMatrix").innerHTML=matrix(true);
    tableNotes();
  }
  function restoreOrder() {
    state.sort="";
    state.direction=0;
  }
  function change(patch) {
    Object.assign(state,patch);
    restoreOrder();
    renderTable();
  }
  function sortBy(col,box) {
    const sign=col==="fpr" || state.metric==="fpr95" ? 1 : -1;
    if (col==="clear" || (col===state.sort && state.direction===-sign)) restoreOrder();
    else {
      state.direction=state.sort===col ? -sign : sign;
      state.sort=col;
    }
    renderTable();
    box.querySelector(`[data-sort="${col==="clear"?"avg":col}"]`)?.focus({preventScroll:true});
  }
  // Export unrounded measurements as numeric columns. A slash in a count can be read as a date by Excel.
  function exportView() {
    const tags=cols(), asCounts=state.metric==="hits", showFp=hasFpr();
    const unit=asCounts ? "次" : "%";
    const head=["攻击来源","目标分类器","指标","判定方式","检测方法",
      ...tags.map(t=>`${condition(t)}（${unit}，n=${counts[t]}）`),
      asCounts?`检出合计（次，n=${sum(tags.map(t=>counts[t]))}）`:"等权平均（%）"];
    if (showFp) head.push(`普通图误报（${unit}，n=${counts.normal}）`,"分数阈值");
    const number=(k,c)=>asCounts ? result(k,c) : result(k,c).toFixed(6);
    const rows=orderKeys().map(k=>{
      const rule=showFp ? ruleNames[activeRule()] : state.metric==="auc" ? "无需阈值" : "逐攻击经验 ROC";
      const cells=[sourceNames[state.source],"ResNet18",metricNames[state.metric],rule,methods[k].name,
        ...tags.map(t=>number(k,t)), number(k,"avg")];
      if (showFp) cells.push(number(k,"fpr"), methods[k].cut[activeRule()]);
      return cells;
    });
    downloadCSV(head,rows,`MSTAR071_${state.source}_${state.metric}_${showFp?activeRule():"roc"}_${state.scope}.csv`);
  }
  function downloadCSV(head,rows,filename) {
    const quote=s=>`"${String(s).replaceAll('"','""')}"`;
    const text=[head,...rows].map(row=>row.map(quote).join(",")).join("\r\n")+"\r\n";
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob(["\ufeff",text],{type:"text/csv;charset=utf-8"}));
    link.download=filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),3000);
  }

  const statBlock=(name,value,note="")=>`<div><small>${name}</small><strong>${escapeText(value)}</strong><span>${note}</span></div>`;
  function simpleTable(head,rows) {
    const body=rows.map(({cells,cls=""})=>`<tr class="${cls}"><th scope="row">${cells[0]}</th>`+
      cells.slice(1).map(x=>`<td>${x}</td>`).join("")+"</tr>").join("");
    return "<thead><tr>"+head.map(h=>`<th scope="col">${h}</th>`).join("")+"</tr></thead><tbody>"+body+"</tbody>";
  }
  function caseDetail(key,tag) {
    const info=methods[key], r=info.tests[tag], n=counts[tag];
    const mode=activeRule(), fp=info.controls.normal[mode], k=r[mode];
    const is95=state.metric==="fpr95";
    const [old,added]=r.start[mode];
    let content="";
    if (is95) {
      content+=`<div class="dialogGrid">${statBlock("误报率",ratio(r.fp95,counts.normal),`${r.fp95}/${counts.normal} 张`)}
        ${statBlock("实际检出率",ratio(r.tp95,n),`${r.tp95}/${n} 张`)}
        ${statBlock("AUROC",pct(r.auc,4),"全部普通图")}</div>
        <p>将这一组分数按降序排列。为了检出至少 95%，需覆盖前 ${Math.ceil(.95*n)} 张及所有同分样本。边界值约为 <b>${cutoff(r.cut95)}</b>，按大于或等于此值统计。</p>
        <p class="fine">使用本组攻击样本事后计算。该边界只用于描述 ROC，不能当作预先校准的阈值。</p>`;
    } else {
      const au=statBlock("AUROC",pct(r.auc,4),"全部留出普通图");
      const tp=statBlock("检出率",ratio(k,n),`${k}/${n} 张`);
      const falsePos=statBlock("普通图误报率",ratio(fp,counts.normal),`${fp}/${counts.normal} 张`);
      content+=`<div class="dialogGrid">${state.metric==="auc" ? au+tp+falsePos : tp+falsePos+au}</div>`;
      if (state.metric==="auc") content+=`<p>AUROC 衡量分数的排序。下面的检出和误报另用${ruleNames[mode]}的阈值计算。</p>`;
      content+=`<p><b>${ruleNames[mode]}</b>。分数严格超过 ${cutoff(info.cut[mode])} 时报警。这组有 ${n} 次成功误判，来自 ${r.scenes} 个父场景，漏检 ${n-k} 次。</p>`;
      if (n-old>0) content+=`<p>攻击前已有 ${old} 张底图触发误报。其余 ${n-old} 张中，攻击后新增报警 <b>${added} 张（${ratio(added,n-old)}）</b>。原本报警的底图中，有 ${k-added} 张在攻击后仍报警。</p>`;
      else content+=`<p>本组 ${old} 张底图在没有受到攻击时已全部报警。</p>`;
      if (["equal","empirical1"].includes(mode)) content+=`<p class="fine">这里直接在评价集上匹配普通图误报数，属于事后对照。</p>`;
    }
    if (state.source!=="direct" && state.source!=="q8" && mode==="k" && !is95) {
      const [both,d,t]=data.pairs[key][state.source][tag.split("__")[1]];
      content+=`<p class="fine">同底图对照中有 ${both} 张直接版和迁移版都使目标模型判错。直接版检出 ${d} 张，迁移版检出 ${t} 张。</p>`;
    }
    if (state.source==="q8") content+=`<p class="fine">取整后仍能使 ResNet18 判错的输入才计入这一组。</p>`;
    return content;
  }
  function groupDetail(key) {
    const info=methods[key], tags=cols();
    const rule=activeRule();
    const mean=metric=>average(tags.map(t=>stat(key,t,metric,rule)));
    const total=sum(tags.map(t=>counts[t]));
    const hits=sum(tags.map(t=>info.tests[t][rule]));
    const fpr=info.controls.normal[rule];
    let report=`<div class="dialogGrid">${statBlock("平均 AUROC",pct(mean("auc")))}
      ${statBlock("平均检出率",pct(mean("rate")))}
      ${statBlock("合并检出率",ratio(hits,total),`${hits}/${total} 次`)}</div>`;
    report+=`<p>检出和误报按${ruleNames[rule]}统计，阈值为 ${cutoff(info.cut[rule])}。普通图误报 ${fpr}/${counts.normal}（${ratio(fpr,counts.normal)}）。</p>`;
    report+=`<p>等权平均给每种攻击条件相同的权重。合并计数会让样本量大的攻击占更高比例。这里共有 ${tags.length} 项，${fmt(total)} 次成功误判，同一底图可重复计入。</p>`;
    if (state.source==="direct") report+=`<p>只看与两个迁移来源共有的六项，平均检出率为 <b>${pct(average(tags.slice(0,6).map(t=>stat(key,t,"rate",rule))))}</b>。只看 CW 与 DeepFool，平均检出率为 <b>${pct(average(tags.slice(6).map(t=>stat(key,t,"rate",rule))))}</b>。</p>`;
    if (state.metric==="fpr95") report=`<p>达到至少 95% 检出时，各列最小误报率的等权平均为 <b>${pct(mean("fpr95"))}</b>。每一列独立选点。下方另列固定阈值下的效果。</p>`+report;
    return report;
  }
  function inspect(key,col) {
    const modal=$("inspect"), item=methods[key], mode=activeRule();
    const jump=key==="proj" ? "resampling" : key==="md" ? "md" : legacy.includes(key) ? "legacy" : "";
    let title=item.name, content="";
    $("dialogTag").textContent=sourceNames[state.source]+"　/　"+(col==="method" ? "方法说明" : colName(col,false));
    if (col==="method") {
      content=`<p>${methodsText[key]}</p>`+groupDetail(key);
      if (jump) content+=`<a href="#${jump}">查看完整流程 →</a>`;
    } else if (col==="avg") {
      content=groupDetail(key);
    } else if (col==="fpr") {
      content=`<p>${ruleNames[mode]}。判定阈值为 ${cutoff(item.cut[mode])}，分数越高越可疑。</p>`;
      const rows=data.controls.map(t=>{
        const c=item.controls[t][mode];
        return {cells:[controlNames[t],countPair(c,counts[t]),ratio(c,counts[t])]};
      });
      content+=`<div class="scrollbox"><table class="simple">${simpleTable(["普通输入","误报 / 样本","误报率"],rows)}</table></div>`;
      content+=`<p class="fine">误报率只取决于普通图、方法和阈值，与攻击来自哪种模型无关。自然错分与未见车分对都是子集，不能和其他行累加。</p>`;
    } else {
      content=caseDetail(key,col);
      content+=`<hr><p class="fine">${methodsText[key]}</p>`;
      if (jump) content+=`<a href="#${jump}">查看完整流程 →</a>`;
    }
    $("dialogBody").innerHTML=`<h3 id="inspectTitle">${title}</h3>`+content;
    modal.showModal();
    modal.scrollTop=0;
  }

  function mdDemo(choice) {
    const sample=data.mdExample;
    const bar=(id,label,d)=>`<div class="distanceLine ${choice===id?"active":""}"><span>${label}</span><div class="rail"><i style="width:${100*d/140}%"></i></div><b>${d.toFixed(4)}</b></div>`;
    const gap=sample.predDistance-sample.nearestDistance;
    const note=choice==="pred"
      ? `分类器选了 ${sample.predicted}。到这个中心的距离平方超过 ${methods.md.cut.k.toFixed(4)}，这张普通图被<b>误报</b>。`
      : `十个中心中，离它最近的是 ${sample.closest}。换中心后距离平方减少 ${gap.toFixed(4)}。是否报警要看这个版本自己的校准阈值。`;
    $("mdDemo").innerHTML=`<div class="distanceCaption">类中心<span>马氏距离平方</span></div>`+
      bar("pred",sample.predicted,sample.predDistance)+bar("near",sample.closest,sample.nearestDistance)+`<p>${note}</p>`;
  }
  function paintBlock() {
    const d=Number($("shift").value), a=12+d, b=8-d, c=6-d, e=14+d;
    const cell=(v,delta)=>`<span class="${delta>0?"up":delta===0?"same":"down"}">${v}</span>`;
    $("pixelGrid").innerHTML=`${cell(a,d)}${cell(b,-d)}<b>${a+b}</b>${cell(c,-d)}${cell(e,d)}<b>${c+e}</b><b>${a+c}</b><b>${b+e}</b><i></i>`;
    $("displacement").value=(d>0?"+":"")+d;
  }
  function sampleBody(i) {
    const {d,v,score,md,changes,prediction,truth}=data.sample.rows[Number(i)];
    const verdict=(value,limit)=>`<span class="flag ${value>limit?"on":""}">${value>limit?"报警":"未报警"} · 阈值 ${limit.toFixed(4)}</span>`;
    $("sampleBody").innerHTML=`<div class="labrow">
      <div><small>ResNet18 预测</small><strong>${prediction}</strong><span class="flag">${prediction===truth?"分类正确":"分类错误"} · 真实 ${truth}</span></div>
      <div><small>特征均方距离 D</small><strong>${d.toFixed(7)}</strong><span class="flag">待测图与采样均值</span></div>
      <div><small>特征方差 V</small><strong>${v.toFixed(7)}</strong><span class="flag">八份候选之间</span></div>
      <div><small>条件重采样</small><strong>${score.toFixed(5)}</strong>${verdict(score,methods.proj.cut.k)}</div>
      <div><small>预测类 MD</small><strong>${md.toFixed(4)}</strong>${verdict(md,methods.md.cut.k)}</div></div>
      <div class="caseExtra">${legacy.map(m=>{
        const score=data.sample.rows[Number(i)].historical[m];
        return `<div><small>${nameOf(m)}</small><strong>${score.toFixed(4)}</strong>${verdict(score,methods[m].cut.k)}</div>`;
      }).join("")}</div>
      <div class="calcline">八次采样中有 <b>${changes}</b> 次改变预测类别。D 约为校正后候选波动的 <b>${Math.exp(score).toFixed(2)} 倍</b>，取自然对数得到 ${score.toFixed(5)}。</div>`;
  }

  function showDraw(number) {
    const b=data.sample.block;
    const j=b.bins[number], width=b.width, p=b.prob;
    const lo=sum(p.slice(0,j)), hi=lo+p[j];
    const move=b.shift[number], tick=b.original+move;
    const plus=move>0 ? "加" : "减", minus=move>0 ? "减" : "加";
    $("probBars").innerHTML=p.map((v,k)=>`<span class="${k===j?"selected":""}" style="height:${(100*v/Math.max(...p)).toFixed(5)}%" title="${k} 号点 · ${pct(v*100,4)}"></span>`).join("");
    $("selectedProb").textContent=`抽中 ${j} 号 · ${pct(p[j]*100)}`;
    $("drawStep").innerHTML=`<p>从 0 号起累加概率。第 ${Number(number)+1} 次的随机数是 <b>${b.u[number].toFixed(4)}</b>。到 ${j-1} 号累计为 ${lo.toFixed(4)}，加上 ${j} 号后达到 ${hi.toFixed(4)}，因此抽中 <b>${j} 号</b>。</p>
      <p>把 ${j}/32 换算到 0 至 ${width} 的区间，得到 ${(j*width/32).toFixed(4).replace(/\.?0+$/,"")}，取最近整数为 <b>${tick}</b>。相对原位置 ${b.original}，左上和右下各${plus} ${Math.abs(move)}，另两个像素各${minus} ${Math.abs(move)}。</p>`;
  }
  function initDraws() {
    $("drawButtons").innerHTML=data.sample.block.bins.map((_,i)=>`<button data-draw="${i}" aria-pressed="${i===0}">${i+1}</button>`).join("");
    onGroup("drawButtons","draw",showDraw);
    showDraw(0);
  }

  function renderRecovery() {
    const show=pair=>pair?.[1] ? `${pair.join("/")} <span class="smallPct">${ratio(...pair)}</span>` : '<span class="muted">—</span>';
    const rows=Object.entries(data.recovery).filter(([key])=>key!=="normal").map(([t,r])=>({
      cells:[withSource(t), show(r.all), show(r.unchanged), show(r.none_correct), show(r.some_correct), countPair(r.correct,r.all[1])]
    }));
    $("recovery").innerHTML=simpleTable(["攻击条件","全部检出","八次都未改判<small>其中检出 / 组内数</small>",
      "八次都未分对<small>其中检出 / 组内数</small>","至少分对一次<small>其中检出 / 组内数</small>","平均得分判对<small>正确 / 全部</small>"],rows);
    const versions=["普通图","直接攻击","VGG19 迁移","ViT-Tiny 迁移"];
    const verdict=(v,k)=>`${v.toFixed(4)}（${v>methods[k].cut.k?"报警":"未报"}）`;
    $("historyPrint").innerHTML=simpleTable(["历史方法",...versions],legacy.map(m=>({
      cells:[nameOf(m),...data.sample.rows.map(r=>verdict(r.historical[m],m))]
    })));
    $("casePrint").innerHTML=simpleTable(["输入","预测","均方距离 D","方差 V","重采样","预测类 MD"],data.sample.rows.map((r,i)=>({
      cells:[versions[i],r.prediction,r.d.toFixed(7),r.v.toFixed(7),verdict(r.score,"proj"),verdict(r.md,"md")]
    })));
  }

  let controlMode="k", allControls=false;
  function renderControls() {
    const tags=data.controls;
    const rate=(m,t)=>ratio(methods[m].controls[t][controlMode],counts[t]);
    const rows=(allControls?visibleKeys("all",controlMode):[...visibleKeys("legacy",controlMode),...names.slice(1,6)]).map(m=>({
      cls:methodClass(m),cells:[nameOf(m),...tags.map(t=>{
        const n=methods[m].controls[t][controlMode], text=rate(m,t);
        return `<span title="${controlNames[t]} · ${n}/${counts[t]}">${text}</span>`;
      })]
    }));
    $("controls").innerHTML=simpleTable(["检测方法",...tags.map(t=>`${controlNames[t]}<small>n = ${counts[t]}</small>`)],rows);
    const message=controlMode==="source" ? sourceWarning : controlMode==="equal" ? "这是根据留出图事后选出的误报点，各方法在 472 张普通图中最多允许误报 23 张。" :
      `按本表阈值，CSRD、Top-1 方位子空间、加权版在 ${counts.normal} 张普通图上分别误报 ${data.legacy.full.map(m=>methods[m].controls.normal[controlMode]).join("、")} 张。`;
    $("controlNote").textContent=ruleNames[controlMode]+"。"+message;
    $("moreControls").textContent=allControls?"收起其余分数":`展开全部 ${visibleKeys("all",controlMode).length} 种分数`;
    $("moreControls").setAttribute("aria-expanded",String(allControls));
  }
  function renderPairs(key) {
    const rows=Object.entries(data.pairs[key]).map(([s,records])=>{
      const values=Object.values(records);
      const count=i=>sum(values.map(row=>row[i]));
      const rate=i=>pct(average(values.map(row=>100*row[i]/row[0])));
      return {cells:[sourceNames[s],fmt(count(0)),rate(1),rate(2),fmt(count(3)),fmt(count(4))]};
    });
    $("pairTable").innerHTML=simpleTable(["迁移来源","共同误判次数","直接检出率","迁移检出率","仅直接报警","仅迁移报警"],rows);
  }
  function renderAblation() {
    const labels={proj:"条件重采样",proj_raw:"只用均方距离 D",proj_uniform:"均匀重采样",proj_loss:"只用交叉熵",md:"预测类 MD"};
    const rows=Object.entries(labels).map(([m,label])=>{
      const avg=tags=>pct(average(tags.map(t=>stat(m,t,"equal"))));
      const fpr=t=>ratio(methods[m].controls[t].equal,counts[t]);
      return {cls:methodClass(m),cells:[label,avg(sets.direct),avg(sets.direct.slice(-2)),avg(sets.vgg19),avg(sets.vit_tiny_patch16),fpr("external"),fpr("noise_8")]};
    });
    $("ablation").innerHTML=simpleTable(["打分方式","直接八项","CW 与 DeepFool","VGG19 迁移","ViT-Tiny 迁移","未见车误报","均匀噪声误报"],rows);
  }
  function renderSeeds(key) {
    const rows=Object.entries(data.stability[key]).map(([t,hits])=>{
      const kind=controlNames[t] ? "误报" : "检出";
      const group=hits.map(k=>`${ratio(k,counts[t])} <span class="smallPct">${k}/${counts[t]}</span>`);
      return {cells:[withSource(t),kind,...group]};
    });
    $("seeds").innerHTML=simpleTable(["输入","统计项",...data.replicates.map((s,i)=>`第 ${i+1} 次 · ${s}`)],rows);
  }
  function renderQuantized(key) {
    const rows=Object.entries(data.storage[key]).map(([t,r])=>{
      const delta=r.quantized-r.raw;
      return {cells:[condition(t),countPair(r.retained,r.n),ratio(r.retained,r.n),pct(r.raw),pct(r.quantized),
        (delta>0?"+":"")+delta.toFixed(2)]};
    });
    $("quantized").innerHTML=simpleTable(["直接攻击","仍误判 / 原误判","保留比例","取整前检出","取整后检出","变化（百分点）"],rows);
  }

  function crossTable(mode) {
    const description={
      miss:"显示漏检数 / 成功误判数，越少越好。按 15° 普通图校准，目标误报率 5%。",
      rate:"显示固定阈值下的检出率，越高越好。按 15° 普通图校准，目标误报率 5%。",
      auc:"显示 AUROC，越高越好。普通组为 472 张留出图。"
    };
    $("crossNote").textContent=description[mode]+"三组都以 ResNet18 为目标，来源不同，纳入的底图也可能不同。";
    const pair=[$("crossA").value,$("crossB").value];
    $("crossLegend").innerHTML=pair.map((m,i)=>`<span class="${i?"bMark":"aMark"}">${i?"下排":"上排"} · ${nameOf(m)}</span>`).join("");
    const exampleTags=sources.map(s=>sets[s][1]);
    $("crossExample").textContent="以 PGD 4/255 为例，依次看直接攻击、VGG19 迁移和 ViT-Tiny 迁移。"+pair.map(m=>{
      const text=exampleTags.map(t=>{
        const row=methods[m].tests[t];
        return mode==="miss"?countPair(counts[t]-row.k,counts[t]):mode==="rate"?ratio(row.k,counts[t]):pct(row.auc);
      });
      const field=mode==="miss"?"漏检":mode==="rate"?"检出率为":"的 AUROC 为";
      return nameOf(m)+" "+field+" "+text.join("、")+"。";
    }).join("");
    const main=`<tr><th scope="col" rowspan="2">攻击条件</th>${sources.map(s=>`<th scope="colgroup" colspan="2">${sourceNames[s]}</th>`).join("")}</tr>`;
    const sub=sources.map(()=>pair.map(m=>`<th scope="col">${nameOf(m)}</th>`).join("")).join("");
    const compact=[];
    const rows=sets.direct.slice(0,6).map((tag,i)=>{
      const small=[condition(tag,true)];
      const cells=sources.map(src=>{
        const t=sets[src][i], items=[];
        const result=pair.map((key,position)=>{
          const v=methods[key].tests[t], n=counts[t];
          const shown=mode==="miss" ? countPair(n-v.k,n) : mode==="rate" ? ratio(v.k,n) : pct(v.auc);
          const detail=`${sourceNames[src]}，${condition(tag)}，${nameOf(key)}。检出 ${v.k}/${n}，AUROC ${pct(v.auc,4)}`;
          items.push(`<span class="${position?"md":"proj"}"><span class="sr">${nameOf(key)} </span>${escapeText(shown)}</span>`);
          return `<td title="${escapeText(detail)}">${escapeText(shown)}</td>`;
        });
        small.push(items.join(""));
        return result.join("");
      }).join("");
      compact.push({cells:small});
      return `<tr><th scope="row">${condition(tag)}</th>${cells}</tr>`;
    });
    $("crossTable").innerHTML=`<thead>${main}<tr>${sub}</tr></thead><tbody>${rows.join("")}</tbody>`;
    $("crossMobile").innerHTML=simpleTable(["攻击条件","直接攻击","VGG19","ViT-Tiny"],compact);
  }
  function initSelect(id,keys,render) {
    const select=$(id);
    select.innerHTML=options(keys,nameOf);
    select.onchange=()=>render(select.value);
    render(select.value);
  }
  function guide() {
    const items=names.slice(1,11);
    $("methodGuide").innerHTML=items.map(k=>`<div><h4>${methods[k].name}</h4><p>${methodsText[k]}</p></div>`).join("");
  }
  function bind() {
    onGroup("sources","source",source=>{
      const tag=state.attack.split("__").pop();
      change({source,attack:sets[source].find(t=>t.split("__").pop()===tag)||"avg"});
    });
    onGroup("metrics","metric",metric=>change({metric}));
    $("roc").onchange=e=>change({metric:e.target.value||"rate"});
    $("rule").onchange=e=>change({rule:e.target.value});
    $("scope").onchange=e=>change({scope:e.target.value});
    $("chooseAttack").onchange=e=>change({attack:e.target.value});
    for (const id of ["heat","smallMatrix"]) {
      $(id).addEventListener("click",event=>{
        const button=event.target.closest("button");
        if (!button) return;
        const {sort,method,col}=button.dataset;
        if (sort) sortBy(sort,$(id));
        if (method) inspect(method,col);
      });
    }
    $("saveView").onclick=exportView;
    $("saveHistory").onclick=exportHistory;
    $("closeDialog").onclick=()=>$("inspect").close();
    $("inspect").addEventListener("click",e=>{
      const modal=$("inspect");
      if (e.target.closest("a")) modal.close();
      if (e.target!==modal) return;
      const rect=modal.getBoundingClientRect();
      if (e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom) modal.close();
    });
    onGroup("mdToggle","center",mdDemo);
    let cross="miss";
    const first=$("crossA"),second=$("crossB");
    let previous=["proj","md"];
    for (const select of [first,second]) {
      select.innerHTML=options(ordered,nameOf);
      select.onchange=()=>{
        const other=select===first?second:first;
        if(other.value===select.value) other.value=previous[select===first?0:1];
        previous=[first.value,second.value];
        crossTable(cross);
      };
    }
    first.value="proj";
    second.value="md";
    onGroup("crossMode","cross",m=>{cross=m;crossTable(cross);});
    crossTable(cross);
    onGroup("historyMode","history",renderHistory);
    renderHistory("k");
    showCoverage();
    onGroup("sampleTabs","case",sampleBody);
    $("shift").oninput=paintBlock;
    $("pixelReset").onclick=()=>{$("shift").value=2;paintBlock();};
    onGroup("ctrlModes","mode",rule=>{controlMode=rule;renderControls();});
    $("moreControls").onclick=()=>{allControls=!allControls;renderControls();};
    initSelect("pairMethod",ordered,renderPairs);
    initSelect("seedMethod",Object.keys(data.stability),renderSeeds);
    initSelect("quantMethod",ordered,renderQuantized);
    $("printBtn").onclick=()=>window.print();
    // Expand explanations for print and restore the reader's selections afterwards.
    let closed=[],printing=false;
    window.addEventListener("beforeprint",()=>{
      if (printing) return;
      printing=true;
      closed=[...document.querySelectorAll("details:not([open])")];
      closed.forEach(el=>{el.open=true;});
    });
    window.addEventListener("afterprint",()=>{
      closed.forEach(el=>{el.open=false;});
      printing=false;
      closed=[];
    });
    const nav=[...document.querySelectorAll("nav a")];
    const sections=nav.map(a=>document.querySelector(a.hash));
    let frame=0;
    function highlight() {
      frame=0;
      const h=document.querySelector(".sitehead").getBoundingClientRect().height;
      let current=0;
      sections.forEach((el,i)=>{if (el.getBoundingClientRect().top<=h+85) current=i;});
      nav.forEach((link,i)=>{
        if (i===current) link.setAttribute("aria-current","location");
        else link.removeAttribute("aria-current");
      });
    }
    window.addEventListener("scroll",()=>{if(!frame)frame=requestAnimationFrame(highlight);},{passive:true});
    highlight();
  }
  overview();
  renderTable();
  mdDemo("pred");
  paintBlock();
  sampleBody(1);
  renderRecovery();
  renderControls();
  renderAblation();
  guide();
  bind();
  initDraws();
})();
