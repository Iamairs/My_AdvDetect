"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  const name = ["AUROC", "TPR@5%", "固定 TPR", "固定 FPR", "未见车固定 FPR"];
  const color = ["#506c83", "#175cae", "#00766b", "#c24529", "#7d5097"];
  const pct = x => (100*x).toFixed(2) + "%";
  const options = (item, pairs) => {
    item.replaceChildren(...pairs.map(([key, value]) => new Option(value, key)));
  };
  const key = () => $("source").value+"/"+$("condition").value;
  const series = () => data.series[Number($("path").value)];
  const get = id => data.scores[id][key()];
  const reference = () => get(series().path[0].split("/")[0]+"/md_signed");
  const table = (names, body) => "<table><thead><tr>"+names.map(s=>"<th>"+s+"</th>").join("")+
    "</tr></thead><tbody>"+body+"</tbody></table>";
  function lineItems() {
    const methods = series();
    const m = Number($("at").value);
    const first = get(methods.path[0]), last = get(methods.path.at(-1)), value = get(methods.path[m]);
    const start = methods.kind === "static" ? "对照" : "位置";
    const delta = ((last[1]-first[1])*100).toFixed(2);
    const trend = methods.kind === "static" ? "横轴为独立对照，各列之间没有时间顺序。" :
      "首末 TPR@5% 变化 "+(Number(delta)>0 ? "+" : "")+delta+" 个百分点。";
    $("sample").textContent = value[6].toLocaleString("en-US")+" 张次，常规正常图 818 张，未见车 1,013 张。"+trend;
    $("at").setAttribute("aria-valuetext",methods.ticks[m]);
    $("details").innerHTML = "<b>"+start+"　"+methods.ticks[m]+"</b>　AUROC "+pct(value[0])+
      "　TPR@5% "+pct(value[1])+"　固定 TPR "+pct(value[2])+"　固定 FPR "+pct(value[3])+"。<br>"+
      "在测试 ROC 的 "+value[7]+" 张误报中，"+value[9]+" 张本来就被分错。只与 27 张自然错分比较，AUROC 为 "+
      pct(value[8])+"。";
    const entries = methods.path.map((k,i)=>[methods.ticks[i], get(k)]);
    entries.push(["单图马氏距离", reference()]);
    $("rows").innerHTML = table([start,...name,"固定线误报错分图"],entries.map(([text, values],i)=>
      "<tr"+(i===m?' class="current"':"")+"><td>"+text+"</td>"+
      values.slice(0,5).map(v=>"<td>"+pct(v)+"</td>").join("")+
      "<td>"+values[5]+"/27</td></tr>").join(""));
  }
  const legend = [1, 0, 3];
  $("legend").innerHTML = legend.map(k=>'<span style="color:'+color[k]+'"><i></i>'+name[k]+'</span>').join("")+
    '<span style="color:#00766b"><i style="border-top-style:dashed"></i>单图马氏距离 TPR@5%</span>';
  function plot() {
    const m = series(), point = Number($("at").value);
    const width = Math.max(265,$("chart").clientWidth || 860), small = width<580;
    const height = small ? 230 : 275, left = small ? 42 : 53, right = width-18;
    const side = m.kind === "static", pts = m.path.map(get), labels = m.ticks;
    const top = 18, bottom = height-34;
    const ys = x=>bottom-(bottom-top)*x;
    const xs = i=>left+(right-left)*(i+(side ? .5 : 0))/(pts.length-(side?0:1));
    const xcoord = line => Math.round(line*1000)/1000;
    const font = small ? 10 : 12;
    const text = (x,y,s,anchor="middle",t="#486273") => '<text x="'+x+'" y="'+y+'" font-size="'+font+
      '" text-anchor="'+anchor+'" fill="'+t+'">'+s+'</text>';
    const rule = (x,y,r,h,t,w=1,dash="") => '<line x1="'+x+'" y1="'+y+'" x2="'+r+'" y2="'+h+
      '" stroke="'+t+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
    const all = ['<svg viewBox="0 0 '+width+' '+height+'" role="img" aria-label="各步检测曲线，完整数据在下表">'];
    for(let i=0;i<=5;i++){
      const y=ys(i/5);
      all.push(rule(left,y,right,y,"#dbe7ed"),text(left-7,y+4,(i*20)+"%","end"));
    }
    const base = ys(reference()[1]);
    all.push(rule(left,base,right,base,"#00766b",1.6,"6,5"));
    all.push(rule(xs(point),top,xs(point),bottom,"#8ca5af",1.35,"3,3"));
    const freq = Math.ceil(pts.length*(small?34:25)/(right-left));
    const knots = legend.map((k, idx)=> {
      const coords = pts.map((v,j)=>[xcoord(xs(j)),xcoord(ys(v[k]))]);
      const out = [];
      if(!side){
        out.push('<polyline fill="none" stroke="'+color[k]+'" stroke-width="2.4" points="'+
          coords.map(v=>v.join(",")).join(" ")+'"/>');
      }
      coords.forEach(([x,y],j)=>{
        const item = '<title>'+labels[j]+' · '+name[k]+' '+pct(pts[j][k])+'</title>';
        if(side){
          const bw = (right-left)/pts.length*.18;
          out.push('<rect x="'+(x+(idx-1.48)*bw)+'" y="'+y+'" width="'+bw*.94+'" height="'+
              Math.max(0,bottom-y)+'" fill="'+color[k]+'" opacity="'+(j===point?1:.72)+'">'+item+'</rect>');
        } else {
          out.push('<circle cx="'+x+'" cy="'+y+'" r="'+(j===point?5.2:3.1)+'" fill="'+color[k]+
            '" stroke="white" stroke-width="1">'+item+'</circle>');
        }
      });
      return out.join("");
    });
    all.push(...knots);
    labels.forEach((s,i)=>{
      if (!side && i % freq && i!==labels.length-1) return;
      if (!side && i!==labels.length-1 && labels.length-i-1<freq) return;
      const label = side && width / labels.length < 100 ? String(i+1) : s;
      all.push(text(xs(i),height-10,label,"middle",i===point?"#006d64":"#486273"));
    });
    all.push("</svg>");
    $("chart").innerHTML = all.join("");
    $("chart").onclick = e=>{
      const x = (e.clientX-$("chart").getBoundingClientRect().left)*width/$("chart").clientWidth;
      let index = 0;
      pts.forEach((v,i)=>{if(Math.abs(xs(i)-x)<Math.abs(xs(index)-x)) index=i;});
      $("at").value = index;
      refresh();
    };
  }
  function refresh() {lineItems();plot();}
  function changePath() {
    const m = series();
    $("at").max = m.path.length-1;
    $("at").value = m.path.length-1;
    $("first").textContent = m.ticks[0];
    $("last").textContent = m.ticks.at(-1);
    refresh();
  }
  function changeSource() {
    const prev = $("condition").value;
    const keys = data.allowed[$("source").value];
    options($("condition"), keys.map(k=>[k,data.titles[k]]));
    if(keys.includes(prev)) $("condition").value=prev;
    refresh();
  }
  options($("source"),Object.entries(data.sources));
  options($("path"),data.series.map((v,i)=>[i,v.title]));
  $("source").onchange=changeSource;
  $("condition").onchange=refresh;
  $("path").onchange=changePath;
  $("at").oninput=refresh;
  changeSource();
  changePath();
  window.addEventListener("resize",plot);
})();
