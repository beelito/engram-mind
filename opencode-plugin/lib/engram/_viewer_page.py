"""The viewer's page: one HTML file, no outside scripts, fonts or images."""

PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Engram viewer</title>
<style>
:root{
  --bg:#0b0f17;--panel:#111723;--panel2:#161e2d;--line:#222c3f;--text:#e6ebf5;--dim:#8d99b0;--faint:#5c6780;
  --acc:#5eead4;--acc2:#a78bfa;--hot:#fb923c;--pin:#facc15;--fade:#64748b;--bad:#f87171;
  --r:10px;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
button,input,select{font:inherit;color:inherit}
a{color:var(--acc)}
.app{display:grid;grid-template-columns:260px 1fr;grid-template-rows:56px 1fr;height:100vh}
header{grid-column:1/3;display:flex;align-items:center;gap:14px;padding:0 16px;
  border-bottom:1px solid var(--line);background:linear-gradient(90deg,#0f1522,#121a2b)}
.brand{display:flex;align-items:center;gap:10px;font-weight:650;letter-spacing:.3px}
.neuron{width:22px;height:22px;position:relative}
.neuron i{position:absolute;inset:7px;border-radius:50%;background:var(--acc);box-shadow:0 0 12px var(--acc)}
.neuron b{position:absolute;inset:0;border-radius:50%;border:2px solid var(--acc);opacity:0;animation:fire 2.4s infinite}
.neuron b:nth-child(2){animation-delay:1.2s}
@keyframes fire{0%{transform:scale(.4);opacity:.9}100%{transform:scale(1.5);opacity:0}}
.path{color:var(--dim);font-family:var(--mono);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:32vw}
.search{flex:1;display:flex;justify-content:flex-end}
.search input{width:min(420px,100%);background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:8px 12px;outline:none;transition:border-color .2s,box-shadow .2s}
.search input:focus{border-color:var(--acc);box-shadow:0 0 0 3px #5eead422}
.iconbtn{background:none;border:1px solid var(--line);border-radius:8px;padding:6px 10px;cursor:pointer;color:var(--dim)}
.iconbtn:hover{color:var(--text);border-color:var(--dim)}
#menu{display:none}
nav{border-right:1px solid var(--line);overflow:auto;padding:12px 10px 40px;background:var(--panel)}
nav h4{margin:16px 8px 6px;font-size:11px;text-transform:uppercase;letter-spacing:1px;color:var(--faint)}
.navi{display:flex;align-items:center;gap:8px;width:100%;text-align:left;background:none;border:0;border-radius:7px;padding:6px 8px;cursor:pointer;color:var(--dim)}
.navi:hover{background:var(--panel2);color:var(--text)}
.navi.on{background:#5eead41a;color:var(--acc)}
.navi .n{margin-left:auto;font-size:12px;color:var(--faint);font-variant-numeric:tabular-nums}
.navi .t{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.navi .heat{width:28px;height:4px;border-radius:2px;background:var(--line);overflow:hidden;flex:none}
.navi .heat span{display:block;height:100%;background:var(--hot)}
.filter{width:100%;margin:2px 0 6px;background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:5px 8px;font-size:12px;outline:none}
main{overflow:auto;padding:22px 26px 60px;position:relative}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px;cursor:default;
  opacity:0;transform:translateY(8px);animation:rise .5s forwards}
.card.click{cursor:pointer}.card.click:hover{border-color:var(--dim)}
.card .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}
.card .l{color:var(--dim);font-size:12px}
@keyframes rise{to{opacity:1;transform:none}}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.box{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px;min-width:0;
  opacity:0;animation:rise .6s .15s forwards}
.box h3{margin:0 0 10px;font-size:13px;color:var(--dim);font-weight:600}
.bars{display:flex;align-items:flex-end;gap:6px;height:130px}
.bars .b{flex:1;display:flex;flex-direction:column;align-items:center;gap:4px;height:100%;justify-content:flex-end}
.bars .b i{display:block;width:100%;border-radius:4px 4px 0 0;background:linear-gradient(180deg,var(--acc),#2dd4bf55);
  height:0;transition:height .9s cubic-bezier(.2,.8,.2,1)}
.bars .b small{font-size:10px;color:var(--faint)}
.hrow{display:grid;grid-template-columns:110px 1fr 54px;align-items:center;gap:8px;margin:6px 0;font-size:13px}
.hrow .track{height:8px;background:var(--panel2);border-radius:4px;overflow:hidden}
.hrow .track span{display:block;height:100%;width:0;border-radius:4px;transition:width .9s cubic-bezier(.2,.8,.2,1)}
.hrow .num{text-align:right;color:var(--dim);font-variant-numeric:tabular-nums}
svg.map{width:100%;height:340px;display:block}
.map circle{cursor:pointer;transition:opacity .2s}
.map circle:hover{stroke:#fff;stroke-width:1.5}
.drift{animation:drift 9s ease-in-out infinite alternate}
@keyframes drift{from{transform:translate(0,0)}to{transform:translate(var(--dx),var(--dy))}}
.tip{position:fixed;pointer-events:none;background:#000c;border:1px solid var(--line);border-radius:6px;padding:6px 9px;font-size:12px;display:none;z-index:9;max-width:280px}
.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:12px}
.chip{display:inline-flex;align-items:center;gap:6px;background:var(--panel2);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px}
.chip button{background:none;border:0;color:var(--dim);cursor:pointer;padding:0}
.toolbar .sp{flex:1}
select{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
table{width:100%;border-collapse:collapse}
th{font-size:11px;text-transform:uppercase;letter-spacing:.8px;color:var(--faint);text-align:left;font-weight:600;padding:6px 8px;border-bottom:1px solid var(--line);position:sticky;top:-22px;background:var(--bg)}
td{padding:9px 8px;border-bottom:1px solid #1a2233;vertical-align:top}
tr.row{cursor:pointer;animation:fadein .35s both}
tr.row:hover td{background:#141c2b}
tr.row.sel td{background:#5eead40f}
@keyframes fadein{from{opacity:0;transform:translateX(-4px)}to{opacity:1;transform:none}}
.s{width:70px}
.sbar{height:6px;border-radius:3px;background:var(--panel2);overflow:hidden;margin-top:6px}
.sbar span{display:block;height:100%;border-radius:3px}
.kind{font-size:11px;border-radius:5px;padding:1px 7px;white-space:nowrap;border:1px solid}
.txt{max-width:0;width:100%}
.txt div{overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.where{color:var(--faint);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:220px}
.badge{font-size:11px;color:var(--pin)}
.out{color:var(--faint);text-decoration:line-through}
.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin-top:16px;color:var(--dim)}
.empty{color:var(--dim);padding:30px;text-align:center}
aside{position:fixed;top:56px;right:0;bottom:0;width:min(480px,100vw);background:var(--panel);border-left:1px solid var(--line);
  transform:translateX(105%);transition:transform .35s cubic-bezier(.2,.8,.2,1);overflow:auto;padding:20px 22px 60px;z-index:5;box-shadow:-20px 0 40px #0008}
aside.open{transform:none}
aside .close{position:absolute;top:12px;right:14px}
.ring{display:flex;align-items:center;gap:14px;margin:14px 0}
.ring svg{width:74px;height:74px;transform:rotate(-90deg)}
.ring circle{fill:none;stroke-width:7}
.ring .fg{stroke-linecap:round;transition:stroke-dashoffset 1.1s cubic-bezier(.2,.8,.2,1)}
.fate{font-size:13px}
.body{white-space:pre-wrap;background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:12px;margin:8px 0;font-size:14px}
dl{display:grid;grid-template-columns:110px 1fr;gap:6px 10px;margin:12px 0;font-size:13px}
dt{color:var(--faint)}dd{margin:0;word-break:break-word}
.tl{border-left:2px solid var(--line);margin:8px 0 0 6px;padding-left:14px}
.tl div{position:relative;margin:0 0 10px;font-size:12px;color:var(--dim)}
.tl div:before{content:"";position:absolute;left:-20px;top:4px;width:10px;height:10px;border-radius:50%;background:var(--acc2)}
.rel{display:block;width:100%;text-align:left;background:var(--panel2);border:1px solid var(--line);border-radius:7px;padding:8px 10px;margin:6px 0;cursor:pointer;font-size:13px}
.rel:hover{border-color:var(--acc)}
.loading{position:absolute;top:0;left:0;height:2px;background:linear-gradient(90deg,var(--acc),var(--acc2));width:0;transition:width .3s}
@media (max-width:820px){
  .app{grid-template-columns:1fr}
  nav{position:fixed;top:56px;left:0;bottom:0;width:270px;z-index:6;transform:translateX(-105%);transition:transform .3s}
  nav.open{transform:none}
  #menu{display:inline-block}
  .path{display:none}
  .grid2{grid-template-columns:1fr}
  .where{display:none}
  main{padding:16px 12px 60px}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.card,.box{opacity:1;transform:none}}
</style>
</head>
<body>
<div class="app">
  <header>
    <button class="iconbtn" id="menu" aria-label="Menu">☰</button>
    <div class="brand"><div class="neuron"><b></b><b></b><i></i></div>engram</div>
    <div class="path" id="path"></div>
    <div class="search"><input id="q" placeholder="Search notes (as recall would)…" autocomplete="off"></div>
    <button class="iconbtn" id="reload" title="Reload">↻</button>
  </header>
  <nav id="nav"></nav>
  <main id="main"><div class="loading" id="bar"></div></main>
</div>
<aside id="note"></aside>
<div class="tip" id="tip"></div>
<script>
"use strict";
const $=s=>document.querySelector(s);
const KC={rule:"#f472b6",preference:"#c084fc",decision:"#60a5fa",task:"#fbbf24",event:"#34d399",person:"#fb7185",fact:"#94a3b8",session:"#22d3ee"};
const kc=k=>KC[k]||"#a3a3a3";
const st={view:"overview",filters:{},sort:"",page:0,q:""};
let S=null,G=[],T=null,sel=null;
function el(tag,attrs,...kids){const e=document.createElement(tag);
  for(const[k,v]of Object.entries(attrs||{})){if(v==null||v===false)continue;if(k==="class")e.className=v;else if(k==="style")e.style.cssText=v;
    else if(k.startsWith("on"))e.addEventListener(k.slice(2),v);else e.setAttribute(k,v)}
  for(const c of kids.flat()){if(c==null)continue;e.append(c.nodeType?c:document.createTextNode(String(c)))}return e}
async function api(p){const b=$("#bar");b.style.width="60%";
  try{const r=await fetch(p);const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
  finally{b.style.width="100%";setTimeout(()=>b.style.width="0",250)}}
const fmt=n=>n>=1e6?(n/1e6).toFixed(1)+"M":n>=1e4?(n/1e3).toFixed(1)+"k":n.toLocaleString();
const bytes=n=>n>=1e9?(n/1e9).toFixed(2)+" GB":n>=1e6?(n/1e6).toFixed(1)+" MB":(n/1e3).toFixed(0)+" kB";
function scol(s){return s<0.05?"var(--bad)":s<0.25?"var(--fade)":s>1?"var(--hot)":"var(--acc)"}
function countUp(node,to){const t0=performance.now(),d=700;
  const f=t=>{const p=Math.min(1,(t-t0)/d),e=1-Math.pow(1-p,3);node.textContent=fmt(Math.round(to*e));if(p<1)requestAnimationFrame(f)};
  requestAnimationFrame(f)}
function navItem(label,n,on,click,extra){return el("button",{class:"navi"+(on?" on":""),onclick:click},
  extra||null,el("span",{class:"t",title:label},label),n!=null?el("span",{class:"n"},fmt(n)):null)}

function drawNav(){const nav=$("#nav");nav.replaceChildren();
  const f=st.filters,plain=!Object.keys(f).length&&!st.q;
  nav.append(el("h4",{},"Memory"),
    navItem("Overview",null,st.view==="overview",()=>go("overview")),
    navItem("All notes",S.notes,st.view==="notes"&&plain&&!f.view,()=>go("notes",{})),
    navItem("Pinned",S.pinned,f.view==="pinned",()=>go("notes",{view:"pinned"})),
    navItem("Fading",S.fading,f.view==="fading",()=>go("notes",{view:"fading"})),
    navItem("Sleep would forget",S.faint,f.view==="faint",()=>go("notes",{view:"faint"})));
  nav.append(el("h4",{},"Kinds"));
  for(const[k,n]of Object.entries(S.kinds))nav.append(navItem(k,n,f.kind===k,()=>go("notes",{kind:k}),
    el("i",{style:`width:8px;height:8px;border-radius:50%;background:${kc(k)};flex:none`})));
  if(T&&T.count){nav.append(el("h4",{},`Topics (${T.count})`));
    const tf=el("input",{class:"filter",placeholder:"Filter topics"});nav.append(tf);
    const box=el("div");nav.append(box);
    const max=Math.max(1e-9,...T.topics.map(t=>Math.max(0,...Object.values(t.heat))));
    const draw=()=>{box.replaceChildren();const w=tf.value.toLowerCase();
      const list=[...T.topics].sort((a,b)=>hot(b)-hot(a)||b.size-a.size).filter(t=>!w||t.name.includes(w));
      for(const t of list.slice(0,200))box.append(navItem(t.name||("topic "+t.id),t.size,String(f.topic)===String(t.id),
        ()=>go("notes",{topic:t.id,label:t.name}),
        el("span",{class:"heat",title:"heat"},el("span",{style:`width:${100*hot(t)/max}%`}))))};
    tf.oninput=draw;draw()}
  if(G.length){nav.append(el("h4",{},`Files and subjects (${G.length})`));
    const gf=el("input",{class:"filter",placeholder:"Filter"});nav.append(gf);
    const box=el("div");nav.append(box);
    const draw=()=>{box.replaceChildren();const w=gf.value.toLowerCase();
      for(const g of G.filter(g=>!w||g.name.toLowerCase().includes(w)).slice(0,300))
        box.append(navItem(g.name,g.count,f.group===g.name,()=>go("notes",{group:g.name})))};
    gf.oninput=draw;draw()}}
const hot=t=>Math.max(0,...Object.values(t.heat));

function go(view,filters){st.view=view;if(filters){st.filters=filters;st.page=0}
  if(view==="overview"){st.filters={};st.q="";$("#q").value=""}
  $("#nav").classList.remove("open");drawNav();render()}

async function render(){const m=$("#main");const bar=$("#bar");m.replaceChildren(bar);
  if(st.view==="overview")return overview(m);return notes(m)}

function overview(m){
  const cards=el("div",{class:"cards"});
  const add=(v,l,click,d)=>{const c=el("div",{class:"card"+(click?" click":""),style:`animation-delay:${d}s`,onclick:click||null},
    el("div",{class:"v"},"0"),el("div",{class:"l"},l));cards.append(c);if(typeof v==="number")countUp(c.firstChild,v);else c.firstChild.textContent=v};
  add(S.notes,"notes",()=>go("notes",{}),0);
  add(S.pinned,"pinned",()=>go("notes",{view:"pinned"}),.05);
  add(S.fading,"fading",()=>go("notes",{view:"fading"}),.1);
  add(S.faint,"sleep would forget",()=>go("notes",{view:"faint"}),.15);
  add(T&&T.count?T.count:0,"topics",null,.2);
  add(bytes(Object.values(S.files).reduce((a,b)=>a+b,0)),"on disk",null,.25);
  m.append(cards);
  const g=el("div",{class:"grid2"});m.append(g);
  // strength spread
  const sb=el("div",{class:"box"},el("h3",{},"How strong the notes are (0 to 1, more is stronger)"));
  const bars=el("div",{class:"bars"});const mx=Math.max(1,...S.strength);
  S.strength.forEach((n,i)=>{const i_=el("i",{title:`${fmt(n)} notes`});bars.append(el("div",{class:"b"},i_,el("small",{},i===9?"0.9+":(i/10).toFixed(1))));
    setTimeout(()=>i_.style.height=(100*n/mx)+"%",80+i*40)});
  sb.append(bars);g.append(sb);
  // kinds
  const kb=el("div",{class:"box"},el("h3",{},"Kinds"));const km=Math.max(1,...Object.values(S.kinds));
  for(const[k,n]of Object.entries(S.kinds)){const s=el("span",{style:`background:${kc(k)}`});
    kb.append(el("div",{class:"hrow",style:"cursor:pointer",onclick:()=>go("notes",{kind:k})},el("span",{},k),el("div",{class:"track"},s),el("span",{class:"num"},fmt(n))));
    setTimeout(()=>s.style.width=(100*n/km)+"%",120)}
  const sm=Object.entries(S.status);if(sm.length>1){kb.append(el("h3",{style:"margin-top:14px"},"Status"));
    const mm=Math.max(...sm.map(x=>x[1]));for(const[k,n]of sm){const s=el("span",{style:"background:var(--acc2)"});
      kb.append(el("div",{class:"hrow",style:"cursor:pointer",onclick:()=>go("notes",{status:k})},el("span",{},k),el("div",{class:"track"},s),el("span",{class:"num"},fmt(n))));
      setTimeout(()=>s.style.width=(100*n/mm)+"%",160)}}
  g.append(kb);
  // topic map
  const tb=el("div",{class:"box",style:"grid-column:1/-1"});
  if(T&&T.count){tb.append(el("h3",{},"Topic map: notes that mean alike sit close; size is how many notes, colour is how hot"));
    const places=T.places;let place="";
    if(places.length){const sel_=el("select",{},el("option",{value:""},"heat: all projects"),...places.map(p=>el("option",{value:p},"heat: "+(p==="*"?"no project":p))));
      sel_.onchange=()=>{place=sel_.value;paint()};tb.append(el("div",{style:"margin:-4px 0 8px"},sel_))}
    const NS="http://www.w3.org/2000/svg";const svg=document.createElementNS(NS,"svg");svg.setAttribute("class","map");
    svg.setAttribute("viewBox","0 0 1000 340");tb.append(svg);
    const maxs=Math.max(...T.topics.map(t=>t.size));const tip=$("#tip");
    const heatOf=t=>place?(t.heat[place]||0):hot(t);
    const paint=()=>{svg.replaceChildren();const mh=Math.max(1e-9,...T.topics.map(heatOf));
      T.topics.forEach((t,i)=>{const c=document.createElementNS(NS,"circle");
        const r=4+22*Math.sqrt(t.size/maxs),h=heatOf(t)/mh;
        c.setAttribute("cx",30+t.x*940);c.setAttribute("cy",20+t.y*300);c.setAttribute("r",0);
        c.setAttribute("fill",h>0.02?`rgba(251,146,60,${0.25+0.7*h})`:"rgba(94,234,212,0.28)");
        c.setAttribute("stroke",h>0.02?"#fb923c":"#5eead4");c.setAttribute("stroke-opacity",".6");
        c.setAttribute("class","drift");c.style.setProperty("--dx",((i*37)%7-3)+"px");c.style.setProperty("--dy",((i*53)%7-3)+"px");
        c.style.animationDelay=(-(i%9))+"s";
        c.onmousemove=e=>{tip.style.display="block";tip.style.left=(e.clientX+12)+"px";tip.style.top=(e.clientY+12)+"px";
          tip.textContent=`${t.name||"topic "+t.id}: ${fmt(t.size)} notes`+(heatOf(t)?`, heat ${heatOf(t).toFixed(2)}`:"")};
        c.onmouseleave=()=>tip.style.display="none";
        c.onclick=()=>{tip.style.display="none";go("notes",{topic:t.id,label:t.name})};
        svg.append(c);setTimeout(()=>c.setAttribute("r",r),40+Math.min(i,400)*3)})};
    paint()}
  else tb.append(el("h3",{},"Topics"),el("div",{class:"empty"},(T&&T.why)||"No topics."));
  g.append(tb);
  // biggest files
  if(G.length){const fb=el("div",{class:"box",style:"grid-column:1/-1"},el("h3",{},"Biggest files and subjects"));
    const gm=G[0].count;for(const x of G.slice(0,10)){const s=el("span",{style:"background:var(--acc2)"});
      fb.append(el("div",{class:"hrow",style:"cursor:pointer;grid-template-columns:200px 1fr 54px",onclick:()=>go("notes",{group:x.name})},
        el("span",{class:"t",style:"overflow:hidden;text-overflow:ellipsis;white-space:nowrap"},x.name),el("div",{class:"track"},s),el("span",{class:"num"},fmt(x.count))));
      setTimeout(()=>s.style.width=(100*x.count/gm)+"%",200)}g.append(fb)}
}

async function notes(m){
  const f=st.filters,p=new URLSearchParams();
  for(const k of["view","group","heading","topic","kind","status"])if(f[k]!=null)p.set(k,f[k]);
  if(st.q)p.set("q",st.q);if(st.sort)p.set("sort",st.sort);p.set("page",st.page);
  const tb=el("div",{class:"toolbar"});m.append(tb);
  const labels={view:{pinned:"pinned",fading:"fading",faint:"sleep would forget"}};
  for(const[k,v]of Object.entries(f)){if(k==="label")continue;
    const name=k==="topic"?"topic: "+(f.label||v):k==="view"?labels.view[v]:`${k}: ${v}`;
    tb.append(el("span",{class:"chip"},name,el("button",{title:"Remove",onclick:()=>{const n={...f};delete n[k];if(k==="topic")delete n.label;go("notes",n)}},"✕")))}
  if(st.q)tb.append(el("span",{class:"chip"},`search: ${st.q}`,el("button",{onclick:()=>{st.q="";$("#q").value="";go("notes",f)}},"✕")));
  tb.append(el("span",{class:"sp"}));
  const so=el("select",{},...[["","order: "+(st.q?"best match":"strongest")],["strength","strongest"],["weakest","weakest"],["newest","newest"],["oldest","oldest"]].map(([v,t])=>el("option",{value:v},t)));
  so.value=st.sort;so.onchange=()=>{st.sort=so.value;st.page=0;render()};tb.append(so);
  const r=await api("/api/notes?"+p);
  if(!r.rows.length){m.append(el("div",{class:"empty"},"No notes here."));return}
  tb.insertBefore(el("span",{style:"color:var(--dim);font-size:13px"},`${fmt(r.total)} notes`),tb.querySelector(".sp"));
  const t=el("table",{},el("thead",{},el("tr",{},el("th",{class:"s"},"strength"),el("th",{},"kind"),el("th",{},"note"),el("th",{class:"where"},"file › heading"))));
  const body=el("tbody");t.append(body);
  r.rows.forEach((n,i)=>{const s=el("span",{style:`width:0;background:${scol(n.strength)}`});
    const tr=el("tr",{class:"row"+(sel===n.id?" sel":""),style:`animation-delay:${Math.min(i,30)*12}ms`,onclick:()=>openNote(n.id,tr)},
      el("td",{class:"s"},el("div",{style:"font-variant-numeric:tabular-nums;font-size:12px;color:var(--dim)"},n.strength.toFixed(2)),el("div",{class:"sbar"},s)),
      el("td",{},el("span",{class:"kind",style:`color:${kc(n.kind)};border-color:${kc(n.kind)}55`},n.kind)),
      el("td",{class:"txt"},el("div",{class:n.status==="outdated"?"out":""},n.pinned?el("span",{class:"badge"},"● "):null,n.text),
        n.status!=="active"?el("small",{style:"color:var(--faint)"},n.status):null),
      el("td",{class:"where",title:n.group+(n.heading?" › "+n.heading:"")},n.group+(n.heading?" › "+n.heading:"")));
    body.append(tr);setTimeout(()=>s.style.width=Math.min(100,100*n.strength)+"%",60+Math.min(i,30)*12)});
  m.append(t);
  if(r.pages>1){const pg=el("div",{class:"pager"},
    el("button",{class:"iconbtn",disabled:r.page===0?"":null,onclick:()=>{st.page--;render()}},"‹"),`page ${r.page+1} of ${fmt(r.pages)}`,
    el("button",{class:"iconbtn",disabled:r.page+1>=r.pages?"":null,onclick:()=>{st.page++;render()}},"›"));
    if(r.page===0)pg.firstChild.disabled=true;if(r.page+1>=r.pages)pg.lastChild.disabled=true;m.append(pg)}}

async function openNote(id,tr){sel=id;document.querySelectorAll("tr.sel").forEach(x=>x.classList.remove("sel"));if(tr)tr.classList.add("sel");
  const a=$("#note");const n=await api("/api/note?id="+id);a.replaceChildren();
  a.append(el("button",{class:"iconbtn close",onclick:()=>{a.classList.remove("open");sel=null}},"✕"));
  a.append(el("div",{style:"display:flex;gap:8px;align-items:center;flex-wrap:wrap"},
    el("span",{class:"kind",style:`color:${kc(n.kind)};border-color:${kc(n.kind)}55`},n.kind),
    el("span",{style:"color:var(--faint);font-family:var(--mono);font-size:12px"},"#"+n.id),
    n.pinned?el("span",{class:"badge"},"● pinned"):null,n.status!=="active"?el("span",{class:"chip"},n.status):null));
  const C=2*Math.PI*30,sv=Math.min(1,n.strength);
  const NS="http://www.w3.org/2000/svg";const svg=document.createElementNS(NS,"svg");svg.setAttribute("viewBox","0 0 74 74");
  const bg=document.createElementNS(NS,"circle"),fg=document.createElementNS(NS,"circle");
  for(const c of[bg,fg]){c.setAttribute("cx",37);c.setAttribute("cy",37);c.setAttribute("r",30)}
  bg.setAttribute("stroke","#222c3f");fg.setAttribute("class","fg");fg.setAttribute("stroke",scol(n.strength));
  fg.setAttribute("stroke-dasharray",C);fg.setAttribute("stroke-dashoffset",C);svg.append(bg,fg);
  a.append(el("div",{class:"ring"},svg,el("div",{},el("div",{style:"font-size:22px;font-weight:650"},n.strength.toFixed(2)),
    el("div",{class:"fate",style:`color:${scol(n.strength)}`},n.fate))));
  requestAnimationFrame(()=>requestAnimationFrame(()=>fg.setAttribute("stroke-dashoffset",C*(1-sv))));
  a.append(el("div",{class:"body"},n.body));
  const dl=el("dl");const row=(k,v)=>{if(v!==""&&v!=null)dl.append(el("dt",{},k),el("dd",{},v))};
  const gb=el("a",{href:"#",onclick:e=>{e.preventDefault();go("notes",{group:n.group})}},n.group);
  row("file",gb);row("heading",n.heading);
  if(n.topic!=null)row("topic",el("a",{href:"#",onclick:e=>{e.preventDefault();go("notes",{topic:n.topic,label:n.topic_name})}},n.topic_name||("topic "+n.topic)));
  row("subject",n.subject);row("tags",n.tags.join(" "));row("source",n.source);
  row("said",`${n.said} time${n.said===1?"":"s"}`);row("recalled",`${n.recalled} time${n.recalled===1?"":"s"}`);
  row("written",n.created.replace("T"," ").replace("+00:00"," UTC"));row("changed",n.changed.replace("T"," ").replace("+00:00"," UTC"));
  row("last used",n.touched.replace("T"," ").replace("+00:00"," UTC"));
  a.append(dl);
  if(n.history.length>1){a.append(el("h3",{style:"font-size:13px;color:var(--dim)"},`Versions (${n.versions})`));
    const tl=el("div",{class:"tl"});for(const h of n.history)tl.append(el("div",{},`${h.at.slice(0,16).replace("T"," ")}  ·  ${h.version===1?"written":"changed "+Object.keys(h.changed||{}).join(", ")}`,
      h.before&&h.before.text?el("div",{style:"color:var(--faint);margin-top:2px"},"was: "+h.before.text.slice(0,200)):null));a.append(tl)}
  if(n.related.length){a.append(el("h3",{style:"font-size:13px;color:var(--dim)"},"Related"));
    for(const r of n.related)a.append(el("button",{class:"rel",onclick:()=>openNote(r.id)},
      el("span",{class:"kind",style:`color:${kc(r.kind)};border-color:${kc(r.kind)}55;margin-right:6px`},r.kind),r.text))}
  a.classList.add("open")}

let qt=null;$("#q").addEventListener("input",e=>{clearTimeout(qt);qt=setTimeout(()=>{st.q=e.target.value.trim();st.sort="";st.page=0;
  if(st.view==="overview"&&st.q){st.view="notes";st.filters={}}drawNav();render()},300)});
$("#menu").onclick=()=>$("#nav").classList.toggle("open");
$("#reload").onclick=()=>boot();
document.addEventListener("keydown",e=>{if(e.key==="Escape")$("#note").classList.remove("open");
  if(e.key==="/"&&document.activeElement!==$("#q")){e.preventDefault();$("#q").focus()}});
async function boot(){S=await api("/api/summary");$("#path").textContent=S.path||"(in memory)";$("#path").title=S.path||"";
  document.title=`Engram · ${fmt(S.notes)} notes`;
  [G,T]=await Promise.all([api("/api/groups"),api("/api/topics")]);drawNav();render()}
boot().catch(e=>{$("#main").append(el("div",{class:"empty"},"Could not read the store: "+e.message))});
</script>
</body>
</html>
"""
