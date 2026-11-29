"""The chat page: Common's conversational interface with artifact rendering, served at GET /.

It is a single self-contained document in the controls.py tradition: no build step, no
dependencies, nothing fetched from anywhere. The page talks only to this very server
(connect-src 'self'); model text is only ever set via textContent; and artifacts are
structured data rendered by dedicated, type-specific client code rather than arbitrary HTML
or JavaScript, so model-generated content cannot reach the host page, your files, or the internet.

__COMMON_CONFIG__ is replaced with a small JSON object when the page is served
({"model": ..., "artifacts": ...}) -- keep the placeholder intact.
"""
from __future__ import annotations

import json


def page(config: dict) -> str:
    """The page with its runtime config embedded. "</" is escaped for the script context."""
    return PAGE.replace("__COMMON_CONFIG__", json.dumps(config).replace("</", "<\\/"), 1)


# The four brand colours (paper, dim, blue, red) are Common's design language; chart series
# extend them with quiet neighbours rather than introducing a new palette.
PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="frame-src 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Common · chat</title>
<style>
:root{--paper:#EDE9E1;--ink:#26231F;--dim:#736F6A;--blue:#4C7A9C;--red:#C8442A;--panel:#F7F4EE;--line:#DCD6CA;--codebg:#E6E1D6;--hover:#00000008;--good:#3E7C4F;--shadow:0 14px 44px #00000014;color-scheme:light}
[data-theme=dark]{--paper:#1D1A17;--ink:#EDE9E1;--dim:#98938B;--blue:#92B4C8;--red:#D97056;--panel:#261F1B;--line:#3A332C;--codebg:#2E2924;--hover:#FFFFFF10;--good:#7CB98C;--shadow:0 14px 44px #00000066;color-scheme:dark}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--paper);color:var(--ink)}
button{font:inherit;color:inherit;background:none;border:0;cursor:pointer}input,textarea,select{font:inherit;color:inherit}
button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid var(--blue);outline-offset:2px;border-radius:4px}
#app{display:grid;grid-template-rows:auto 1fr;height:100%}
.topbar{display:flex;align-items:center;gap:12px;padding:10px 18px;border-bottom:1px solid var(--line)}
.brand{font-weight:800;letter-spacing:-.03em;font-size:17px;display:flex;align-items:center;gap:8px}
.brand svg{width:17px;height:17px}
.brand svg *{stroke:var(--ink);fill:var(--ink)}
.stateline{display:flex;align-items:center;gap:7px;color:var(--dim);font-size:12px;margin-left:2px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--dim)}.dot.up{background:var(--good)}.dot.down{background:var(--red)}.dot.wait{background:#D9A441}
.topsp{flex:1}
.pill{font-size:10.5px;color:var(--dim);border:1px solid var(--line);border-radius:999px;padding:2px 9px;white-space:nowrap}
.iconbtn{padding:6px;border-radius:8px;color:var(--dim);display:grid;place-items:center}
.iconbtn:hover{background:var(--hover);color:var(--ink)}
#cols{display:grid;grid-template-columns:230px 1fr;min-height:0}
#side{border-right:1px solid var(--line);overflow-y:auto;padding:10px;display:flex;flex-direction:column;gap:2px}
#side h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:4px 8px 8px;font-weight:600}
.conv{display:flex;align-items:center;gap:4px;padding:7px 9px;border-radius:9px;font-size:13px;cursor:pointer;color:var(--ink)}
.conv span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.conv:hover{background:var(--hover)}.conv.on{background:var(--hover);font-weight:600}
.conv .x{visibility:hidden;color:var(--dim);padding:2px 4px;border-radius:6px}.conv:hover .x{visibility:visible}.conv .x:hover{color:var(--red);background:var(--hover)}
#main{display:flex;flex-direction:column;min-width:0;min-height:0}
#scroll{flex:1;overflow-y:auto;padding:26px 20px 12px}
#thread{max-width:780px;margin:0 auto;display:flex;flex-direction:column;gap:18px}
.msg{max-width:86%}
.msg.user{align-self:flex-end;background:var(--panel);border:1px solid var(--line);border-radius:14px 14px 4px 14px;padding:9px 14px;white-space:pre-wrap;overflow-wrap:anywhere}
.msg.assistant{align-self:stretch;max-width:100%}
.msg .body{overflow-wrap:anywhere}
.msg .body p{margin:.1em 0 .65em}.msg .body p:last-child{margin-bottom:0}
.prose{white-space:normal}.prose code{background:var(--codebg);border-radius:5px;padding:1px 5px;font:12.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.prose pre{background:var(--codebg);border-radius:10px;padding:11px 13px;overflow-x:auto;margin:.5em 0;position:relative}
.prose pre code{background:none;padding:0;font-size:12.5px}
.prose a{color:var(--blue);text-underline-offset:2px}
.prose ul,.prose ol{margin:.2em 0 .7em;padding-left:22px}.prose li{margin:2px 0}
.prose h4,.prose h5,.prose h6{margin:.8em 0 .3em}
.prose .quote{border-left:3px solid var(--line);padding-left:11px;color:var(--dim);margin:.5em 0}
.prose hr{border:0;border-top:1px solid var(--line);margin:.7em 0}
.cursor{display:inline-block;width:8px;height:14px;background:var(--blue);border-radius:2px;vertical-align:-2px;animation:blink 1s steps(2) infinite}
@keyframes blink{50%{opacity:0}}
.meta{font-size:11px;color:var(--dim);margin-top:6px;display:flex;gap:10px;align-items:center}
.errcard{border:1px solid var(--red);border-radius:10px;padding:10px 13px;margin:.5em 0;font-size:13px}
.errcard b{color:var(--red)}.errcard ul{margin:6px 0 0;padding-left:18px}.errcard li{margin:2px 0}
.errcard details{margin-top:8px}.errcard summary{cursor:pointer;color:var(--dim);font-size:12px}
.errcard pre{background:var(--codebg);border-radius:8px;padding:9px;font-size:11.5px;overflow:auto;max-height:220px;margin-top:6px}
.empty{max-width:560px;margin:9vh auto 0;text-align:center;color:var(--dim)}
.empty .brand{justify-content:center;font-size:26px}.empty .brand svg{width:24px;height:24px}
.empty p{margin:12px 0 22px;font-size:13.5px;line-height:1.6}
.chips{display:grid;grid-template-columns:1fr 1fr;gap:9px;text-align:left}
.chip{border:1px solid var(--line);background:var(--panel);border-radius:12px;padding:11px 13px;font-size:12.5px;color:var(--ink);cursor:pointer}
.chip:hover{border-color:var(--blue)}.chip small{display:block;color:var(--dim);margin-top:3px;font-size:11px}
/* artifacts */
.art-card{border:1px solid var(--line);border-radius:14px;background:var(--panel);margin:.7em 0;box-shadow:var(--shadow);overflow:hidden}
.art-head{display:flex;align-items:center;gap:9px;padding:9px 13px;border-bottom:1px solid var(--line)}
.art-ico{width:26px;height:26px;border-radius:8px;display:grid;place-items:center;background:var(--codebg);flex:none}
.art-ico svg{width:15px;height:15px}
.art-title{font-weight:650;font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.art-tag{font-size:10px;color:var(--dim);border:1px solid var(--line);border-radius:6px;padding:1px 6px;flex:none}
.art-rev{font-size:10.5px;color:var(--dim);flex:none}
.art-acts{display:flex;gap:2px;margin-left:auto;flex:none}
.art-acts select{font-size:11px;background:none;border:1px solid var(--line);border-radius:6px;color:var(--dim);padding:1px 4px}
.art-body{padding:13px}
.art-desc{font-size:12px;color:var(--dim);margin:-4px 13px 10px}
.art-src{display:none;border-top:1px solid var(--line)}
.art-card.showsrc .art-src{display:block}
.art-src pre{margin:0;padding:12px;font-size:11.5px;max-height:340px;overflow:auto;background:var(--codebg);white-space:pre-wrap;overflow-wrap:anywhere}
.art-err-body{font-size:12.5px}
.newer{font-size:10.5px;color:var(--blue);flex:none}
/* typed renderers */
.tbl-tools{display:flex;gap:10px;align-items:center;margin-bottom:9px}
.tbl-tools input{flex:1;min-width:0;border:1px solid var(--line);border-radius:8px;padding:6px 10px;background:var(--paper)}
.tbl-count{font-size:11px;color:var(--dim);white-space:nowrap}
.tbl-wrap{overflow:auto;max-height:430px;border:1px solid var(--line);border-radius:10px}
table.dt{border-collapse:collapse;width:100%;font-size:12.5px}
table.dt th{position:sticky;top:0;background:var(--codebg);text-align:left;padding:7px 10px;font-weight:650;white-space:nowrap;user-select:none}
table.dt th.sortable{cursor:pointer}table.dt th.sortable:hover{color:var(--blue)}
table.dt th .dir{color:var(--blue);margin-left:4px}
table.dt td{padding:6px 10px;border-top:1px solid var(--line);overflow-wrap:anywhere}
table.dt tr:hover td{background:var(--hover)}
.tbl-pager{display:flex;gap:8px;justify-content:flex-end;align-items:center;margin-top:8px;font-size:11.5px;color:var(--dim)}
.tbl-pager button{border:1px solid var(--line);border-radius:7px;padding:3px 10px}.tbl-pager button:disabled{opacity:.4;cursor:default}
.chart{width:100%;overflow:hidden}
.chart svg{display:block;width:100%;height:auto}
.chart .axis text,.chart .lbl{fill:var(--dim);font-size:10.5px}
.chart .grid line{stroke:var(--line);stroke-width:1}
.chart .axl{stroke:var(--dim);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:11.5px;color:var(--dim);margin-top:8px}
.legend span{display:inline-flex;align-items:center;gap:6px;cursor:pointer;user-select:none}
.legend span.off{opacity:.45}
.legend i{width:10px;height:10px;border-radius:3px;display:inline-block}
.artip{position:fixed;z-index:60;pointer-events:none;background:var(--ink);color:var(--paper);padding:6px 9px;border-radius:7px;font-size:12px;line-height:1.35;box-shadow:var(--shadow);max-width:220px;opacity:0;transition:opacity .08s}
.artip .big{font-weight:700;font-size:13px}
.artip .sub{color:var(--dim);font-size:11px}
.artip.on{opacity:1}
.chart .hit{stroke:var(--ink);stroke-width:2;filter:brightness(1.1)}
.form{display:flex;flex-direction:column;gap:13px}
.fld label{display:block;font-size:12px;font-weight:600;margin-bottom:4px}
.fld .req{color:var(--red)}.fld .help{font-size:11px;color:var(--dim);margin-top:3px}
.fld input:not([type=checkbox]):not([type=radio]):not([type=range]),.fld textarea,.fld select{width:100%;border:1px solid var(--line);border-radius:8px;padding:7px 10px;background:var(--paper)}
.fld textarea{min-height:70px;resize:vertical}
.fld .bad{border-color:var(--red)}
.fld .msg{color:var(--red);font-size:11px;margin-top:3px}
.radios{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px}.radios label{font-weight:400;display:inline-flex;gap:6px;align-items:center}
.sliderline{display:flex;align-items:center;gap:10px}.sliderline input{flex:1;accent-color:var(--blue)}
.sliderline output{font-size:12px;min-width:44px;text-align:right;font-variant-numeric:tabular-nums}
.calc{display:flex;flex-direction:column;gap:14px}
.calc-outs{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:9px}
.stat{background:var(--codebg);border-radius:10px;padding:11px 13px}
.stat .v{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.2}
.stat .l{font-size:11px;color:var(--dim);margin-top:2px}
.stat .d{font-size:11px;margin-top:2px}.stat .d.up{color:var(--good)}.stat .d.down{color:var(--red)}
.btnrow{display:flex;gap:9px;margin-top:2px}
.actbtn{border:1px solid var(--line);border-radius:9px;padding:7px 15px;font-size:12.5px;font-weight:600;background:var(--paper)}
.actbtn:hover{border-color:var(--blue)}.actbtn.primary{background:var(--blue);border-color:var(--blue);color:#10161A}
.form-result{background:var(--codebg);border-radius:10px;padding:11px 13px;font-size:13px;white-space:pre-wrap}
.form-result dl{display:grid;grid-template-columns:auto 1fr;gap:3px 14px;margin:0}.form-result dt{color:var(--dim)}.form-result dd{margin:0;overflow-wrap:anywhere}
.dash{display:grid;gap:11px;grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}
.panel{border:1px solid var(--line);border-radius:11px;padding:11px 12px;background:var(--paper)}
.panel h5{margin:0 0 8px;font-size:11.5px;color:var(--dim);font-weight:600;text-transform:uppercase;letter-spacing:.05em}
.dgm-wrap{overflow:auto;max-height:470px}
.dgm text{fill:var(--ink);font-size:11.5px}
.dgm .nbox{fill:var(--paper);stroke:var(--dim)}
.dgm .edge{stroke:var(--dim);fill:none;stroke-width:1.3}
.dgm .elabel{fill:var(--dim);font-size:10px;paint-order:stroke;stroke:var(--panel);stroke-width:3}
.overlay{position:fixed;inset:0;background:#00000088;display:grid;place-items:center;z-index:50;padding:26px}
.overlay .art-card{width:min(1060px,96vw);max-height:92vh;display:flex;flex-direction:column;background:var(--paper)}
.overlay .art-body{overflow:auto}
/* composer */
#composer{border-top:1px solid var(--line);padding:12px 20px 14px}
#cwrap{max-width:780px;margin:0 auto}
#crow{display:flex;gap:9px;align-items:flex-end}
#input{flex:1;resize:none;border:1px solid var(--line);border-radius:13px;background:var(--panel);padding:10px 13px;max-height:180px;line-height:1.45}
#sendbtn{background:var(--blue);color:#10161A;font-weight:650;border-radius:11px;padding:9px 17px}
#sendbtn:disabled{opacity:.45;cursor:default}
#stopbtn{border:1px solid var(--red);color:var(--red);border-radius:11px;padding:9px 15px;display:none}
#hint{font-size:10.5px;color:var(--dim);margin-top:7px;display:flex;justify-content:space-between;gap:12px}
@media(max-width:880px){
 #cols{grid-template-columns:1fr}
 #side{display:none;position:fixed;z-index:40;inset:52px auto 0 0;width:min(280px,84vw);background:var(--paper);border-right:1px solid var(--line);box-shadow:var(--shadow)}
 #side.open{display:flex}
 .msg{max-width:97%}.chips{grid-template-columns:1fr}
}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div id="app">
<header class="topbar">
 <button class="iconbtn" id="menubtn" aria-label="Conversations" title="Conversations"><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M2 4h12M2 8h12M2 12h12"/></svg></button>
 <span class="brand"><svg aria-hidden="true" viewBox="0 0 21 21" fill="none"><line x1="9.01989" y1="3.56359" x2="4.17374" y2="17.2944" stroke-width="2" style="stroke:var(--ink);fill:none"/><circle cx="8.07704" cy="4.03846" r="4.03846" style="fill:var(--ink)"/><circle cx="16.9616" cy="11.3077" r="4.03846" style="fill:var(--ink)"/><circle cx="4.03846" cy="16.9615" r="4.03846" style="fill:var(--ink)"/></svg>COMMON.</span>
 <span class="stateline"><span class="dot" id="dot"></span><span id="statetext">checking…</span></span>
 <span class="topsp"></span>
 <span class="pill" id="modelpill"></span>
 <button class="iconbtn" id="themebtn" aria-label="Toggle theme" title="Toggle theme"><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="3.2"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1"/></svg></button>
 <button class="iconbtn" id="newbtn" aria-label="New chat" title="New chat"><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M8 3v10M3 8h10"/></svg></button>
</header>
<div id="cols">
 <aside id="side" aria-label="Conversations"><h2>Conversations</h2><div id="convlist"></div></aside>
 <main id="main">
  <div id="scroll"><div id="thread"></div></div>
  <div id="composer"><div id="cwrap">
   <div id="crow">
    <textarea id="input" rows="1" placeholder="Ask the network…" aria-label="Message"></textarea>
    <button id="sendbtn">Send</button>
    <button id="stopbtn">Stop</button>
   </div>
   <div id="hint"><span id="hintleft">Enter sends · Shift+Enter for a new line</span><span id="hintright"></span></div>
  </div></div>
 </main>
</div>
</div>
<script>window.COMMON_CONFIG=__COMMON_CONFIG__;</script>
<script>
"use strict";
/* ---------- tiny helpers: everything from the model is set via textContent, never innerHTML ---------- */
const CONFIG=window.COMMON_CONFIG||{};   // injected by serve.py (model name, artifacts on/off)
const SVGNS="http://www.w3.org/2000/svg";
const $=s=>document.querySelector(s);
function el(tag,attrs){const n=document.createElement(tag);if(attrs)for(const k in attrs){if(k==="text")n.textContent=attrs[k];else if(k==="class")n.className=attrs[k];else if(k==="style"){for(const p in attrs.style)n.style[p]=attrs[p];}else if(k.startsWith("on"))n.addEventListener(k.slice(2),attrs[k]);else n.setAttribute(k,attrs[k]);}for(let i=2;i<arguments.length;i++){const c=arguments[i];if(c==null)continue;n.append(c.nodeType?c:document.createTextNode(String(c)));}return n;}
function sv(tag,attrs){const n=document.createElementNS(SVGNS,tag);if(attrs)for(const k in attrs)n.setAttribute(k,attrs[k]);for(let i=2;i<arguments.length;i++){const c=arguments[i];if(c==null)continue;n.append(c.nodeType?c:document.createTextNode(String(c)));}return n;}
function clear(n){while(n.firstChild)n.removeChild(n.firstChild);}
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const fmtNum=v=>{if(typeof v!=="number"||!isFinite(v))return String(v);if(Number.isInteger(v)&&Math.abs(v)<1e15)return v.toLocaleString("en-US");const r=parseFloat(v.toPrecision(6));return r.toLocaleString("en-US",{maximumFractionDigits:6});};
const PALETTE=["#92B4C8","#C8442A","#D9A441","#5E8C6A","#B47EC9","#4C7A9C","#8A8681","#D97056"];
const seriesColor=(art,i)=>((art.content&&art.content.colors||[])[i])||PALETTE[i%PALETTE.length];

/* ---------- shared tooltip + artifact-to-model helpers ---------- */
const artip=(function(){
  const t=el("div",{class:"artip"});document.body.append(t);
  function show(html,x,y){t.innerHTML=html;t.style.left=clamp(x+12,8,innerWidth-t.offsetWidth-8)+"px";t.style.top=clamp(y-8,8,innerHeight-t.offsetHeight-8)+"px";t.classList.add("on");}
  function hide(){t.classList.remove("on");}
  return {show,hide,el:t};
})();
function tipShow(node,html){node.addEventListener("mouseenter",e=>artip.show(html,e.clientX,e.clientY));node.addEventListener("mousemove",e=>artip.show(html,e.clientX,e.clientY));node.addEventListener("mouseleave",()=>artip.hide());node.addEventListener("blur",()=>artip.hide());}
function sendArtifactState(art,state,note){
  const payload={role:"user",content:"I've updated the artifact `"+art.id+"` ("+(art.title||"untitled")+")"+(note?": "+note:".")+"\n\n```common-artifact\n"+JSON.stringify(Object.assign({},art,{revision:(art.revision||1)+1,state:state}),null,2)+"\n```\n\nPlease reply with the next revision, same id `"+art.id+"`, keeping my state in mind."};
  conv.messages.push(payload);if(thread.querySelector(".empty"))clear(thread);thread.append(messageNode(payload));sendFromComposerState(payload.content);
}
async function sendFromComposerState(text){
  if(!conv)newConv();
  const am={role:"assistant",parts:[],meta:""};conv.messages.push(am);
  const node=el("div",{class:"msg assistant"}),body=el("div",{class:"body prose"});
  const metaLine=el("div",{class:"meta"});node.append(body,metaLine);thread.append(node);
  let curTextDiv=null,cursor=null;
  function ensureText(){if(!curTextDiv){curTextDiv=el("div");if(cursor){curTextDiv.append(cursor);}body.append(curTextDiv);}
    if(!cursor){cursor=el("span",{class:"cursor"});curTextDiv.append(cursor);}return curTextDiv;}
  function appendText(piece){
    const last=am.parts[am.parts.length-1];
    if(last&&last.t==="text")last.x+=piece;else am.parts.push({t:"text",x:piece});
    if(curTextDiv){cursor.before(document.createTextNode(piece));}else{const d=ensureText();cursor.before(document.createTextNode(piece));}
    scrollBox.scrollTop=scrollBox.scrollHeight;}
  function dropCursor(){if(cursor){cursor.remove();cursor=null;}curTextDiv=null;}
  aborter=new AbortController();setBusy(true);
  try{
    const resp=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model:"auto",messages:buildApiMessages(),stream:true,max_tokens:4096,temperature:0,artifacts:!!CONFIG.artifacts}),signal:aborter.signal});
    if(!resp.ok){let msg=resp.status+" "+resp.statusText;try{const j=await resp.json();msg=(j.error&&j.error.message)||msg;}catch(e){}throw new Error(msg);}
    const reader=resp.body.getReader(),dec=new TextDecoder();let buf="",stopped=false;
    for(;;){const{done,value}=await reader.read();if(done)break;buf+=dec.decode(value,{stream:true});const events=buf.split("\n\n");buf=events.pop();for(const ev of events){const line=ev.split("\n").find(l=>l.startsWith("data:"));if(!line)continue;const payload=line.slice(5).trim();if(payload==="[DONE]"){stopped=true;break;}let chunk;try{chunk=JSON.parse(payload);}catch(e){continue;}if(chunk.error)throw new Error((chunk.error&&chunk.error.message)||"stream error");const delta=(chunk.choices&&chunk.choices[0]&&chunk.choices[0].delta)||{};if(typeof delta.content==="string"&&delta.content)appendText(delta.content);if(delta.artifact){dropCursor();am.parts.push({t:"art",art:delta.artifact});body.append(artifactCard(delta.artifact));scrollBox.scrollTop=scrollBox.scrollHeight;}if(delta.artifact_error){dropCursor();am.parts.push({t:"err",errors:delta.artifact_error.errors,raw:delta.artifact_error.raw});body.append(errorCard(delta.artifact_error.errors,delta.artifact_error.raw));}}
    if(stopped)break;}
    dropCursor();if(!am.parts.length)am.parts=[{t:"text",x:"(no answer)"}];metaLine.textContent="the layer network";
  }catch(e){dropCursor();const card=el("div",{class:"errcard"});card.append(el("b",{text:"The network could not answer that."}),el("p",{text:String(e.message||e)}));node.append(card);am.parts.push({t:"err",errors:[String(e.message||e)],raw:""});}
  aborter=null;setBusy(false);saveStore();paintSidebar();scrollBox.scrollTop=scrollBox.scrollHeight;
}

/* ---------- markdown-lite (block level, inline code/bold/em/links) ---------- */
function inlineInto(parent,text){
  const re=/`([^`]+)`|\*\*([^*]+)\*\*|\*([^*\s][^*]*)\*|\[([^\]]+)\]\(([^)\s]+)\)|(https?:\/\/[^\s<]+[^\s<.,;:\)\]])/g;
  let last=0,m;
  while((m=re.exec(text))!==null){
    if(m.index>last)parent.append(document.createTextNode(text.slice(last,m.index)));
    if(m[1]!=null)parent.append(el("code",{text:m[1]}));
    else if(m[2]!=null)parent.append(el("strong",{text:m[2]}));
    else if(m[3]!=null)parent.append(el("em",{text:m[3]}));
    else if(m[4]!=null){
      const url=m[5];
      if(/^https?:\/\//i.test(url)||/^mailto:/i.test(url)){const a=el("a",{href:url,target:"_blank",rel:"noopener noreferrer",text:m[4]});parent.append(a);}
      else parent.append(document.createTextNode(m[0]));
    }else if(m[6]!=null){parent.append(el("a",{href:m[6],target:"_blank",rel:"noopener noreferrer",text:m[6]}));}
    last=re.lastIndex;
  }
  if(last<text.length)parent.append(document.createTextNode(text.slice(last)));
}
function md(text){
  const frag=document.createDocumentFragment();
  const lines=String(text).split("\n");
  let i=0;
  while(i<lines.length){
    const line=lines[i];
    if(/^```/.test(line)){
      const buf=[];i++;
      while(i<lines.length&&!/^```\s*$/.test(lines[i]))buf.push(lines[i++]);
      i++;
      frag.append(el("pre",null,el("code",{text:buf.join("\n")})));
      continue;
    }
    const h=line.match(/^(#{1,4})\s+(.*)$/);
    if(h){frag.append(el("h"+(3+h[1].length),{}));const hh=frag.lastChild;inlineInto(hh,h[2]);i++;continue;}
    if(/^\s*([-*])\s+/.test(line)){
      const ul=el("ul");
      while(i<lines.length&&/^\s*([-*])\s+/.test(lines[i])){const li=el("li");inlineInto(li,lines[i].replace(/^\s*[-*]\s+/,""));ul.append(li);i++;}
      frag.append(ul);continue;
    }
    if(/^\s*\d+\.\s+/.test(line)){
      const ol=el("ol");
      while(i<lines.length&&/^\s*\d+\.\s+/.test(lines[i])){const li=el("li");inlineInto(li,lines[i].replace(/^\s*\d+\.\s+/,""));ol.append(li);i++;}
      frag.append(ol);continue;
    }
    if(/^>\s?/.test(line)){const q=el("div",{class:"quote"});const buf=[];while(i<lines.length&&/^>\s?/.test(lines[i]))buf.push(lines[i++].replace(/^>\s?/,""));inlineInto(q,buf.join("\n"));frag.append(q);continue;}
    if(/^---+\s*$/.test(line)){frag.append(el("hr"));i++;continue;}
    if(line.trim()===""){i++;continue;}
    const buf=[line];i++;
    while(i<lines.length&&lines[i].trim()!==""&&!/^(```|#{1,4}\s|\s*[-*]\s|\s*\d+\.\s|>\s?|---+\s*$)/.test(lines[i]))buf.push(lines[i++]);
    const p=el("p");p.style.whiteSpace="pre-wrap";inlineInto(p,buf.join("\n"));frag.append(p);
  }
  return frag;
}

/* ---------- safe arithmetic for calculators: a real parser, never eval ---------- */
function evalExpr(expr,vars){
  const tokens=[];const re=/\s*(\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\s*([A-Za-z_][A-Za-z0-9_]*)|\s*([+\-*/%^(),])/g;
  let m;while((m=re.exec(expr))!==null){tokens.push(m[1]!=null?{n:parseFloat(m[0])}:m[2]!=null?{id:m[2]}:{op:m[3]});}
  let pos=0;const peek=()=>tokens[pos];
  const FUNCS={sqrt:Math.sqrt,abs:Math.abs,min:Math.min,max:Math.max,round:Math.round,floor:Math.floor,ceil:Math.ceil,pow:Math.pow,log:Math.log,exp:Math.exp,sin:Math.sin,cos:Math.cos,tan:Math.tan,hypot:Math.hypot,sign:Math.sign};
  const CONSTS={pi:Math.PI,e:Math.E};
  function pExpr(){let v=pTerm();while(peek()&&peek().op&&(peek().op==="+"||peek().op==="-")){const o=tokens[pos++].op;const r=pTerm();v=o==="+"?v+r:v-r;}return v;}
  function pTerm(){let v=pFactor();while(peek()&&peek().op&&(peek().op==="*"||peek().op==="/"||peek().op==="%")){const o=tokens[pos++].op;const r=pFactor();v=o==="*"?v*r:o==="/"?v/r:v%r;}return v;}
  function pFactor(){let base=pUnary();if(peek()&&peek().op==="^"){pos++;const e2=pFactor();return Math.pow(base,e2);}return base;}
  function pUnary(){if(peek()&&peek().op==="-"){pos++;return -pUnary();}if(peek()&&peek().op==="+"){pos++;return pUnary();}return pPrim();}
  function pPrim(){const t=tokens[pos++];if(!t)throw new Error("unexpected end");
    if(t.n!=null)return t.n;
    if(t.op==="("){const v=pExpr();if(!peek()||peek().op!==")")throw new Error("missing )");pos++;return v;}
    if(t.id){if(t.id in vars)return vars[t.id];if(t.id in CONSTS)return CONSTS[t.id];
      if(t.id in FUNCS){if(!peek()||peek().op!=="(")throw new Error(t.id+" needs (");pos++;
        const args=[];if(!(peek()&&peek().op===")")){args.push(pExpr());while(peek()&&peek().op===","){pos++;args.push(pExpr());}}
        if(!peek()||peek().op!==")")throw new Error("missing )");pos++;return FUNCS[t.id](...args);}
      throw new Error("unknown name "+t.id);}
    throw new Error("unexpected token");}
  const v=pExpr();if(pos!==tokens.length)throw new Error("trailing input");return v;
}

/* ---------- typed artifact renderers: (container, artifact) ---------- */
const RENDER={};

RENDER.table=function(host,art){
  const c=art.content,cols=c.columns;
  const rawRows=c.rows.map(r=>Array.isArray(r)?r:cols.map(col=>r?r[col.key]:null));
  const tools=el("div",{class:"tbl-tools"});
  const searchable=c.searchable!==false&&rawRows.length>8;
  let query="",sortI=-1,sortDir=1,pageI=0;const pageSize=c.page_size||25;
  const wrap=el("div",{class:"tbl-wrap"}),table=el("table",{class:"dt"}),thead=el("thead"),tbody=el("tbody");
  const pager=el("div",{class:"tbl-pager"}),count=el("span",{class:"tbl-count"});
  if(searchable){const inp=el("input",{type:"search",placeholder:"Filter rows…","aria-label":"Filter rows"});
    inp.addEventListener("input",()=>{query=inp.value.toLowerCase();pageI=0;draw();});tools.append(inp);}
  tools.append(count);host.append(tools,wrap,pager);wrap.append(table);table.append(thead,tbody);
  const trh=el("tr");cols.forEach((col,i)=>{const th=el("th",{text:col.label});if(c.sortable!==false){th.className="sortable";th.title="Sort";th.addEventListener("click",()=>{if(sortI===i)sortDir*=-1;else{sortI=i;sortDir=1;}draw();});}trh.append(th);});thead.append(trh);
  function draw(){
    let rows=rawRows;
    if(query)rows=rows.filter(r=>r.some(v=>String(v==null?"":v).toLowerCase().includes(query)));
    if(sortI>=0){const i=sortI;rows=rows.slice().sort((a,b)=>{const x=a[i],y=b[i];
      const nx=typeof x==="number"?x:parseFloat(x),ny=typeof y==="number"?y:parseFloat(y);
      if(isFinite(nx)&&isFinite(ny))return(nx-ny)*sortDir;
      return String(x==null?"":x).localeCompare(String(y==null?"":y))*sortDir;});}
    const pages=Math.max(1,Math.ceil(rows.length/pageSize));pageI=clamp(pageI,0,pages-1);
    clear(tbody);
    const heads=thead.querySelectorAll("th");cols.forEach((col,i)=>{const th=heads[i];clear(th);th.append(document.createTextNode(col.label));
      if(i===sortI)th.append(el("span",{class:"dir",text:sortDir>0?"▲":"▼"}));});
    rows.slice(pageI*pageSize,(pageI+1)*pageSize).forEach(r=>{const tr=el("tr");
      r.forEach((v,i)=>{const td=el("td",{text:v==null?"—":typeof v==="boolean"?(v?"yes":"no"):String(v)});
        if(typeof v==="number"){td.style.textAlign="right";td.style.fontVariantNumeric="tabular-nums";}tr.append(td);});
      tbody.append(tr);});
    count.textContent=rows.length+(rows.length===rawRows.length?"":" / "+rawRows.length)+" rows";
    clear(pager);
    if(pages>1){const prev=el("button",{text:"‹ prev",onclick:()=>{pageI--;draw();}});prev.disabled=pageI===0;
      const next=el("button",{text:"next ›",onclick:()=>{pageI++;draw();}});next.disabled=pageI>=pages-1;
      pager.append(prev,el("span",{text:"page "+(pageI+1)+" of "+pages}),next);}
  }
  draw();
};

function niceTicks(lo,hi,count){
  if(lo===hi){lo-=1;hi+=1;}
  const span=hi-lo,step0=span/count,mag=Math.pow(10,Math.floor(Math.log10(step0)));
  const norm=step0/mag;const step=(norm>=5?10:norm>=2?5:norm>=1?2:1)*mag;
  const lo2=Math.floor(lo/step)*step,hi2=Math.ceil(hi/step)*step,ticks=[];
  for(let v=lo2;v<=hi2+step/2;v+=step)ticks.push(Math.abs(v)<step/1e6?0:v);
  return{lo:lo2,hi:hi2,step,ticks};
}

RENDER.chart=function(host,art){
  const c=art.content,kind=c.kind,cats=c.categories||null;
  const W=640,H=kind==="pie"||kind==="donut"?300:320,mg={t:14,r:14,b:kind==="scatter"?40:(cats?44:34),l:48};
  const box=el("div",{class:"chart"});box.dataset.artifactId=art.id;
  const hidden=new Set((art.state||{}).hiddenSeries||[]);
  const g=sv("svg",{viewBox:"0 0 "+W+" "+H,role:"img","aria-label":art.title||"chart"});
  g.classList.add("axis");
  const iw=W-mg.l-mg.r,ih=H-mg.t-mg.b;
  const xL=v=>mg.l+v*iw,yL=v=>mg.t+ih-v*ih;
  function axes(loY,hiY){
    const nt=niceTicks(loY,hiY,5);
    const gg=sv("g",{class:"grid"});
    nt.ticks.forEach(t=>{const y=yL((t-nt.lo)/(nt.hi-nt.lo));
      gg.append(sv("line",{x1:mg.l,x2:W-mg.r,y1:y,y2:y}));
      g.append(sv("text",{class:"lbl",x:mg.l-7,y:y+3.5,"text-anchor":"end"},fmtNum(t)));});
    g.append(gg);
    g.append(sv("line",{class:"axl",x1:mg.l,x2:mg.l,y1:mg.t,y2:H-mg.b}));
    g.append(sv("line",{class:"axl",x1:mg.l,x2:W-mg.r,y1:H-mg.b,y2:H-mg.b}));
    return v=>yL((v-nt.lo)/(nt.hi-nt.lo));
  }
  function catLabels(){
    if(!cats)return;
    const n=cats.length,skip=Math.ceil(n/18);
    cats.forEach((cat,i)=>{if(i%skip)return;
      g.append(sv("text",{class:"lbl",x:mg.l+iw*(n===1?0.5:i/(n-1)),y:H-mg.b+15,"text-anchor":"middle"},String(cat)));});
  }
  function tooltipHtml(seriesName,cat,value,extra){return "<div class='big'>"+fmtNum(value)+"</div><div class='sub'>"+seriesName+(cat?" · "+cat:"")+(extra?"<br>"+extra:"")+"</div>";}
  function hit(elm,html){elm.style.cursor="pointer";tipShow(elm,html);elm.addEventListener("click",()=>{elm.classList.toggle("hit");setTimeout(()=>elm.classList.remove("hit"),900);});}
  function updateHiddenState(){
    const state=Object.assign({},art.state||{});state.hiddenSeries=Array.from(hidden);
    art.state=state;
  }
  function buildLegend(series,onToggle){
    if(series.length<2)return null;
    const leg=el("div",{class:"legend"});
    series.forEach((s,si)=>{
      const chip=el("i");chip.style.background=seriesColor(art,si);
      const sp=el("span",null,chip,s.name);sp.dataset.si=si;if(hidden.has(si))sp.classList.add("off");
      sp.addEventListener("click",()=>{if(hidden.has(si))hidden.delete(si);else hidden.add(si);sp.classList.toggle("off");updateHiddenState();onToggle();});
      leg.append(sp);});
    return leg;
  }
  if(kind==="pie"||kind==="donut"){
    const data=c.series[0].data,total=data.reduce((a,b)=>a+Math.max(0,b),0)||1;
    const cx=W/2-70,cy=H/2,R=Math.min(cx,cy)-20,r0=kind==="donut"?R*0.55:0;
    function drawPie(){
      clear(g);let a0=-Math.PI/2;data.forEach((v,i)=>{
        if(hidden.has(i))return;
        const frac=Math.max(0,v)/total,a1=a0+frac*2*Math.PI;
        const p0=[cx+R*Math.cos(a0),cy+R*Math.sin(a0)],p1=[cx+R*Math.cos(a1),cy+R*Math.sin(a1)];
        const q0=[cx+r0*Math.cos(a1),cy+r0*Math.sin(a1)],q1=[cx+r0*Math.cos(a0),cy+r0*Math.sin(a0)];
        const large=frac>0.5?1:0;
        const d=r0?"M"+p0+" A"+R+","+R+" 0 "+large+" 1 "+p1+" L"+q0+" A"+r0+","+r0+" 0 "+large+" 0 "+q1+" Z"
                  :"M"+cx+","+cy+" L"+p0+" A"+R+","+R+" 0 "+large+" 1 "+p1+" Z";
        const path=sv("path",{d,fill:seriesColor(art,i)});
        hit(path,tooltipHtml(cats?String(cats[i]):"slice "+(i+1),"",v,(100*frac).toFixed(1)+"% of "+fmtNum(total)));
        g.append(path);a0=a1;});
      if(kind==="donut")g.append(sv("text",{x:cx,y:cy+4,"text-anchor":"middle",class:"lbl"},fmtNum(total)));
    }
    drawPie();
    const leg=buildLegend(c.series.map((s,i)=>({name:cats?String(cats[i]):"slice "+(i+1)})),drawPie);
    box.append(g,leg);host.append(box);return;
  }
  function drawXY(){
    clear(g);
    const visible=c.series.filter((_,si)=>!hidden.has(si));
    if(kind==="scatter"){
      const all=visible.flatMap(s=>s.points);
      if(!all.length)return;
      const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
      const ntX=niceTicks(Math.min(...xs),Math.max(...xs),6);
      const yOf=axes(Math.min(...ys),Math.max(...ys));
      const xOf=v=>xL((v-ntX.lo)/(ntX.hi-ntX.lo));
      ntX.ticks.forEach(t=>g.append(sv("text",{class:"lbl",x:xOf(t),y:H-mg.b+15,"text-anchor":"middle"},fmtNum(t))));
      c.series.forEach((s,si)=>{if(hidden.has(si))return;s.points.forEach(p=>{const dot=sv("circle",{cx:xOf(p[0]),cy:yOf(p[1]),r:4,fill:seriesColor(art,si)});
          hit(dot,tooltipHtml(s.name,"",p[1],"x = "+fmtNum(p[0])));g.append(dot);});});
    }else{
      const n=cats?cats.length:Math.max(...visible.map(s=>s.data.length));
      const allV=visible.flatMap(s=>s.data);
      let lo=Math.min(0,Math.min(...allV)),hi=Math.max(...allV);
      const yOf=axes(lo,hi);
      catLabels();
      if(kind==="bar"){
        const groups=n,slot=iw/groups,bw=Math.min(46,slot*0.72/Math.max(1,visible.length));
        c.series.forEach((s,si)=>{if(hidden.has(si))return;s.data.forEach((v,i)=>{
          const cx=mg.l+slot*i+slot/2,bh=Math.abs(yOf(v)-yOf(0>lo&&v>0?0:0));
          const y=Math.min(yOf(v),yOf(0>lo?0:0));
          const r=sv("rect",{x:cx-bw*visible.length/2+visible.indexOf(s)*bw,y:y,width:Math.max(1.5,bw-2),height:bh,fill:seriesColor(art,si),rx:2});
          hit(r,tooltipHtml(s.name,cats?cats[i]:"",v));g.append(r);});});
      }else{
        const px=i=>mg.l+iw*(n===1?0.5:i/(n-1));
        c.series.forEach((s,si)=>{if(hidden.has(si))return;
          const pts=s.data.map((v,i)=>[px(i),yOf(v)]);
          if(kind==="area"){const d="M"+pts.map(p=>p[0]+","+p[1]).join(" L")+" L"+pts[pts.length-1][0]+","+yOf(0)+" L"+pts[0][0]+","+yOf(0)+" Z";
            g.append(sv("path",{d,fill:seriesColor(art,si),opacity:.18}));}
          g.append(sv("polyline",{points:pts.map(p=>p[0]+","+p[1]).join(" "),fill:"none",stroke:seriesColor(art,si),"stroke-width":2,"stroke-linejoin":"round"}));
          pts.forEach((p,i)=>{const dot=sv("circle",{cx:p[0],cy:p[1],r:4,fill:seriesColor(art,si)});
            hit(dot,tooltipHtml(s.name,cats?cats[i]:"",s.data[i]));g.append(dot);});});
      }
      if(c.x_label)g.append(sv("text",{class:"lbl",x:W/2,y:H-4,"text-anchor":"middle"},c.x_label));
      if(c.y_label){const t=sv("text",{class:"lbl",x:12,y:H/2,"text-anchor":"middle",transform:"rotate(-90 12 "+(H/2)+")"});t.textContent=c.y_label;g.append(t);}
    }
  }
  drawXY();
  const leg=buildLegend(c.series,()=>{drawXY();});
  if(leg)box.append(g,leg);else box.append(g);
  host.append(box);
};

RENDER.form=function(host,art){
  const c=art.content,form=el("div",{class:"form"}),fields={};
  const state=Object.assign({},art.state||{});
  c.fields.forEach(f=>{
    const wrap=el("div",{class:"fld"});
    const lab=el("label",{text:f.label});lab.htmlFor="f_"+f.key;
    if(f.required)lab.append(el("span",{class:"req",text:" *"}));
    wrap.append(lab);
    let input;const val=state[f.key]!==undefined?state[f.key]:f.default;
    const kind=f.kind||"text";
    if(kind==="textarea"){input=el("textarea",{id:"f_"+f.key});input.value=val==null?"":String(val);}
    else if(kind==="select"||kind==="radio"){
      if(kind==="select"){input=el("select",{id:"f_"+f.key});(f.options||[]).forEach(o=>{const op=el("option",{text:o});op.value=o;if(o===val)op.selected=true;input.append(op);});}
      else{input=el("div",{class:"radios",id:"f_"+f.key});(f.options||[]).forEach((o,oi)=>{const rb=el("input",{type:"radio",name:"r_"+art.id+"_"+f.key});rb.value=o;rb.checked=(o===val)||(val==null&&oi===0);
        const l=el("label");l.append(rb,document.createTextNode(o));input.append(l);});}
    }
    else if(kind==="checkbox"){input=el("input",{type:"checkbox",id:"f_"+f.key});input.checked=!!val;
      const l=el("label",{style:{fontWeight:"400"}});l.textContent="";wrap.append(l);}
    else if(kind==="slider"){
      input=el("div",{class:"sliderline"});const range=el("input",{type:"range",id:"f_"+f.key});
      range.min=f.min!=null?f.min:0;range.max=f.max!=null?f.max:100;range.step=f.step!=null?f.step:1;
      if(val!=null)range.value=val;
      const out=el("output",{text:range.value});range.addEventListener("input",()=>{out.textContent=range.value;});
      input.append(range,out);input=Object.assign(input,{});fields[f.key]={get:()=>parseFloat(range.value),el:range};wrap.append(input);wrap.append(fields[f.key].msgEl=el("div",{class:"msg"}));form.append(wrap);return;
    }
    else{input=el("input",{type:kind==="number"?"number":kind==="email"?"email":kind==="date"?"date":"text",id:"f_"+f.key});
      if(f.placeholder)input.placeholder=f.placeholder;
      if(f.min!=null)input.min=f.min;if(f.max!=null)input.max=f.max;if(f.step!=null)input.step=f.step;
      if(val!=null)input.value=val;}
    if(f.help)wrap.append(el("div",{class:"help",text:f.help}));
    if(kind==="select"||kind==="radio")fields[f.key]={get:()=>{if(kind==="select")return input.value;const sel=input.querySelector("input:checked");return sel?sel.value:"";},el:input};
    else if(kind==="checkbox")fields[f.key]={get:()=>input.checked,el:input};
    else if(!fields[f.key])fields[f.key]={get:()=>kind==="number"?(input.value===""?null:parseFloat(input.value)):input.value,el:input};
    wrap.append(input);
    wrap.append(fields[f.key].msgEl=el("div",{class:"msg"}));
    form.append(wrap);
  });
  const row=el("div",{class:"btnrow"});
  const submit=el("button",{class:"actbtn primary",text:c.submit_label||"Submit"});
  const reset=el("button",{class:"actbtn",text:"Reset"});
  row.append(submit,reset);form.append(row);
  const result=el("div",{class:"form-result"});result.style.display="none";
  form.append(result);
  function showResult(values){
    clear(result);
    if(c.result_title)result.append(el("strong",{text:c.result_title}),el("br"));
    if(c.result_template){
      const txt=c.result_template.replace(/\{\{\s*([a-zA-Z0-9_]+)\s*\}\}/g,(mm,k)=>values[k]==null?"":String(values[k]));
      result.append(document.createTextNode(txt));
    }else{
      const dl=el("dl");
      c.fields.forEach(f=>{dl.append(el("dt",{text:f.label}),el("dd",{text:values[f.key]===true?"yes":values[f.key]===false?"no":values[f.key]==null||values[f.key]===""?"—":String(values[f.key])}));});
      result.append(dl);
    }
    result.style.display="";
  }
  function readValues(){const values={};c.fields.forEach(f=>{values[f.key]=fields[f.key].get();});return values;}
  function writeState(values){art.state=Object.assign({},art.state||{},values);}
  function onChange(){writeState(readValues());}
  c.fields.forEach(f=>{(fields[f.key].el||{}).addEventListener&&fields[f.key].el.addEventListener("input",onChange);(fields[f.key].el||{}).addEventListener&&fields[f.key].el.addEventListener("change",onChange);});
  submit.addEventListener("click",()=>{
    let ok=true;const values=readValues();
    c.fields.forEach(f=>{
      const v=values[f.key];
      const msgEl=fields[f.key].msgEl;msgEl.textContent="";(fields[f.key].el||{}).classList&&fields[f.key].el.classList.remove("bad");
      let err="";
      if(f.required&&(v==null||v===""||v===false))err="required";
      else if(f.kind==="number"&&v!=null){if(f.min!=null&&v<f.min)err="at least "+f.min;if(f.max!=null&&v>f.max)err="at most "+f.max;}
      else if(f.kind==="email"&&v&&!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(v))err="not an email address";
      if(err){ok=false;msgEl.textContent=err;if(fields[f.key].el.classList)fields[f.key].el.classList.add("bad");}
    });
    if(!ok)return;
    writeState(values);showResult(values);
  });
  reset.addEventListener("click",()=>{result.style.display="none";host.querySelectorAll("input,textarea,select").forEach(n=>{
    if(n.type==="checkbox"||n.type==="radio")n.checked=false;else if(n.type!=="button")n.value="";});writeState(readValues());});
  const apply=el("button",{class:"actbtn",text:"Apply to model"});apply.title="Send these values back so the model can evolve this artifact";
  apply.addEventListener("click",()=>{const values=readValues();writeState(values);sendArtifactState(art,values,"Here are the values I entered.");});
  row.append(apply);
  host.append(form);
};

RENDER.calculator=function(host,art){
  const c=art.content,state=Object.assign({},art.state||{});
  const wrap=el("div",{class:"calc"}),vars={},outs=[],inputs=[];
  function readValues(){const values={};inputs.forEach(i=>values[i.key]=i.get());return values;}
  function writeState(values){art.state=Object.assign({},art.state||{},values);}
  c.inputs.forEach(f=>{
    const fld=el("div",{class:"fld"});
    fld.append(el("label",{text:f.label+(f.unit?" · "+f.unit:"")}));
    const def=state[f.key]!==undefined?state[f.key]:(f.default!=null?f.default:(f.kind==="select"?(f.options||[])[0]:(f.min!=null?f.min:0)));
    const set=v=>{vars[f.key]=typeof v==="string"?(parseFloat(v)||0):(v||0);writeState(readValues());update();};
    if(f.kind==="slider"){
      const line=el("div",{class:"sliderline"});const r=el("input",{type:"range"});
      r.min=f.min;r.max=f.max;r.step=f.step||1;r.value=def;
      const out=el("output",{text:fmtNum(parseFloat(def)||0)});
      r.addEventListener("input",()=>{out.textContent=r.value;set(r.value);});
      line.append(r,out);fld.append(line);vars[f.key]=parseFloat(def)||0;inputs.push({key:f.key,get:()=>parseFloat(r.value)||0});
    }else if(f.kind==="select"){
      const s=el("select");(f.options||[]).forEach(o=>{const op=el("option",{text:o});op.value=o;if(o===String(def))op.selected=true;s.append(op);});
      s.addEventListener("change",()=>set(s.value));fld.append(s);vars[f.key]=parseFloat(def)||0;inputs.push({key:f.key,get:()=>parseFloat(s.value)||0});
    }else{
      const inp=el("input",{type:"number"});if(f.min!=null)inp.min=f.min;if(f.max!=null)inp.max=f.max;if(f.step!=null)inp.step=f.step;
      inp.value=def;inp.addEventListener("input",()=>set(inp.value));fld.append(inp);vars[f.key]=parseFloat(def)||0;inputs.push({key:f.key,get:()=>inp.value===""?null:parseFloat(inp.value)});
    }
    wrap.append(fld);
  });
  const og=el("div",{class:"calc-outs"});
  c.outputs.forEach(o=>{
    const box=el("div",{class:"stat"});
    const v=el("div",{class:"v",text:"—"});
    box.append(v,el("div",{class:"l",text:o.label+(o.unit?" · "+o.unit:"")}));
    og.append(box);outs.push({o,v});
  });
  wrap.append(og);
  const apply=el("button",{class:"actbtn",text:"Apply to model"});apply.title="Send these values back so the model can evolve this artifact";
  apply.addEventListener("click",()=>{const values=readValues();writeState(values);sendArtifactState(art,values,"Here are the values I set.");});
  const btnrow=el("div",{class:"btnrow"});btnrow.append(apply);wrap.append(btnrow);
  function update(){outs.forEach(({o,v})=>{try{v.textContent=fmtNum(evalExpr(o.expression,vars));}catch(e){v.textContent="…";}});}
  update();
  host.append(wrap);
};

RENDER.dashboard=function(host,art){
  const c=art.content,grid=el("div",{class:"dash"});
  const cols=c.layout&&c.layout.columns;if(cols)grid.style.gridTemplateColumns="repeat("+cols+",minmax(0,1fr))";
  c.panels.forEach(p=>{
    const card=el("div",{class:"panel"});
    if(p.title)card.append(el("h5",{text:p.title}));
    if(p.type==="stat"){const s=el("div",{class:"stat"});
      s.append(el("div",{class:"v",text:typeof p.content.value==="number"?fmtNum(p.content.value):String(p.content.value)}));
      s.append(el("div",{class:"l",text:p.content.label||""}));
      if(p.content.delta){const d=el("div",{class:"d",text:String(p.content.delta)});
        d.classList.add(String(p.content.delta).startsWith("-")?"down":"up");s.append(d);}
      card.append(s);}
    else if(p.type==="text"){const d=el("div",{class:"prose"});d.append(md(p.content.markdown));card.append(d);}
    else if(p.type==="chart")RENDER.chart(card,{title:p.title||"",content:p.content,id:art.id});
    else if(p.type==="table")RENDER.table(card,{content:p.content,id:art.id});
    grid.append(card);
  });
  host.append(grid);
};

RENDER.diagram=function(host,art){
  const c=art.content,nodes=c.nodes,edges=c.edges||[],dir=(c.direction||"TB");
  const byId={};nodes.forEach(n=>byId[n.id]=n);
  const layer={};nodes.forEach(n=>layer[n.id]=0);
  for(let pass=0;pass<nodes.length;pass++){let moved=false;
    edges.forEach(e=>{if(layer[e.to]<layer[e.from]+1){layer[e.to]=layer[e.from]+1;moved=true;}});
    if(!moved)break;}
  const layers=[];nodes.forEach(n=>{const l=layer[n.id];(layers[l]=layers[l]||[]).push(n.id);});
  const nw=n=>{n._w=clamp(26+n.label.length*7.1,n.shape==="circle"?64:80,230);n._h=n.shape==="circle"?64:n.shape==="diamond"?56:44;};
  nodes.forEach(nw);
  const gapX=56,gapY=44;
  const colW=layers.map(ids=>Math.max(...ids.map(id=>byId[id]._w)));
  const rowH=layers.map(ids=>Math.max(...ids.map(id=>byId[id]._h)));
  const totalW=colW.reduce((a,b)=>a+b,0)+gapX*(layers.length-1);
  const totalH=rowH.reduce((a,b)=>a+b,0)+gapY*(layers.length-1);
  const pos={};
  let acc=0;
  layers.forEach((ids,li)=>{
    const span=dir==="TB"?layers[li].length*(Math.max(...ids.map(id=>byId[id]._w))+26)-26:0;
    ids.forEach((id,ix)=>{
      const n=byId[id];
      if(dir==="TB"){pos[id]=[acc+colW[li]/2,ix*(totalH?Math.max(70,rowH[li]+gapY):0)+rowH[li]/2];}
    });
    acc+=colW[li]+gapX;
  });
  // simple placement: layer = x (TB: per-layer columns left→right), index = y
  const per={},maxInLayer=Math.max(...layers.map(l=>l.length));
  layers.forEach((ids,li)=>{ids.forEach((id,ix)=>{per[id]=[li,ix];});});
  const W=dir==="TB"?Math.max(340,layers.length*220):Math.max(340,layers.length*230);
  const H=Math.max(150,maxInLayer*92+30);
  const sx=layers.length>1?(W-160)/(layers.length-1):0,sy=92;
  const xy=id=>{const li=per[id][0],ix=per[id][1];const nIn=layers[per[id][0]].length;
    const yOff=(H-nIn*sy)/2;return[layers.length>1?80+li*sx:W/2,yOff+ix*sy+20];};
  const g=sv("svg",{viewBox:"0 0 "+W+" "+H,role:"img","aria-label":art.title||"diagram"});
  g.classList.add("dgm");
  const defs=sv("defs");const marker=sv("marker",{id:"arrw",viewBox:"0 0 10 10",refX:9,refY:5,markerWidth:7,markerHeight:7,orient:"auto-start-reverse"});
  marker.append(sv("path",{d:"M0,0 L10,5 L0,10 z",fill:"var(--dim)"}));defs.append(marker);g.append(defs);
  const eg=sv("g");g.append(eg);
  edges.forEach(e=>{
    const a=byId[e.from],b=byId[e.to];if(!a||!b)return;
    const[x1,y1]=xy(e.from),[x2,y2]=xy(e.to);
    const dx=Math.max(30,Math.abs(x2-x1)/2);
    const d="M"+x1+","+y1+" C"+(x1+dx)+","+y1+" "+(x2-dx)+","+y2+" "+(x2)+","+y2;
    eg.append(sv("path",{class:"edge",d,"marker-end":"url(#arrw)"}));
    if(e.label)eg.append(sv("text",{class:"elabel",x:(x1+x2)/2,y:(y1+y2)/2-4,"text-anchor":"middle"},e.label));
  });
  nodes.forEach(n=>{
    const[x,y]=xy(n.id);const grp=sv("g");
    if(n.shape==="pill")grp.append(sv("rect",{class:"nbox",x:x-n._w/2,y:y-n._h/2,width:n._w,height:n._h,rx:n._h/2}));
    else if(n.shape==="diamond")grp.append(sv("polygon",{class:"nbox",points:x+","+(y-n._h/2)+" "+(x+n._w/2)+","+y+" "+x+","+(y+n._h/2)+" "+(x-n._w/2)+","+y}));
    else if(n.shape==="circle")grp.append(sv("ellipse",{class:"nbox",cx:x,cy:y,rx:n._w/2,ry:n._h/2}));
    else grp.append(sv("rect",{class:"nbox",x:x-n._w/2,y:y-n._h/2,width:n._w,height:n._h,rx:9}));
    grp.append(sv("text",{x,y:y+4,"text-anchor":"middle"},n.label));
    grp.insertBefore(sv("title",null,n.label),grp.firstChild);
    g.append(grp);
  });
  const wrap=el("div",{class:"dgm-wrap"});wrap.append(g);host.append(wrap);
};

RENDER.document=function(host,art){const d=el("div",{class:"prose"});d.append(md(art.content.markdown));host.append(d);};

const ART_ICONS={
  chart:"M2 12h3v-4H2zm5 0h3V3H7zm5 0h3V7h-3z",
  table:"M2 3h12v2H2zm0 4h12v2H2zm0 4h12v2H2z",
  form:"M4 2h8v2H4zM4 7h8v2H4zm0 5h5v2H4z",
  calculator:"M4 2h8v12H4zM6 5h4v2H6zM6 9h1v1H6zm3 0h1v1H9zM6 12h1v1H6zm3 0h1v1H9z",
  dashboard:"M2 2h5v5H2zm7 0h5v3H9zM2 9h5v5H2zm7-3h5v8H9z",
  diagram:"M3 2h4v4H3zm7 8h4v4h-4zM3 10h4v4H3zm4-5h3M5 6v4m5 2H7",
  document:"M4 2h8v12H4zM6 6h4M6 9h4M6 12h2"
};
function artIcon(type){const s=sv("svg",{viewBox:"0 0 16 16",fill:"none",stroke:"currentColor","stroke-width":"1.4"});
  const p=sv("path",{d:ART_ICONS[type]||""});s.append(p);return s;}

/* ---------- artifact card: header, actions, version history ---------- */
function revisionsOf(id){
  const revs=[];
  conv.messages.forEach(m=>{if(m.parts)m.parts.forEach(p=>{
    if(p.t==="art"&&p.art.id===id&&!revs.some(r=>r.revision===p.art.revision))revs.push(p.art);});});
  return revs.sort((a,b)=>a.revision-b.revision);
}
function artifactCard(art){
  const card=el("article",{class:"art-card"});card.dataset.type=art.type;
  const head=el("header",{class:"art-head"});
  head.append(el("span",{class:"art-ico"}));
  head.firstChild.append(artIcon(art.type));
  head.append(el("span",{class:"art-title",text:art.title||"(untitled)"}));
  head.append(el("span",{class:"art-tag",text:art.type}));
  head.append(el("span",{class:"art-rev",text:"r"+(art.revision||1)}));
  const acts=el("div",{class:"art-acts"});
  const body=el("div",{class:"art-body"});
  const srcBox=el("div",{class:"art-src"});srcBox.append(el("pre",null,el("code",{text:JSON.stringify(art,null,2)})));
  function paint(choice){
    clear(body);
    try{RENDER[choice.type]?RENDER[choice.type](body,choice,card):body.append(el("div",{class:"errcard",text:"No renderer for type "+choice.type}));}
    catch(e){clear(body);const eb=el("div",{class:"errcard"});eb.append(el("b",{text:"This artifact could not be rendered."}),el("p",{text:String(e&&e.message||e)}));body.append(eb);}
    card.querySelector(".art-title").textContent=choice.title||"(untitled)";
    card.querySelector(".art-rev").textContent="r"+(choice.revision||1);
    clear(srcBox.firstChild.firstChild);srcBox.firstChild.firstChild.append(document.createTextNode(JSON.stringify(choice,null,2)));
    card._shown=choice;
  }
  card._shown=art;
  try{RENDER[art.type](body,art,card);}catch(e){clear(body);const eb=el("div",{class:"errcard"});eb.append(el("b",{text:"This artifact could not be rendered."}),el("p",{text:String(e&&e.message||e)}));body.append(eb);}
  const revs=revisionsOf(art.id);
  if(revs.length>1){
    const sel=el("select",{title:"Revisions","aria-label":"Revisions"});
    revs.forEach(r=>{const o=el("option",{text:"r"+r.revision});o.value=r.revision;if(r.revision===art.revision)o.selected=true;sel.append(o);});
    sel.addEventListener("change",()=>{const r=revs.find(x=>String(x.revision)===sel.value);if(r)paint(r);});
    acts.append(sel);
  }
  const newer=revs[revs.length-1];
  if(newer&&newer.revision>(art.revision||1))acts.append(el("span",{class:"newer",text:"newer: r"+newer.revision}));
  functionbtn(acts,"M2 8s2.5-5 6-5 6 5 6 5-2.5 5-6 5-6-5-6-5zm6 2a2 2 0 100-4 2 2 0 000 4z","Expand",()=>openOverlay(card));
  functionbtn(acts,"M4 2h5l3 3v9H4zm5 0v3h3","View source",()=>card.classList.toggle("showsrc"));
  functionbtn(acts,"M8 2v8M5 7l3 3 3-3M3 13h10","Download",()=>downloadArtifact(card._shown));
  functionbtn(acts,"M13 3a6 6 0 10.9 6M13 3v4h-4","Regenerate",()=>{
    composer.value="Please regenerate the artifact `"+art.id+"` (“"+(art.title||"")+"”) with improvements — same id, next revision.";
    sendFromComposer();});
  head.append(acts);card.append(head);
  if(art.description)card.append(el("div",{class:"art-desc",text:art.description}));
  card.append(body,srcBox);
  return card;
}
function functionbtn(parent,d,label,fn){
  const b=el("button",{class:"iconbtn",title:label,"aria-label":label});
  b.append(sv("svg",{viewBox:"0 0 16 16",width:"14",height:"14",fill:"none",stroke:"currentColor","stroke-width":"1.4","stroke-linecap":"round","stroke-linejoin":"round"}));
  b.firstChild.append(sv("path",{d}));b.addEventListener("click",fn);parent.append(b);
}
function openOverlay(card){
  const ov=el("div",{class:"overlay"});
  const clone=el("article",{class:"art-card"});clone.dataset.type=card.dataset.type;
  const head=card.querySelector(".art-head").cloneNode(true);
  head.querySelectorAll("button,select").forEach(n=>n.remove());
  const closeBtn=el("button",{class:"actbtn",text:"Close",onclick:close});head.append(closeBtn);
  const body=el("div",{class:"art-body"});
  const shown=card._shown;
  try{RENDER[shown.type](body,shown,clone);}catch(e){body.append(el("div",{class:"errcard",text:String(e&&e.message||e)}));}
  clone.append(head,body);ov.append(clone);document.body.append(ov);
  function close(){ov.remove();document.removeEventListener("keydown",onKey);}
  function onKey(e){if(e.key==="Escape")close();}
  ov.addEventListener("click",e=>{if(e.target===ov)close();});
  document.addEventListener("keydown",onKey);
}
function downloadArtifact(art){
  const blob=new Blob([JSON.stringify(art,null,2)],{type:"application/json"});
  const name=art.id+"-r"+(art.revision||1)+".json";
  const a=el("a",{href:URL.createObjectURL(blob),download:name});document.body.append(a);a.click();
  setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove();},400);
}

/* ---------- conversation state, storage ---------- */
const STORE_KEY="common.chat.conversations.v1";
let store={convs:{},last:null};
try{const raw=localStorage.getItem(STORE_KEY);if(raw)store=JSON.parse(raw);}catch(e){}
let conv=null;
function saveStore(){
  store.last=conv?conv.id:null;
  try{localStorage.setItem(STORE_KEY,JSON.stringify(store));}
  catch(e){
    const ids=Object.keys(store.convs).sort((a,b)=>store.convs[a].created-store.convs[b].created);
    ids.slice(0,Math.ceil(ids.length/2)).forEach(id=>{if(conv&&id===conv.id)return;delete store.convs[id];});
    try{localStorage.setItem(STORE_KEY,JSON.stringify(store));}catch(e2){}
  }
}
function newConv(){conv={id:"c"+Date.now().toString(36)+Math.random().toString(36).slice(2,6),title:"New conversation",created:Date.now(),messages:[]};
  store.convs[conv.id]=conv;saveStore();paintSidebar();paintThread();}
function loadConv(id){const c=store.convs[id];if(!c)return;conv=c;saveStore();paintSidebar();paintThread();}
function deleteConv(id){delete store.convs[id];if(conv&&conv.id===id){store.last=null;conv=null;}saveStore();paintSidebar();paintThread();}
const thread=$("#thread"),composer=$("#input"),scrollBox=$("#scroll");

/* ---------- rendering conversation ---------- */
function paintSidebar(){
  const list=$("#convlist");clear(list);
  Object.values(store.convs).sort((a,b)=>b.created-a.created).forEach(c=>{
    const item=el("div",{class:"conv"+(conv&&c.id===conv.id?" on":"")});
    item.append(el("span",{text:c.title||"New conversation",onclick:()=>{loadConv(c.id);$("#side").classList.remove("open");}}));
    const x=el("button",{class:"x",text:"×",title:"Delete","aria-label":"Delete conversation"});
    x.addEventListener("click",e=>{e.stopPropagation();deleteConv(c.id);});
    item.append(x);list.append(item);
  });
}
function emptyState(){
  const box=el("div",{class:"empty"});
  box.append(el("span",{class:"brand"}));
  box.firstChild.append(el("span",{text:"COMMON."}));
  const p=el("p",{text:"Ask the network a question, or ask for something interactive — a chart, a calculator, a dashboard, a diagram, or a document. Artifacts render right here and keep working as you refine them in the conversation."});
  box.append(p);
  const chips=el("div",{class:"chips"});
  [["Chart","Show me a bar chart of monthly rainfall in Adelaide across the year"],
   ["Calculator","Build a home-loan repayment calculator with deposit, rate and term"],
   ["Diagram","Draw a flowchart of how the Common layer network answers a request"],
   ["Dashboard","Create an operations dashboard for a small coffee roastery"]].forEach(([t,q])=>{
    const chip=el("div",{class:"chip",role:"button",tabindex:"0"});
    chip.append(el("strong",{text:t}),el("small",{text:q}));
    chip.addEventListener("click",()=>{composer.value=q;composer.focus();});
    chip.addEventListener("keydown",e=>{if(e.key==="Enter"){composer.value=q;composer.focus();}});
    chips.append(chip);});
  box.append(chips);return box;
}
function paintThread(){
  clear(thread);
  if(!conv||!conv.messages.length){thread.append(emptyState());scrollBox.scrollTop=0;return;}
  conv.messages.forEach(m=>thread.append(messageNode(m)));
  scrollBox.scrollTop=scrollBox.scrollHeight;
}
function messageNode(m){
  if(m.role==="user"||!m.parts)return el("div",{class:"msg user",text:m.content});
  const box=el("div",{class:"msg assistant"});
  const body=el("div",{class:"body prose"});
  (m.parts||[]).forEach(p=>{
    if(p.t==="text"){const d=el("div");d.append(md(p.x));body.append(d);}
    else if(p.t==="art")body.append(artifactCard(p.art));
    else if(p.t==="err")body.append(errorCard(p.errors,p.raw));
  });
  box.append(body);
  if(m.meta)box.append(el("div",{class:"meta",text:m.meta}));
  return box;
}
function errorCard(errors,raw){
  const card=el("div",{class:"errcard"});
  card.append(el("b",{text:"The network tried to create an artifact, but it was not valid. Nothing was rendered."}));
  const ul=el("ul");(errors||[]).forEach(e=>ul.append(el("li",{text:String(e)})));card.append(ul);
  if(raw){const det=el("details");det.append(el("summary",{text:"What the model produced"}));
    det.append(el("pre",null,el("code",{text:raw})));card.append(det);}
  return card;
}

/* ---------- sending + streaming ---------- */
const sendBtn=$("#sendbtn"),stopBtn=$("#stopbtn");
let aborter=null,lastSave=0;
function fenceBlock(art){return "```common-artifact\n"+JSON.stringify(art)+"\n```";}
function partsToText(parts){return (parts||[]).map(p=>{
  if(p.t==="text")return p.x;
  if(p.t==="art")return fenceBlock(p.art);
  return "";}).filter(Boolean).join("\n");}
function buildApiMessages(){
  const msgs=[];
  conv.messages.forEach(m=>{
    if(m.role==="user")msgs.push({role:"user",content:m.content});
    else if(m.role==="assistant"&&m.parts&&m.parts.length)msgs.push({role:"assistant",content:partsToText(m.parts)});
    else if(m.role==="assistant"&&m.content)msgs.push({role:"assistant",content:m.content});
  });
  const arts=[];conv.messages.forEach(m=>{(m.parts||[]).forEach(p=>{if(p.t==="art")arts.push(p.art);});});
  if(arts.length&&msgs.length&&CONFIG.artifacts){
    const latest={};arts.forEach(a=>{latest[a.id]=a;});
    const ctx=Object.values(latest).map(a=>{
      let note="artifact `"+a.id+"` r"+(a.revision||1)+" ("+a.type+")";
      if(a.state&&Object.keys(a.state).length)note+=" current state: "+JSON.stringify(a.state);
      return note;
    }).join("; ");
    msgs[msgs.length-1]={role:msgs[msgs.length-1].role,content:msgs[msgs.length-1].content
      +"\n\n(Context for you: this conversation already contains "+ctx
      +". To change one, emit the same id with the next revision and the complete updated artifact. Preserve user-provided state when it makes sense.)"};
  }
  return msgs;
}
function setBusy(b){sendBtn.style.display=b?"none":"";stopBtn.style.display=b?"":"none";composer.readOnly=b;}
async function sendFromComposer(){
  const text=composer.value.trim();
  if(!text||aborter)return;
  composer.value="";autosize();
  if(!conv)newConv();
  if(conv.messages.length===0)conv.title=text.length>46?text.slice(0,46)+"…":text;
  const um={role:"user",content:text};conv.messages.push(um);
  if(thread.querySelector(".empty"))clear(thread);
  thread.append(messageNode(um));
  const am={role:"assistant",parts:[],meta:""};conv.messages.push(am);
  const node=el("div",{class:"msg assistant"}),body=el("div",{class:"body prose"});
  const metaLine=el("div",{class:"meta"});node.append(body,metaLine);thread.append(node);
  let curTextDiv=null,cursor=null;
  const t0=performance.now();
  function ensureText(){if(!curTextDiv){curTextDiv=el("div");if(cursor){curTextDiv.append(cursor);}body.append(curTextDiv);}
    if(!cursor){cursor=el("span",{class:"cursor"});curTextDiv.append(cursor);}return curTextDiv;}
  function appendText(piece){
    const last=am.parts[am.parts.length-1];
    if(last&&last.t==="text")last.x+=piece;else am.parts.push({t:"text",x:piece});
    if(curTextDiv){cursor.before(document.createTextNode(piece));}else{const d=ensureText();cursor.before(document.createTextNode(piece));}
    scrollBox.scrollTop=scrollBox.scrollHeight;}
  function dropCursor(){if(cursor){cursor.remove();cursor=null;}curTextDiv=null;}
  aborter=new AbortController();setBusy(true);
  $("#hintleft").textContent="the network is answering…";
  const bodyReq={model:"auto",messages:buildApiMessages(),stream:true,max_tokens:4096,temperature:0};
  if(CONFIG.artifacts)bodyReq.artifacts=true;
  try{
    const resp=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(bodyReq),signal:aborter.signal});
    if(!resp.ok){let msg=resp.status+" "+resp.statusText;
      try{const j=await resp.json();msg=(j.error&&j.error.message)||msg;}catch(e){}
      throw new Error(msg);}
    const reader=resp.body.getReader(),dec=new TextDecoder();
    let buf="",stopped=false;
    for(;;){
      const{done,value}=await reader.read();
      if(done)break;
      buf+=dec.decode(value,{stream:true});
      const events=buf.split("\n\n");buf=events.pop();
      for(const ev of events){
        const line=ev.split("\n").find(l=>l.startsWith("data:"));
        if(!line)continue;
        const payload=line.slice(5).trim();
        if(payload==="[DONE]"){stopped=true;break;}
        let chunk;try{chunk=JSON.parse(payload);}catch(e){continue;}
        if(chunk.error)throw new Error((chunk.error&&chunk.error.message)||"stream error");
        const delta=(chunk.choices&&chunk.choices[0]&&chunk.choices[0].delta)||{};
        if(typeof delta.content==="string"&&delta.content)appendText(delta.content);
        if(delta.artifact){dropCursor();am.parts.push({t:"art",art:delta.artifact});body.append(artifactCard(delta.artifact));scrollBox.scrollTop=scrollBox.scrollHeight;}
        if(delta.artifact_error){dropCursor();am.parts.push({t:"err",errors:delta.artifact_error.errors,raw:delta.artifact_error.raw});
          body.append(errorCard(delta.artifact_error.errors,delta.artifact_error.raw));}
        const now=performance.now();if(now-lastSave>800){lastSave=now;saveStore();}
      }
      if(stopped)break;
    }
    dropCursor();
    if(!am.parts.length)am.parts=[{t:"text",x:"(no answer)"}];
    const secs=((performance.now()-t0)/1000).toFixed(1);
    am.meta="the layer network · "+secs+"s";
    metaLine.textContent=am.meta;
  }catch(e){
    dropCursor();
    if(e.name==="AbortError"){am.meta="stopped";metaLine.textContent="stopped";if(!am.parts.length){conv.messages.pop();node.remove();}}
    else{const card=el("div",{class:"errcard"});card.append(el("b",{text:"The network could not answer that."}),el("p",{text:String(e.message||e)}));
      node.append(card);am.parts.push({t:"err",errors:[String(e.message||e)],raw:""});}
  }
  aborter=null;setBusy(false);
  $("#hintleft").textContent="Enter sends · Shift+Enter for a new line";
  saveStore();paintSidebar();
  scrollBox.scrollTop=scrollBox.scrollHeight;
}
function autosize(){composer.style.height="auto";composer.style.height=Math.min(180,composer.scrollHeight+2)+"px";}
composer.addEventListener("input",autosize);
composer.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();sendFromComposer();}});
sendBtn.addEventListener("click",sendFromComposer);
stopBtn.addEventListener("click",()=>{if(aborter)aborter.abort();});
$("#newbtn").addEventListener("click",()=>{newConv();composer.focus();});
$("#menubtn").addEventListener("click",()=>$("#side").classList.toggle("open"));

/* ---------- theme + node health ---------- */
function applyTheme(t){document.documentElement.dataset.theme=t;try{localStorage.setItem("common.chat.theme",t);}catch(e){}}
(function(){let t=null;try{t=localStorage.getItem("common.chat.theme");}catch(e){}
  applyTheme(t||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"));})();
$("#themebtn").addEventListener("click",()=>{applyTheme(document.documentElement.dataset.theme==="dark"?"light":"dark");});
$("#modelpill").textContent=(CONFIG.model||"the layer network")+(CONFIG.artifacts?"":" · artifacts off");
async function health(){
  const dot=$("#dot"),txt=$("#statetext");
  try{
    const r=await fetch("/health");const h=await r.json();
    const peers=Array.isArray(h.peers)?h.peers.length:(h.peers||null);
    if(h.ready===false){dot.className="dot wait";txt.textContent="model is loading on this machine…";}
    else{dot.className="dot up";txt.textContent="your peer is serving"+(peers!=null?" · "+peers+" peers online":"");}
    $("#hintright").textContent="private to this machine · nothing leaves the network";
  }catch(e){dot.className="dot down";txt.textContent="node unreachable — is `common join --network --api` running?";}
}
health();setInterval(health,6000);

/* ---------- boot ---------- */
if(store.last&&store.convs[store.last])conv=store.convs[store.last];
if(!conv&&Object.keys(store.convs).length)conv=Object.values(store.convs).sort((a,b)=>b.created-a.created)[0];
paintSidebar();paintThread();autosize();composer.focus();
</script></body></html>
'''
