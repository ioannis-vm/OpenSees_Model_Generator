"""Self-contained HTML/CSS/SVG presentation for the semantic model diff."""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSMG · Model comparison</title>
<style>
:root{color-scheme:dark;--bg:#0b1420;--panel:#142333;--line:#304456;--ink:#e1eaf3;--muted:#9db0c4;--add:#66d79d;--remove:#f77e7e;--old:#f1b45f;--new:#6fcbff;--same:#7c93a9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;align-items:center;gap:15px;padding:18px 28px;border-bottom:1px solid var(--line);background:#101e2d}
.brand{font-size:16px;letter-spacing:.12em;font-weight:800;color:var(--new);border-right:1px solid var(--line);padding-right:15px}
header h1{margin:0;font-size:19px;font-weight:650}.tag{margin-left:auto;font-size:11px;letter-spacing:.09em;border:1px solid #415e75;padding:4px 9px;border-radius:3px;color:var(--muted)}
main{max-width:1600px;margin:auto;padding:22px 28px 42px}.sub{color:var(--muted);margin:0 0 14px}
.snapshots{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:stretch;margin-bottom:14px}.snapshot{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:13px 16px;min-width:0}
.snapshot small{display:block;font-size:11px;letter-spacing:.1em;color:var(--muted)}.snapshot strong{display:block;font-size:16px;margin:3px 0;overflow-wrap:anywhere}.hash{font:12px ui-monospace,Consolas,monospace;color:var(--muted);overflow-wrap:anywhere}
.arrow{align-self:center;font-size:21px;color:var(--muted)}.metrics{display:grid;grid-template-columns:repeat(4,minmax(100px,1fr));gap:10px;margin-bottom:16px}
.metric{border:1px solid var(--line);border-radius:5px;padding:9px 12px;background:#122131}.metric b{font-size:20px;display:block}.metric small{color:var(--muted)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:7px;margin-bottom:16px;overflow:hidden}
.bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:11px 13px;border-bottom:1px solid var(--line);background:#192c3e}
.bar h2{margin:0 8px 0 0;font-size:15px}.bar .spacer{margin-left:auto}
button{font:inherit;background:#233c52;color:var(--ink);border:1px solid #45627a;border-radius:4px;padding:5px 10px;cursor:pointer}
button.active{background:#315777;border-color:var(--new);color:#d7f1ff}button:hover{border-color:var(--new)}input[type=checkbox]{accent-color:#6fcbff}
.legend{padding:9px 13px;display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px;border-bottom:1px solid var(--line);font-size:12px}
.legend label{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}.swatch{display:inline-block;width:19px;height:0;border-top:3px solid}.dashed{border-top-style:dashed}
.canvas{display:block;width:100%;height:430px;min-height:240px;background:#101d2b;touch-action:none;user-select:none;cursor:grab}.canvas:active{cursor:grabbing}
.figureNote{display:flex;justify-content:space-between;gap:12px;padding:7px 12px;font-size:12px;color:var(--muted);background:#101e2d;border-top:1px solid var(--line);min-height:33px}
#inspector{color:var(--ink);white-space:pre-wrap;overflow-wrap:anywhere}
.warning{background:#423019;border:1px solid #a67a3e;color:#f7d397;border-radius:5px;padding:13px 16px;margin:15px 0}
.search{min-width:180px;max-width:100%;padding:7px 10px;border:1px solid #41617b;border-radius:4px;background:#101f30;color:var(--ink);font:inherit}
.tablewrap{max-height:540px;overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th{position:sticky;top:0;background:#26394b;text-align:left;font-size:11px;letter-spacing:.05em;color:#b8cadb;padding:9px 12px}td{padding:8px 12px;border-bottom:1px solid #263a4c;vertical-align:top}tr:nth-child(even){background:#12202f}
td:nth-child(1),td:nth-child(3){white-space:nowrap}td:nth-child(2){min-width:125px;overflow-wrap:anywhere}td:nth-child(4),td:nth-child(5){font:12px/1.5 ui-monospace,Consolas,monospace;overflow-wrap:anywhere;min-width:100px;max-width:430px}td:nth-child(4){color:#d2b1b1}td:nth-child(5){color:#b6dfc8}
.badge{font-size:10px;font-weight:750;letter-spacing:.04em;padding:3px 6px;border-radius:3px;border:1px solid currentColor}.added{color:var(--add)}.removed{color:var(--remove)}.changed{color:var(--new)}.reordered{color:var(--old)}
.sectionNote{padding:8px 12px;color:var(--muted);font-size:12px;border-top:1px solid var(--line)}#affected{padding:8px 13px;color:var(--muted);font-size:12px;line-height:1.5}#affected ul{margin:5px 0 7px;padding-left:22px}
.empty{padding:25px;color:var(--muted)}
[hidden]{display:none!important}
@media(max-width:760px){main{padding:13px 11px}header{padding:13px 11px}.tag{display:none}.snapshots{gap:7px}.snapshot{padding:10px}.metrics{grid-template-columns:repeat(2,1fr)}.canvas{height:340px}.figureNote{display:block}th,td{padding:7px}.search{min-width:0;width:100%}}
@media print{body{color:#111;background:#fff}.card,.snapshot,.metric{break-inside:avoid}.tablewrap{max-height:none;overflow:visible}.bar button,.legend input,.search{display:none}header{background:#eef5fe}.canvas{print-color-adjust:exact}.figureNote{display:none}}
</style></head>
<body><header><div class="brand">OSMG</div><h1>Engineering model comparison</h1><span class="tag">MODEL ONLY · OFFLINE</span></header>
<main>
<p class="sub">Named entities and load definitions are compared semantically. No run settings, computed results, or design checks.</p>
<div class="snapshots"><div class="snapshot"><small>BEFORE</small><strong id="beforeName"></strong><div id="beforeMeta"></div><div class="hash" id="beforeHash"></div></div><div class="arrow">→</div><div class="snapshot"><small>AFTER</small><strong id="afterName"></strong><div id="afterMeta"></div><div class="hash" id="afterHash"></div></div></div>
<div class="metrics"><div class="metric"><b class="added" id="adds"></b><small>Named entities added</small></div><div class="metric"><b class="removed" id="removes"></b><small>Named entities removed</small></div><div class="metric"><b class="changed" id="changes"></b><small>Named entities edited</small></div><div class="metric"><b id="derived"></b><small>Unedited element records affected</small></div></div>
<div class="warning" id="warning" hidden></div>
<section class="card" id="graphCard" aria-label="Visual model comparison">
<div class="bar"><h2>Geometry overlay</h2><button id="iso" data-view="ISO">ISO</button><button data-view="XY">XY</button><button data-view="XZ">XZ</button><button data-view="YZ">YZ</button><button id="fit">Fit</button><button id="zoomIn" aria-label="Zoom in">+</button><button id="zoomOut" aria-label="Zoom out">-</button><span class="spacer"></span><label><input type="checkbox" id="labels" checked> Changed IDs</label></div>
<div class="legend"><label><input type="checkbox" checked data-layer="unchanged"><i class="swatch" style="border-color:var(--same)"></i> Unchanged</label><label><input type="checkbox" checked data-layer="added"><i class="swatch" style="border-color:var(--add)"></i> Added</label><label><input type="checkbox" checked data-layer="removed"><i class="swatch dashed" style="border-color:var(--remove)"></i> Removed</label><label><input type="checkbox" checked data-layer="before"><i class="swatch dashed" style="border-color:var(--old)"></i> Prior edited / affected</label><label><input type="checkbox" checked data-layer="after"><i class="swatch" style="border-color:var(--new)"></i> Current edited / affected</label></div>
<svg id="geometry" class="canvas" role="img" aria-label="Overlaid before and after model geometry"></svg>
<div class="figureNote"><span id="inspector">Click a node or element for identity and property. Drag to pan; scroll to zoom.</span><span>Common orthographic scale · guides are screen-space</span></div>
<details id="affected" hidden><summary>Why other element records are highlighted</summary><ul id="affectedNames"></ul><span>These element records were not edited directly; their referenced geometry or property definition changed.</span></details>
</section>
<section class="card"><div class="bar"><h2>Engineering change table</h2><span id="rowCount" style="color:var(--muted)"></span><span class="spacer"></span><input class="search" id="search" placeholder="Search names, sections, loads…" aria-label="Filter engineering changes"></div>
<div class="tablewrap"><table><thead><tr><th>Collection</th><th>Identity / field</th><th>Change</th><th>Before</th><th>After</th></tr></thead><tbody id="tableBody"></tbody></table><div id="empty" class="empty" hidden></div></div>
<div class="sectionNote">Names define identity; a rename is a removal plus an addition. The table preserves assigned values and individual load records, rather than silently summing or interpreting them.</div></section>
</main>
<script id="modelDiffData" type="application/json">__DIFF_DATA__</script>
<script>
'use strict';
const report=JSON.parse(document.getElementById('modelDiffData').textContent);
const el=id=>document.getElementById(id), put=(id,value)=>{el(id).textContent=value};
for(const [i,version] of ['before','after'].entries()){
 const item=report[version];put(version+'Name',item.name);put(version+'Meta',item.dimensionality+' · '+item.units);
 put(version+'Hash',report.fingerprints[i].slice(0,16)+'…');el(version+'Hash').title=report.fingerprints[i];
}
put('adds',report.summary.added);put('removes',report.summary.removed);put('changes',report.summary.changed);
put('derived',report.geometry?report.geometry.affected_members.length:'—');
if(!report.compatible){el('warning').hidden=false;put('warning',report.incompatibility);el('graphCard').hidden=true}
for(const row of report.rows){
 const tr=document.createElement('tr');
 for(const value of [row.category,row.identity+' / '+row.field,row.status,row.before,row.after]){
  const td=document.createElement('td');td.textContent=value;tr.append(td);
 }
 tr.cells[2].textContent=''; const badge=document.createElement('span');badge.textContent=row.status.toUpperCase();badge.className='badge '+row.status;tr.cells[2].append(badge);
 el('tableBody').append(tr);
}
function filterRows(){
 const q=el('search').value.toLowerCase();let visible=0;
 for(const row of el('tableBody').rows){row.hidden=!row.textContent.toLowerCase().includes(q);if(!row.hidden)visible++}
 put('rowCount',visible+' / '+report.rows.length+' changes');
 el('empty').hidden=visible!==0;put('empty',report.rows.length?'No changes match your search.':report.identical?'No model changes; canonical fingerprints match.':'No field changes displayed.');
}
el('search').addEventListener('input',filterRows);filterRows();

if(report.geometry){
 const g=report.geometry, svg=el('geometry'), NS='http://www.w3.org/2000/svg';
 for(const member of g.affected_members){const li=document.createElement('li');li.textContent=(member.element_type?member.element_type+' · ':'')+member.name+': '+member.reasons.join(', ');el('affectedNames').append(li)}
 el('affected').hidden=!g.affected_members.length;
 const styles={
  unchanged:{color:'#8298ad',width:1.4,opacity:.38,dash:''},
  added:{color:'#66d79d',width:3.1,opacity:1,dash:''},
  removed:{color:'#f77e7e',width:5.5,opacity:1,dash:'8 5'},
  before:{color:'#f1b45f',width:5.2,opacity:.92,dash:'7 5'},
  after:{color:'#6fcbff',width:2.8,opacity:1,dash:''}
 };
 const layerEnabled=status=>document.querySelector('[data-layer="'+status+'"]').checked;
 const allPoints=g.nodes.map(n=>n.point);
 let view=report.before.dimensionality==='2D Frame'?'XZ':'ISO',zoom=1,panX=0,panY=0,drag=null;
 const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 const basis=()=>view==='XY'?[[1,0,0],[0,1,0],[0,0,1]]:view==='XZ'?[[1,0,0],[0,0,1],[0,-1,0]]:view==='YZ'?[[0,1,0],[0,0,1],[1,0,0]]:[[Math.SQRT1_2,Math.SQRT1_2,0],[-1/Math.sqrt(6),1/Math.sqrt(6),Math.sqrt(2/3)],[1/Math.sqrt(3),-1/Math.sqrt(3),1/Math.sqrt(3)]];
 function element(tag,attrs,parent=svg){
  const node=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,String(v));parent.append(node);return node;
 }
 function label(text,x,y,color,opts={}){
  const t=element('text',{x,y,fill:color,'font-size':11,'font-weight':600,'paint-order':'stroke',stroke:'#101d2b','stroke-width':3,'stroke-linejoin':'round','pointer-events':'none',...opts});
  t.textContent=text;
 }
 function activate(node,text){const title=element('title',{},node);title.textContent=text;node.style.cursor='pointer';node.addEventListener('click',event=>{event.stopPropagation();put('inspector',text)})}
 function render(){
  const width=Math.max(svg.clientWidth,100),height=Math.max(svg.clientHeight,100);svg.setAttribute('viewBox','0 0 '+width+' '+height);svg.replaceChildren();
  const [right,up,eye]=basis();
  const raw=allPoints.map(p=>[dot(p,right),dot(p,up)]);
  let loX=Infinity,hiX=-Infinity,loY=Infinity,hiY=-Infinity;for(const [x,y] of raw){loX=Math.min(loX,x);hiX=Math.max(hiX,x);loY=Math.min(loY,y);hiY=Math.max(hiY,y)}
  if(!raw.length){loX=loY=-1;hiX=hiY=1}
  const spanX=hiX-loX,spanY=hiY-loY,fit=Math.min((width-100)/Math.max(spanX,1e-8),(height-105)/Math.max(spanY,1e-8));
  const scale=Math.max(1e-9,Math.min(1e8,fit))*zoom,cx=loX/2+hiX/2,cy=loY/2+hiY/2;
  const screen=p=>[width/2+panX+(dot(p,right)-cx)*scale,height/2+panY-(dot(p,up)-cy)*scale];
  const grid=element('g',{stroke:'#253a4c','stroke-width':.55,'pointer-events':'none'});
  for(let x=width/2%32;x<width;x+=32)element('line',{x1:x,y1:0,x2:x,y2:height},grid);
  for(let y=height/2%32;y<height;y+=32)element('line',{x1:0,y1:y,x2:width,y2:y},grid);
  // These are graphical guides, not a dimensioned engineering grid.
  for(const status of ['unchanged','removed','before','added','after']){
   if(!layerEnabled(status))continue;
   const s=styles[status];
   for(const line of g.segments.filter(item=>item.status===status)){
    const [a,b]=line.points.map(screen);
    const node=element('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:s.color,'stroke-width':s.width,opacity:s.opacity,'stroke-dasharray':s.dash,'stroke-linecap':'round'});
    activate(node,line.name+' · '+line.element_type+' · '+line.version+' · '+line.property_kind+' '+line.property_name+' · '+line.start+' → '+line.end+(line.reason?' · '+line.reason:''));
   }
  }
  if(layerEnabled('before')&&layerEnabled('after')){
   for(const move of g.moves){
    const [a,b]=move.points.map(screen);
    const line=element('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'#dce6ed','stroke-width':1.5,'stroke-dasharray':'3 5',opacity:.8});
    activate(line,'Moved node '+move.name+' · old position to new position');
   }
  }
  for(const status of ['unchanged','removed','before','added','after']){
   if(!layerEnabled(status))continue;const s=styles[status];
   for(const n of g.nodes.filter(item=>item.status===status)){
    const [x,y]=screen(n.point),old=status==='before',radius=status==='unchanged'?2.3:(old||status==='removed')?6.4:4.6;
    const node=element('circle',{cx:x,cy:y,r:radius,fill:old?'#101d2b':s.color,stroke:s.color,'stroke-width':old?2:1,opacity:status==='unchanged'?.45:1});
    activate(node,n.name+' · '+n.version+' · coordinates '+JSON.stringify(n.model_coordinates));
   }
  }
  if(el('labels').checked){
   const labeled=new Set();
   for(const line of g.segments){
    if(line.status==='unchanged'||!layerEnabled(line.status)||(line.status==='before'&&layerEnabled('after')))continue;
    const key=JSON.stringify([line.name,line.element_type,line.version]);if(labeled.has(key))continue;labeled.add(key);
    const [a,b]=line.points.map(screen),x=(a[0]+b[0])/2,y=(a[1]+b[1])/2;
    label(line.name,x+6,y-8,styles[line.status].color);
   }
   for(const n of g.nodes){
    if(n.status==='unchanged'||!layerEnabled(n.status)||(n.status==='before'&&layerEnabled('after')))continue;
    const [x,y]=screen(n.point);label(n.name,x+8,y+16,styles[n.status].color);
   }
  }
  // View axes are shown separately; geometry remains in absolute model units.
  const origin=[36,height-40];
  for(const [i,name] of ['X','Y','Z'].entries()){
   const e=[0,0,0];e[i]=1;const x=origin[0]+24*dot(e,right),y=origin[1]-24*dot(e,up),color=['#f89191','#92dba8','#7dbfff'][i];
   element('line',{x1:origin[0],y1:origin[1],x2:x,y2:y,stroke:color,'stroke-width':1.5});
   label(name,x+5,y-4,color);
  }
 }
 function choose(next){view=next;zoom=1;panX=panY=0;for(const button of document.querySelectorAll('[data-view]'))button.classList.toggle('active',button.dataset.view===view);render()}
 for(const button of document.querySelectorAll('[data-view]'))button.addEventListener('click',()=>choose(button.dataset.view));
 el('fit').addEventListener('click',()=>choose(view));
 el('zoomIn').addEventListener('click',()=>{zoom=Math.min(100,zoom*1.2);render()});
 el('zoomOut').addEventListener('click',()=>{zoom=Math.max(.05,zoom/1.2);render()});
 for(const input of document.querySelectorAll('[data-layer],#labels'))input.addEventListener('change',render);
 svg.addEventListener('wheel',event=>{event.preventDefault();zoom=Math.max(.05,Math.min(100,zoom*Math.exp(-event.deltaY*.0015)));render()},{passive:false});
 svg.addEventListener('pointerdown',event=>{if(event.button!==0)return;drag={x:event.clientX,y:event.clientY,moved:false}});
 svg.addEventListener('pointermove',event=>{if(!drag)return;const dx=event.clientX-drag.x,dy=event.clientY-drag.y;if(!drag.moved&&Math.hypot(dx,dy)<3)return;drag={x:event.clientX,y:event.clientY,moved:true};panX+=dx;panY+=dy;render()});
 for(const name of ['pointerup','pointercancel','pointerleave'])svg.addEventListener(name,()=>{drag=null});
 new ResizeObserver(render).observe(svg);choose(view);
}
</script></body></html>
"""
