"""Embedded styling and interaction for the offline workbench."""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSMG | Workbench</title>
<style>
:root{font-family:Inter,system-ui,-apple-system,sans-serif;color:#183145;background:#edf2f6;font-size:14px}
*{box-sizing:border-box} body{margin:0} button,input,select{font:inherit} button{cursor:pointer}
header{height:68px;background:#142d40;color:white;display:flex;align-items:center;padding:0 24px;gap:22px}
.brand{font-weight:750;letter-spacing:.6px;font-size:20px;white-space:nowrap}.brand small{font-size:9px;display:block;letter-spacing:2px;color:#a8beca}
.headline{border-left:1px solid #466173;padding-left:22px;overflow:hidden}.headline strong{display:block;font-size:17px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.headline span{font-size:12px;color:#c7d6e0}
.badge{margin-left:auto;border:1px solid #426275;border-radius:5px;padding:6px 10px;white-space:nowrap;color:#c9e3df;font-size:11px;letter-spacing:.8px}
.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;background:white;padding:10px 18px;border-bottom:1px solid #d5e0e8}
.toolbar .group{display:flex;align-items:center;gap:8px;border-right:1px solid #d5e0e8;padding-right:12px}.toolbar label{font-size:12px;white-space:nowrap}.toolbar input[type=number]{width:75px}
button,select,input[type=search],input[type=number]{border:1px solid #b7c8d4;border-radius:4px;background:white;color:inherit;padding:7px 9px} button:hover,button:focus{border-color:#0d827f} input[type=checkbox]{accent-color:#0d827f}
.layout{display:grid;grid-template-columns:255px minmax(300px,1fr) 295px;height:calc(100dvh - 150px);min-height:440px}
aside{min-width:0;overflow:auto;padding:18px 15px;background:#fff}#nav{border-right:1px solid #d5e0e8}#inspector{border-left:1px solid #d5e0e8}
h2{font-size:12px;text-transform:uppercase;letter-spacing:1.1px;color:#557084;margin:0 0 14px}h3{font-size:15px;margin:12px 0}p{line-height:1.55;margin:8px 0;color:#536a7c}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:20px}.stat{background:#f0f5f8;border:1px solid #e1eaf0;padding:10px;border-radius:6px}.stat b{font-size:20px;display:block}.stat span{font-size:11px;color:#587287}
#search{width:100%;margin-bottom:8px}.tabs{display:flex;gap:6px;margin-bottom:9px}.tabs button{flex:1;font-size:12px}.tabs .active{background:#e2f2f0;color:#056d68;border-color:#87bcb5;font-weight:650}
#items{max-height:calc(100dvh - 380px);min-height:120px;overflow:auto}
.row{width:100%;border:0;border-bottom:1px solid #e8eff3;text-align:left;border-radius:0;display:flex;align-items:center;justify-content:space-between;gap:6px;padding:9px 6px;font-size:12px}
.row span{overflow:hidden;text-overflow:ellipsis;color:#647a8a;white-space:nowrap}.row.selected{background:#e1f2ef;color:#075f5b;font-weight:700}
main{display:flex;flex-direction:column;min-width:0}.view-header{height:48px;display:flex;align-items:center;gap:10px;padding:0 18px;background:#f7fafc;border-bottom:1px solid #dce7ee;font-size:12px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#15a39a}.orange{background:#ee962f}.key{color:#657b8b;white-space:nowrap}
#plot{flex:1;min-height:280px}.hint{font-size:11px;padding:8px 12px;color:#526b7a;background:#f7fafc;border-top:1px solid #dce7ee}
.head-id{font-size:23px;font-weight:720;margin:5px 0}.tag{display:inline-block;font-size:11px;padding:4px 7px;border-radius:4px;background:#e6f3f1;color:#0c635c;margin-bottom:12px}
table{width:100%;border-collapse:collapse;margin:6px 0 12px;font-variant-numeric:tabular-nums}td{padding:9px 2px;border-bottom:1px solid #e3ebef;font-size:12px}td:last-child{text-align:right;font-family:ui-monospace,monospace;color:#234155}
.note{background:#f2f6f8;border:1px solid #dce6ed;border-radius:6px;padding:10px;font-size:12px;color:#4f677a;margin:14px 0}.warning{background:#fff5e5;border-color:#f2d3a5;color:#815015}
footer{background:#142d40;color:#d3e4ec;padding:7px 16px;font-size:11px;min-height:26px}
@media(max-width:950px){.layout{grid-template-columns:185px minmax(240px,1fr) 220px}aside{padding:14px 10px}.toolbar{gap:8px}}
@media(max-width:720px){.layout{display:flex;flex-direction:column;height:auto}header{padding:0 12px}.badge{display:none}main{order:-1;height:65vh}#items{max-height:170px}aside{border-bottom:1px solid #d5e0e8}}
</style><script>__PLOTLY_JS__</script></head>
<body>
<header><div class="brand">OSMG<small>WORKBENCH</small></div><div class="headline"><strong id="name"></strong><span id="meta"></span></div><div class="badge">OFFLINE · READ ONLY</div></header>
<div class="toolbar">
<div class="group"><button id="iso">3D</button><button id="xz">XZ</button><button id="xy">XY</button><button id="yz">YZ</button></div>
<div class="group"><label><input id="nodes" type="checkbox" checked>Nodes</label><label><input id="edges" type="checkbox" checked>Edges</label><label><input id="faces" type="checkbox" checked>Surfaces</label></div>
<div class="group"><label><input id="deformed" type="checkbox">Deformed</label><label>Scale <input id="scale" type="number" value="1" step="any" min="0"></label></div>
<div class="group"><label for="step">Recorded step</label><select id="step"></select></div>
<button id="clear">Clear selection</button>
</div>
<div class="layout">
<aside id="nav"><h2>Model explorer</h2><div class="stats"><div class="stat"><b id="nodeCount"></b><span>Nodes</span></div><div class="stat"><b id="elementCount"></b><span>Elements</span></div></div>
<input id="search" type="search" placeholder="Filter by ID or type" aria-label="Filter navigator">
<div class="tabs"><button id="elementsTab" class="active">Elements</button><button id="nodesTab">Nodes</button></div>
<div id="items"></div><p id="listCount"></p></aside>
<main><div class="view-header"><strong>MODEL VIEW</strong><span class="key"><i class="dot"></i> Undeformed</span><span class="key"><i class="dot orange"></i> Deformed</span></div><div id="plot" aria-label="Interactive structural model"></div><div class="hint" id="status">Drag to rotate · scroll to zoom · click a node or edge to inspect</div></main>
<aside id="inspector"><h2>Object inspector</h2><div id="details"></div><div id="warning"></div><div class="note">Nodal translations only. Surface facets and member chords follow displaced nodes; no beam curvature, section stress, or interpolation is implied. Model geometry and values use the supplied unit label.</div></aside>
</div><footer id="footer"></footer>
<script type="application/json" id="model-data">__MODEL_DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("model-data").textContent), S=D.scene;
const $=id=>document.getElementById(id), nodeIndex=new Map(S.node_ids.map((id,i)=>[id,i])), elementMap=new Map(D.elements.map(e=>[e.id,e]));
const structuralIds=new Set([...S.edge_element_ids,...S.triangle_element_ids]);
let tab="element", selected=null, activeCamera=null, initialized=false;
const fmt=x=>x==null?"Not recorded":Number(x).toPrecision(6);
const set=(id,text)=>{$(id).textContent=text};
set("name",D.name);set("meta",D.ndm+"D model · "+D.analysis);set("nodeCount",S.node_ids.length);set("elementCount",D.elements.length);
set("footer","OSMG WORKBENCH   |   Coordinates & translation: "+D.lengthUnit+"   |   Recorded frames: "+D.steps.length);
for(let i=0;i<D.steps.length;i++){const option=document.createElement("option");option.value=i;option.textContent=(i+1)+" / "+D.steps.length+" · "+D.steps[i].label;$("step").append(option)}
if(!D.steps.length){let option=document.createElement("option");option.textContent="No results";$("step").append(option)}
$("step").disabled=!D.steps.length;$("step").selectedIndex=Math.max(0,D.steps.length-1);
$("deformed").disabled=!D.steps.length;$("scale").disabled=!D.steps.length;
$("scale").value=D.initialScale;$("deformed").checked=D.initialDeformed&&D.steps.length>0;
function frame(){return D.steps[Number($("step").value)]||null}
function complete(f){return f&&f.vectors.every(v=>v.every(x=>x!=null))}
function appendText(parent,tag,value,cls){const e=document.createElement(tag);e.textContent=value;if(cls)e.className=cls;parent.append(e);return e}
function table(parent,pairs){let t=document.createElement("table");for(const [a,b] of pairs){let r=t.insertRow();r.insertCell().textContent=a;r.insertCell().textContent=b}parent.append(t)}
function choose(kind,id){selected={kind,id};tab=kind;list();inspect();render()}
function list(){
 $("nodesTab").classList.toggle("active",tab==="node");$("elementsTab").classList.toggle("active",tab==="element");
 let q=$("search").value.trim().toLowerCase(), all=tab==="node"?S.node_ids.map(id=>({id,type:"Node"})):D.elements;
 let rows=all.filter(o=>(String(o.id)+" "+o.type).toLowerCase().includes(q));$("items").replaceChildren();
 for(const o of rows.slice(0,1000)){let b=appendText($("items"),"button","#"+o.id,"row");appendText(b,"span",o.type);if(selected&&selected.kind===tab&&selected.id===o.id)b.classList.add("selected");b.onclick=()=>choose(tab,o.id)}
 set("listCount",rows.length>1000?"1,000 of "+rows.length+" · filter to narrow":rows.length+" objects");
}
function inspect(){
 let el=$("details");el.replaceChildren();
 if(!selected){appendText(el,"h3","Nothing selected");appendText(el,"p","Select an element or node in the explorer or model view to inspect its connectivity or recorded values.");}
 else if(selected.kind==="node"){
 let i=nodeIndex.get(selected.id), p=S.positions[i], f=frame(), labels=D.ndm===2?["X","Z"]:["X","Y","Z"];
 appendText(el,"div","Node "+selected.id,"head-id");appendText(el,"div","NODE","tag");
 appendText(el,"h3","Coordinates · "+D.lengthUnit);
 table(el,labels.map((l,j)=>[l,fmt(p[D.ndm===2&&j===1?2:j])]));
 if(f){appendText(el,"h3","Displacements · "+D.lengthUnit);
 const v=f.vectors[i];table(el,[...labels.map((l,j)=>["U"+l,fmt(v[j])]),["Magnitude",fmt(v.every(x=>x!=null)?Math.hypot(...v):null)]]);
 appendText(el,"p","Recorded step "+($("step").selectedIndex+1)+" · index "+f.label);
 }else appendText(el,"p","No recorded displacement data.");
 }else{
 let e=elementMap.get(selected.id);appendText(el,"div","Element "+e.id,"head-id");appendText(el,"div",e.type,"tag");
 appendText(el,"h3","Connected nodes");
 for(const id of e.nodes){let b=appendText(el,"button","Node #"+id,"row");b.onclick=()=>choose("node",id)}
 if(!structuralIds.has(e.id))appendText(el,"p","No drawable geometry for this element (hidden or no explicit render topology).");
 }
 let f=frame(), warning=$("warning");warning.replaceChildren();
 if(S.unsupported_element_ids.length)appendText(warning,"div",S.unsupported_element_ids.length+" elements lack render topology; available in explorer.", "note warning");
 if(f&&!complete(f))appendText(warning,"div","Incomplete translational results at this step; deformation disabled.", "note warning");
 $("deformed").disabled=!complete(f);if(!complete(f))$("deformed").checked=false;
}
function line(positions,selectedOnly=false,deformed=false){
 let x=[],y=[],z=[],data=[];
 S.edges.forEach(([i,j],k)=>{let id=S.edge_element_ids[k];if(selectedOnly&&(!selected||selected.kind!=="element"||selected.id!==id))return;
 for(const n of [i,j]){let p=positions[n];x.push(p[0]);y.push(p[1]);z.push(p[2]);data.push(["element",id])}x.push(null);y.push(null);z.push(null);data.push(null);
 });
 return {type:"scatter3d",mode:"lines",name:selectedOnly?"Selected element":deformed?"Deformed edges":"Edges",x,y,z,customdata:data,line:{color:selectedOnly?"#6646db":deformed?"#ee962f":"#167b80",width:selectedOnly?8:deformed?4:5},hovertemplate:"Element %{customdata[1]}<extra></extra>"};
}
function mesh(positions,deformed=false){
 let p=[],i=[],j=[],k=[],data=[],vertex=new Map();
 S.triangles.forEach((t,n)=>{let id=S.triangle_element_ids[n], tri=t.map(idx=>{let key=id+":"+idx;if(!vertex.has(key)){vertex.set(key,p.length);p.push(positions[idx]);data.push(["element",id])}return vertex.get(key)});i.push(tri[0]);j.push(tri[1]);k.push(tri[2])});
 return {type:"mesh3d",name:deformed?"Deformed surfaces":"Surfaces",x:p.map(p=>p[0]),y:p.map(p=>p[1]),z:p.map(p=>p[2]),i,j,k,customdata:data,color:deformed?"#ee962f":"#5ba9ae",opacity:deformed?0.25:0.54,flatshading:true,hovertemplate:"Element %{customdata[1]}<extra></extra>"}
}
function markers(p){
 return {type:"scatter3d",mode:"markers",name:"Nodes",x:p.map(p=>p[0]),y:p.map(p=>p[1]),z:p.map(p=>p[2]),customdata:S.node_ids.map(id=>["node",id]),marker:{size:S.node_ids.map(id=>selected&&selected.kind==="node"&&id===selected.id?9:4),color:S.node_ids.map(id=>selected&&selected.kind==="node"&&id===selected.id?"#6646db":"#234155")},hovertemplate:"Node %{customdata[1]}<extra></extra>"}
}
function render(){
 let traces=[],f=frame(),scale=Number($("scale").value),p=S.positions,dp=null;
 if($("faces").checked&&S.triangles.length)traces.push(mesh(p));
 if($("edges").checked&&S.edges.length)traces.push(line(p));
 if($("nodes").checked)traces.push(markers(p));
 if(selected&&selected.kind==="element"&&structuralIds.has(selected.id))traces.push(line(p,true));
 if($("deformed").checked&&complete(f)&&Number.isFinite(scale)&&scale>=0){
 dp=p.map((pt,i)=>{let v=f.vectors[i];return [pt[0]+scale*v[0],pt[1]+(D.ndm===3?scale*v[1]:0),pt[2]+scale*v[D.ndm-1]]});
 if($("faces").checked&&S.triangles.length)traces.push(mesh(dp,true));
 if($("edges").checked&&S.edges.length)traces.push(line(dp,false,true));
 set("status","Deformation \u00d7"+scale+" · values in inspector are unscaled · step "+($("step").selectedIndex+1));
 }else set("status","Drag to rotate · scroll to zoom · select geometry or use the explorer");
 const bounds=[[Infinity,-Infinity],[Infinity,-Infinity],[Infinity,-Infinity]];
 for(const points of [p,dp||[]])for(const pt of points)for(let dim=0;dim<3;dim++){
 bounds[dim][0]=Math.min(bounds[dim][0],pt[dim]);bounds[dim][1]=Math.max(bounds[dim][1],pt[dim]);
 }
 const maxSpan=Math.max(1e-12,...bounds.map(([lo,hi])=>Number.isFinite(lo)?hi-lo:1));
 const axis=(x,dim)=>{let [lo,hi]=bounds[dim];if(!Number.isFinite(lo)){lo=-0.5;hi=0.5;}
 let pad=Math.max((hi-lo)*0.18,maxSpan*0.025);
 return {title:{text:x+" ("+D.lengthUnit+")"},range:[lo-pad,hi+pad],backgroundcolor:"#edf2f6",showbackground:true,gridcolor:"#d4e0e8",zerolinecolor:"#b8cbd6"};
 };
 let scene={xaxis:axis("X",0),yaxis:axis("Y",1),zaxis:axis("Z",2),aspectmode:"data",uirevision:"model"};
 if(activeCamera)scene.camera=activeCamera;
 else if(!initialized)scene.camera=D.ndm===2?{eye:{x:0,y:-2.5,z:0},projection:{type:"orthographic"}}:{eye:{x:1.8,y:1.8,z:1.5},projection:{type:"perspective"}};
 const layout={margin:{l:0,r:0,b:0,t:0},scene,paper_bgcolor:"#edf2f6",showlegend:false,uirevision:"workbench"};
 if(!initialized){
 initialized=true;Plotly.newPlot($("plot"),traces,layout,{responsive:true,displaylogo:false}).then(g=>{
 g.on("plotly_click",e=>{let d=e.points[0]?.customdata;if(d)choose(d[0],d[1])});
 g.on("plotly_relayout",e=>{if(e["scene.camera"])activeCamera=e["scene.camera"]});
 document.body.dataset.ready="true";
 });
 }else Plotly.react($("plot"),traces,layout,{responsive:true,displaylogo:false});
}
function camera(x,y,z){activeCamera={eye:{x,y,z},projection:{type:"orthographic"}};Plotly.relayout($("plot"),{"scene.camera":activeCamera})}
$("iso").onclick=()=>camera(1.8,1.8,1.5);$("xz").onclick=()=>camera(0,-2.1,0);$("xy").onclick=()=>camera(0,0,2.1);$("yz").onclick=()=>camera(2.1,0,0);
for(let id of ["nodes","edges","faces","deformed","scale"])$(id).onchange=render;
$("step").onchange=()=>{inspect();render()};$("search").oninput=list;$("elementsTab").onclick=()=>{tab="element";list()};$("nodesTab").onclick=()=>{tab="node";list()};
$("clear").onclick=()=>{selected=null;list();inspect();render()};list();inspect();render();
</script></body></html>"""
