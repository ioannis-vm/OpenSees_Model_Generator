import {useEffect,useRef,useState} from "react";
import {DesktopDialog} from "./StudioDialogs";
import {validateProject,type Project} from "./model";

type MeshPreview = {model:Project;created_nodes:string[];reused_nodes:string[];created_elements:string[]};

export default function NativeMeshDialog({project,onApply,onCancel}:{
  project:Project;onApply:(project:Project)=>void;onCancel:()=>void;
}){
  const shell=project.dimensionality==="3D Frame";
  const enabled=shell||project.dimensionality==="3D Solid";
  const properties=shell?project.shell_sections??[]:project.solid_materials??[];
  const [property,setProperty]=useState(properties[0]?.name??"");
  const [prefix,setPrefix]=useState("Mesh");
  const [plane,setPlane]=useState("XZ");
  const [origin,setOrigin]=useState(["0","0","0"]);
  const [spans,setSpans]=useState(shell?["1","1"]:["1","1","1"]);
  const [subdivisions,setSubdivisions]=useState(shell?["2","2"]:["2","2","2"]);
  const [reuse,setReuse]=useState(false);
  const [preview,setPreview]=useState<MeshPreview|null>(null);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const active=useRef<AbortController|null>(null);
  useEffect(()=>()=>active.current?.abort(),[]);
  const update=(fn:()=>void)=>{
    active.current?.abort();active.current=null;
    setPreview(null);setBusy(false);setError("");fn();
  };
  const vector=(v:string[])=>v.map(s=>s.trim()?Number(s):NaN);
  async function submit(){
    if(preview){onApply(preview.model);return;}
    if(busy)return;
    let controller: AbortController|null=null;
    try{
      if(!enabled||!properties.length||!property)throw Error("Choose an existing compatible section or material.");
      const values=vector(origin), lengths=vector(spans), counts=vector(subdivisions);
      if(values.some(v=>!Number.isFinite(v))||lengths.some(v=>!Number.isFinite(v)||v<=0)||
         counts.some(v=>!Number.isInteger(v)||v<1||v>1000))throw Error("Enter finite origin, positive spans and positive integer subdivisions.");
      if(!prefix.trim())throw Error("Enter a mesh name prefix.");
      controller=new AbortController();active.current=controller;setBusy(true);setError("");
      const response=await fetch("/api/native-mesh",{method:"POST",headers:{"Content-Type":"application/json"},signal:controller.signal,
        body:JSON.stringify({model:project,mesh:{kind:shell?"shell":"brick",origin:values,spans:lengths,subdivisions:counts,
          ...(shell?{plane}:{}),property_name:property,prefix:prefix.trim(),reuse_existing_nodes:reuse}})});
      const body=await response.json();
      if(!response.ok)throw Error(typeof body.detail==="string"?body.detail:(body.detail??[]).map((d:{msg?:string})=>d.msg??"Invalid mesh request").join("; "));
      validateProject(body.model);
      if(!Array.isArray(body.created_nodes)||!Array.isArray(body.reused_nodes)||!Array.isArray(body.created_elements))throw Error("Invalid mesh preview.");
      if(active.current===controller)setPreview(body);
    }catch(e){if(!(e instanceof DOMException&&e.name==="AbortError"))setError(e instanceof Error?e.message:String(e));}
    finally{if(!controller||active.current===controller)setBusy(false);}
  }
  const axes=shell?plane.split(""):["X","Y","Z"];
  return <DesktopDialog title="Native structured mesh" submitLabel={busy?"Preparing…":preview?"Apply mesh":"Preview mesh"} onSubmit={()=>void submit()} onCancel={onCancel} error={error}>
    <p>Rectangular {shell?"ShellMITC4 mesh in a compatible frame domain":"stdBrick mesh in the separate solid domain"}. Use consistent model units ({project.units}). No supports, loads, mass or constraints are generated.</p>
    {!enabled||!properties.length?<p>Define an existing compatible shell section or solid material first.</p>:<>
      <label>Mesh name prefix<input value={prefix} onChange={e=>update(()=>setPrefix(e.target.value))}/></label>
      <label>{shell?"Shell section":"Solid material"}<select value={property} onChange={e=>update(()=>setProperty(e.target.value))}>{properties.map(p=><option key={p.name}>{p.name}</option>)}</select></label>
      {shell&&<label>Mesh plane<select value={plane} onChange={e=>update(()=>setPlane(e.target.value))}>{["XY","XZ","YZ"].map(p=><option key={p}>{p}</option>)}</select></label>}
      <fieldset><legend>Origin in model units</legend>{["X","Y","Z"].map((axis,i)=><label key={axis}>Origin {axis}<input type="number" step="any" value={origin[i]} onChange={e=>update(()=>setOrigin(v=>v.map((s,j)=>j===i?e.target.value:s)))}/></label>)}</fieldset>
      <fieldset><legend>Positive spans and divisions</legend>{axes.map((axis,i)=><div key={axis}>
        <label>Span {axis}<input type="number" step="any" value={spans[i]} onChange={e=>update(()=>setSpans(v=>v.map((s,j)=>j===i?e.target.value:s)))}/></label>
        <label>Subdivisions {axis}<input type="number" step="1" min="1" max="1000" value={subdivisions[i]} onChange={e=>update(()=>setSubdivisions(v=>v.map((s,j)=>j===i?e.target.value:s)))}/></label>
      </div>)}</fieldset>
      <label><input type="checkbox" checked={reuse} onChange={e=>update(()=>setReuse(e.target.checked))}/>Reuse existing exactly coincident, unambiguous nodes</label>
      <p>Mesh cell interfaces share generated nodes. With reuse disabled, any existing coincident node is rejected. No tolerance-based welding, overlap detection, or intersection splitting is performed. Inspect the finished mesh before solving.</p>
      {preview&&<p role="status">Validated preview: {preview.created_nodes.length} new nodes, {preview.reused_nodes.length} reused nodes, {preview.created_elements.length} elements. Apply is one undoable model edit.</p>}
    </>}
  </DesktopDialog>;
}
