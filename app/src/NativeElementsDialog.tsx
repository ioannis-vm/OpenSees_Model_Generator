import { useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import { validateProject, nextName, type Project } from "./model";

type PropertyDraft = { name:string; e:string; nu:string; thickness:string };
type ElementDraft = { name:string; nodes:string[]; property:string };

export default function NativeElementsDialog({project,onApply,onCancel}:{
  project:Project; onApply:(project:Project)=>void; onCancel:()=>void;
}) {
  const shell=project.dimensionality==="3D Frame";
  const enabled=shell||project.dimensionality==="3D Solid";
  const count=shell?4:8;
  const [properties,setProperties]=useState<PropertyDraft[]>(()=>
    (shell?project.shell_sections??[]:project.solid_materials??[]).map(p=>({
      name:p.name,e:String(p.e_mod),nu:String(p.poisson),
      thickness:"thickness" in p?String(p.thickness):"",
    })));
  const [elements,setElements]=useState<ElementDraft[]>(()=>
    (shell?project.shells??[]:project.bricks??[]).map(e=>({
      name:e.name,nodes:[...e.nodes],property:"section" in e?e.section:e.material,
    })));
  const [error,setError]=useState("");
  const amendProperty=(i:number,patch:Partial<PropertyDraft>)=>setProperties(old=>old.map((p,j)=>j===i?{...p,...patch}:p));
  const amendElement=(i:number,patch:Partial<ElementDraft>)=>setElements(old=>old.map((e,j)=>j===i?{...e,...patch}:e));
  const num=(s:string)=>s.trim()?Number(s):NaN;
  function accept() {
    try {
      if(!enabled)throw Error("Choose a compatible model dimension before defining native elements.");
      const material=properties.map(p=>({name:p.name.trim(),e_mod:num(p.e),poisson:num(p.nu)}));
      const newProject:Project=shell?{...project,
        shell_sections:material.map((p,i)=>({...p,thickness:num(properties[i].thickness)})),
        shells:elements.map(e=>({name:e.name.trim(),nodes:[...e.nodes],section:e.property})),
      }:{...project,solid_materials:material,bricks:elements.map(e=>({name:e.name.trim(),nodes:[...e.nodes],material:e.property}))};
      validateProject(newProject);onApply(newProject);
    } catch(e){setError(e instanceof Error?e.message:String(e));}
  }
  return <DesktopDialog title="Native elements" submitLabel="Apply model edit" onSubmit={accept} onCancel={onCancel} error={error}>
    {!enabled?<p>Native shell elements require a 3D Frame model. Solid bricks require a separate 3D Solid model. Create or open a compatible model first.</p>:<>
      <p>{shell?"ShellMITC4, elastic membrane/plate section, 6 DOFs per node.":"stdBrick, elastic isotropic continuum material, 3 translational DOFs per node."} Use consistent model units ({project.units}), no automatic density, body loads or mesh creation.</p>
      <h3>{shell?"Shell sections":"Solid materials"}</h3>
      {properties.map((p,i)=><fieldset key={i} style={{marginBottom:12}}>
        <legend>Property {i+1}</legend>
        <label>Property name<input aria-label={`Property ${i+1} name`} value={p.name} onChange={e=>{
          const old=p.name, name=e.target.value;amendProperty(i,{name});
          if(properties.filter(x=>x.name===old).length===1)
            setElements(items=>items.map(item=>item.property===old?{...item,property:name}:item));
        }}/></label>
        <label>Young's modulus E<input aria-label={`Property ${i+1} E`} type="number" step="any" value={p.e} onChange={e=>amendProperty(i,{e:e.target.value})}/></label>
        <label>Poisson ratio<input aria-label={`Property ${i+1} Poisson ratio`} type="number" step="any" value={p.nu} onChange={e=>amendProperty(i,{nu:e.target.value})}/></label>
        {shell&&<label>Thickness<input aria-label={`Property ${i+1} thickness`} type="number" step="any" value={p.thickness} onChange={e=>amendProperty(i,{thickness:e.target.value})}/></label>}
        <button type="button" disabled={elements.some(e=>e.property===p.name)} onClick={()=>setProperties(items=>items.filter((_,j)=>j!==i))}>Remove property</button>
      </fieldset>)}
      <button type="button" disabled={properties.length>=256} onClick={()=>setProperties(old=>[...old,{name:nextName(shell?"ShellSection":"SolidMaterial",old.map(p=>p.name)),e:"",nu:"",thickness:""}])}>Add {shell?"shell section":"solid material"}</button>
      <h3>{shell?"Shells":"Bricks"}</h3>
      <p>{shell?"Select four existing distinct nodes in convex planar perimeter order.":"Select eight existing distinct nodes in exact rectangular order: lower (-,-), (+,-), (+,+), (-,+), then matching upper corners. Z must increase."} No nodes are generated or merged.</p>
      {elements.map((item,i)=><fieldset key={i} style={{marginBottom:12}}>
        <legend>Element {i+1}</legend>
        <label>Element name<input aria-label={`Element ${i+1} name`} value={item.name} onChange={e=>amendElement(i,{name:e.target.value})}/></label>
        <label>{shell?"Shell section":"Solid material"}<select aria-label={`Element ${i+1} property`} value={item.property} onChange={e=>amendElement(i,{property:e.target.value})}><option value="">Choose property</option>{properties.map((p,j)=><option key={j}>{p.name}</option>)}</select></label>
        {item.nodes.map((name,j)=><label key={j}>Node {j+1}<select aria-label={`Element ${i+1} node ${j+1}`} value={name} onChange={e=>amendElement(i,{nodes:item.nodes.map((n,k)=>k===j?e.target.value:n)})}>
          <option value="">Choose node</option>{project.nodes.map(n=><option key={n.name} value={n.name}>{n.name} ({n.coordinates.join(", ")})</option>)}
        </select></label>)}
        <button type="button" onClick={()=>setElements(items=>items.filter((_,j)=>j!==i))}>Remove element</button>
      </fieldset>)}
      <button type="button" disabled={!properties.length||project.nodes.length<count||elements.length+project.beams.length>=2000} onClick={()=>setElements(old=>[...old,{name:nextName(shell?"SH":"BR",[...project.beams.map(b=>b.name),...old.map(e=>e.name)]),nodes:Array(count).fill(""),property:properties[0].name}])}>Add {shell?"shell":"brick"}</button>
      <p>Apply validates this complete model and records one reversible edit. Cancel discards the entire draft.</p>
    </>}
  </DesktopDialog>;
}
