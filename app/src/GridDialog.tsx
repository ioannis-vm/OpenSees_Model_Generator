import { useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import { axes, validateProject, type Project, type ReferenceGrid } from "./model";

export default function GridDialog({project,onAccept,onCancel}: {
  project: Project;
  onAccept: (project: Project) => void;
  onCancel: () => void;
}) {
  const [draft,setDraft] = useState(Object.fromEntries(axes(project.dimensionality).map(axis =>
    [axis, (project.reference_grids?.find(g=>g.axis===axis)?.lines ?? []).map(line=>line.name+","+line.coordinate).join("\n")])));
  const [error,setError] = useState("");
  function apply() {
    try {
      const reference_grids:ReferenceGrid[] = [];
      for (const axis of axes(project.dimensionality)) {
        const rows=draft[axis].split(/\r?\n/).filter(row=>row.trim());
        if (!rows.length) continue;
        const lines=rows.map(row=>{
          const separator=row.lastIndexOf(",");
          const parts=separator<0?[]:[row.slice(0,separator),row.slice(separator+1)];
          if(parts.length!==2 || !parts[0].trim() || !parts[1].trim())
            throw Error("Enter one name,coordinate pair on each line.");
          return {name:parts[0].trim(),coordinate:Number(parts[1])};
        });
        reference_grids.push({axis:axis as ReferenceGrid["axis"],lines});
      }
      const next={...project,reference_grids};
      validateProject(next);
      onAccept(next);
    } catch(e) { setError(e instanceof Error?e.message:String(e)); }
  }
  return <DesktopDialog title="Named reference grids" onSubmit={apply} onCancel={onCancel} error={error}>
    <p>Construction datums in model length units. Enter named increasing coordinates (one name,coordinate per line). Blank axes keep the uniform grid. These datums never move geometry, restrain nodes, generate loads or define stories for analysis.</p>
    {axes(project.dimensionality).map(axis=><label key={axis} style={{display:"block",marginBottom:8}}>
      {axis} {axis==="Z"?"levels":"grid lines"}
      <textarea aria-label={axis+" reference grid"} rows={5} style={{display:"block",width:"100%"}} value={draft[axis]} onChange={e=>setDraft(old=>({...old,[axis]:e.target.value}))}/>
    </label>)}
    <p>In drawing mode, named grid lines replace the uniform snap interval on their axis. Endpoint/midpoint snaps and exact typed lengths retain priority. Turn Grid snap off for free placement.</p>
  </DesktopDialog>;
}
