/** Translational eigenvector illustration, deliberately not a physical deformation plot. */
import { useState } from "react";
import { axes, type Project } from "./model";

export function ModeShapeDiagram({ project, vectors }: {
  project: Project;
  vectors: Record<string, number[]>;
}) {
  const axisNames = axes(project.dimensionality);
  const [plane, setPlane] = useState(project.dimensionality === "2D Frame" ? "0,1" : "0,2");
  const [i, j] = plane.split(",").map(Number);
  const xy = project.nodes.map(n => [n.coordinates[i], n.coordinates[j]]);
  const lo = [Math.min(...xy.map(p => p[0])), Math.min(...xy.map(p => p[1]))];
  const hi = [Math.max(...xy.map(p => p[0])), Math.max(...xy.map(p => p[1]))];
  const extent = Math.max(hi[0] - lo[0], hi[1] - lo[1]);
  const peak = Math.max(...project.nodes.map(n => Math.hypot(vectors[n.name][i], vectors[n.name][j])));
  // Scale projected translations to 15% of the projected model extent.
  // Divide before multiplying to avoid overflow for very large/small eigenvectors.
  const usable = extent > 0 && Number.isFinite(extent) && Number.isFinite(peak);
  const base = new Map(project.nodes.map(n => [n.name, n.coordinates]));
  function point(node: string, displaced: boolean): [number,number] {
    const p = base.get(node)!;
    const delta = vectors[node];
    const ux = displaced && peak > 0 ? delta[i] / peak * .15 : 0;
    const uy = displaced && peak > 0 ? delta[j] / peak * .15 : 0;
    return [
      200 + 200 * ((p[i] - lo[0]) / extent - (hi[0] - lo[0]) / extent / 2 + ux),
      150 - 200 * ((p[j] - lo[1]) / extent - (hi[1] - lo[1]) / extent / 2 + uy),
    ];
  }
  return <figure className="dynamic-mode-diagram">
    {axisNames.length === 3 && <label>Projection <select aria-label="Mode shape projection" value={plane} onChange={e=>setPlane(e.target.value)}>
      <option value="0,2">XZ</option><option value="1,2">YZ</option><option value="0,1">XY</option>
    </select></label>}
    {usable ? <svg role="img" aria-label="Normalized modal translation diagram" viewBox="0 0 400 300">
      <g stroke="#8394a1" strokeWidth="1.5" strokeDasharray="5 4">{project.beams.map(b=>{
        const [x1,y1]=point(b.start,false),[x2,y2]=point(b.end,false);
        return <line key={b.name} {...{x1,y1,x2,y2}}/>;
      })}</g>
      <g stroke="#0d847d" fill="#0d847d" strokeWidth="2">{project.beams.map(b=>{
        const [x1,y1]=point(b.start,true),[x2,y2]=point(b.end,true);
        return <line key={b.name} {...{x1,y1,x2,y2}}/>;
      })}
      {project.nodes.map(n=>{
        const [cx,cy]=point(n.name,true); return <circle key={n.name} cx={cx} cy={cy} r="2.5"/>;
      })}</g>
      <g stroke="#63768a" fill="#63768a" fontSize="12"><line x1="22" x2="55" y1="275" y2="275"/><line x1="22" x2="22" y1="275" y2="242"/><text x="60" y="279" stroke="none">{axisNames[i]}</text><text x="17" y="237" stroke="none">{axisNames[j]}</text></g>
    </svg> : <p>Projected model geometry has no finite extent; use the eigenvector table.</p>}
    <figcaption className="table-note">Dashed: original members. Green: normalized modal translations with straight chord connections, not element curvature. {peak>0 ? "Peak projected modal translation shown at 15% of projected model extent." : "No translation in this projection."} Arbitrary eigenvector sign; rotations omitted from the sketch. Not a physical deformation plot.</figcaption>
  </figure>;
}
