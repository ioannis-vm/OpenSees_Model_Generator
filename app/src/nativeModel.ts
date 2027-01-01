import type { Project } from "./model";

export const hasNativeElements = (p: Project) => !!(p.shells?.length || p.bricks?.length);
export const hasNativeProperties = (p: Project) => !!(p.shell_sections?.length || p.solid_materials?.length);
export const nativeElementNodeReferences = (p: Project, node: string) =>
  [...(p.shells ?? []), ...(p.bricks ?? [])].filter(e=>e.nodes.includes(node)).map(e=>e.name);
const goodName = (s: unknown): s is string => typeof s === "string" && s === s.trim() &&
  !!s.length && s.length<=80 && !/[<>:"/\\|?*\x00-\x1f\x7f]/.test(s);
const positive = (v: unknown) => typeof v==="number" && Number.isFinite(v) && v>0;
const poisson = (v: unknown) => typeof v==="number" && Number.isFinite(v) && v>-1 && v<0.5;
const sub = (a:number[],b:number[])=>a.map((x,i)=>x-b[i]);
const dot = (a:number[],b:number[])=>a.reduce((s,x,i)=>s+x*b[i],0);
const cross = (a:number[],b:number[])=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function validateShell(points:number[][]) {
  const scale=Math.max(...points.flatMap(a=>sub(a,points[0]).map(Math.abs)));
  if (!(scale>0) || !Number.isFinite(scale)) throw Error("Shell requires finite nondegenerate geometry.");
  const r=points.map(a=>sub(a,points[0]).map(x=>x/scale));
  const n=cross(sub(r[1],r[0]),sub(r[2],r[1]));
  const length=Math.hypot(...n);
  if (!(length>1e-10) || Math.abs(dot(n,r[3]))>1e-10*length)
    throw Error("Shell must be planar and nondegenerate.");
  for(let i=0;i<4;i++) {
    const a=sub(r[(i+1)%4],r[i]), b=sub(r[(i+2)%4],r[(i+1)%4]);
    if (!(dot(cross(a,b),n)>1e-10*length)) throw Error("Shell nodes must follow a strictly convex perimeter.");
  }
}
function validateBrick(points:number[][]) {
  const [a,b,c,d,e,f,g,h]=points;
  const x0=a[0],y0=a[1],z0=a[2],x1=b[0],y1=d[1],z1=e[2];
  if (![x1-x0,y1-y0,z1-z0].every(positive)) throw Error("Brick requires positive X, Y, Z spans.");
  const expected=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                  [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]];
  if (points.some((point,i)=>point.some((v,j)=>v!==expected[i][j])))
    throw Error("Brick requires exact axis-aligned corners in lower/upper +X,+Y perimeter order.");
}
export function validateNativeModel(p:Project,coordinates:Map<string,number[]>) {
  const lists=[p.shell_sections,p.shells,p.solid_materials,p.bricks];
  if(lists.some(l=>l!==undefined&&!Array.isArray(l))) throw Error("Native model collections must be arrays.");
  const shellSections=p.shell_sections??[], solids=p.solid_materials??[], shells=p.shells??[],bricks=p.bricks??[];
  if ((shellSections.length||shells.length)&&p.dimensionality!=="3D Frame") throw Error("Shells require a 3D Frame model.");
  if ((solids.length||bricks.length)&&p.dimensionality!=="3D Solid") throw Error("Bricks require a 3D Solid model.");
  if (p.dimensionality==="3D Solid"&&(p.sections.length||p.beams.length)) throw Error("Solid models cannot contain frame sections or beams.");
  if(shellSections.length>256||solids.length>256||shells.length+bricks.length+p.beams.length>2000) throw Error("Native element or property limit exceeded.");
  for(const properties of [shellSections, solids]){
    if(properties.some(s=>!s||!goodName(s.name)||!positive(s.e_mod)||!poisson(s.poisson)) ||
       new Set(properties.map(s=>s.name)).size!==properties.length)
      throw Error("Native property names must be unique; E > 0 and -1 < Poisson ratio < 0.5.");
  }
  if(shellSections.some(s=>!positive(s.thickness)||Object.keys(s).some(k=>!["name","e_mod","poisson","thickness"].includes(k)))||
     solids.some(s=>Object.keys(s).some(k=>!["name","e_mod","poisson"].includes(k))))
    throw Error("Invalid native property definition; shell thickness must be positive.");
  const elementNames=new Set(p.beams.map(b=>b.name)),connectivity=new Set<string>();
  for (const [element,shell] of [...shells.map(e=>[e,true] as const),...bricks.map(e=>[e,false] as const)]) {
    if(!element || typeof element!=="object") throw Error("Invalid native element definition.");
    const props=shell?shellSections:solids;
    const property=shell&&"section" in element?element.section:!shell&&"material" in element?element.material:undefined;
    if (!element || !goodName(element.name)||elementNames.has(element.name)||
      !Array.isArray(element.nodes)||element.nodes.length!==(shell?4:8) ||
      new Set(element.nodes).size!==element.nodes.length ||
      element.nodes.some(n=>!coordinates.has(n)) ||
      !props.some(x=>x.name===property)||
      Object.keys(element).some(k=>!["name","nodes",shell?"section":"material"].includes(k)))
      throw Error("Invalid or duplicate native element name, property, or connectivity.");
    elementNames.add(element.name);
    const key=JSON.stringify([...element.nodes].sort());
    if(connectivity.has(key)) throw Error("Duplicate native element connectivity.");
    connectivity.add(key);
    const points=element.nodes.map(n=>coordinates.get(n)!);
    if(shell)validateShell(points);else validateBrick(points);
  }
}
