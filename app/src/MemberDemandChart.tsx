import { useMemo, useState } from "react";
import type { CSSProperties } from "react";
import {
  componentLabels, demandCurve, demandUnits, formatDemand, isMemberDemandResponse,
} from "./memberDemand";
import type { CurvePoint, ForceComponent, MemberDemandResponse } from "./memberDemand";
import "./MemberDemandChart.css";

export type { ForceComponent, MemberDemandResponse } from "./memberDemand";
export { isMemberDemandResponse } from "./memberDemand";
export type MemberDemandChartProps = {
  data: MemberDemandResponse;
  component?: ForceComponent;
  onComponentChange?: (component: ForceComponent) => void;
};

const SIZE = { width: 820, height: 318, left: 91, right: 24, top: 27, bottom: 59 };
const PLOT = {
  width: SIZE.width - SIZE.left - SIZE.right,
  height: SIZE.height - SIZE.top - SIZE.bottom,
};
const positionLabel = (point: CurvePoint, normalized: boolean, distanceUnit: string) =>
  normalized ? "station " + formatDemand(point.station) : formatDemand(point.distance) + " " + distanceUnit;

function ForceDiagram({data, component, normalized}: {
  data: MemberDemandResponse; component: ForceComponent; normalized: boolean;
}) {
  const curve = useMemo(() => demandCurve(data, component), [data, component]);
  const units = demandUnits(data.unit_system, component);
  const [focused, setFocused] = useState<number | null>(null);
  const actualScale = Math.max(...curve.map(p => Math.abs(p.value)), 0);
  const magnitude = actualScale || 1;
  const normalizedValues = curve.map(p => p.value / magnitude);
  const minimum = Math.min(0, ...normalizedValues), maximum = Math.max(0, ...normalizedValues);
  const spread = maximum - minimum || 2;
  const low = actualScale === 0 ? -1 : minimum - spread * 0.08;
  const high = actualScale === 0 ? 1 : maximum + spread * 0.08;
  const x = (station: number) => SIZE.left + station * PLOT.width;
  const yNormalized = (value: number) => SIZE.top + (high - value) / (high - low) * PLOT.height;
  const y = (value: number) => yNormalized(value / magnitude);
  const base = y(0);
  const xTicks = [0, 0.25, 0.5, 0.75, 1];
  const normalizedTicks = [minimum, minimum + (maximum - minimum) * 0.25,
    minimum + (maximum - minimum) * 0.5, minimum + (maximum - minimum) * 0.75, maximum, 0];
  const minimumTickGap = (maximum - minimum) * 0.045;
  const nonzeroTicks = [...new Set(normalizedTicks)].sort((a,b)=>a-b)
    .filter(t => Math.abs(t) > minimumTickGap)
    .filter((value, index, list) => index === 0 || Math.abs(value - list[index-1]) > minimumTickGap);
  // Preserve an exact zero axis label even if a native end action has
  // round-off at a magnitude such as 2e-16. Actual extrema remain unchanged.
  const yTicks = actualScale === 0 ? [-1, 0, 1] : [...nonzeroTicks, 0].sort((a,b)=>a-b);
  const path = curve.map((p, i) => `${i ? "L" : "M"} ${x(p.station)} ${y(p.value)}`).join(" ");
  const area = curve.length > 1 ? `M ${x(curve[0].station)} ${base} ${curve.map(p=>`L ${x(p.station)} ${y(p.value)}`).join(" ")} L ${x(curve[curve.length-1].station)} ${base} Z` : "";
  const highlighted = focused === null ? null : curve[focused];
  const hovered = highlighted ? `${formatDemand(highlighted.value,true)} ${units.demand} · ${positionLabel(highlighted,normalized,units.distance)}` : null;
  return <div className="md-diagram">
    <svg className="md-svg" viewBox={`0 0 ${SIZE.width} ${SIZE.height}`} role="img"
      aria-label={`${component} demand versus ${normalized ? "normalized member station" : "distance from end i"}; exact minimum and maximum marked`}>
      <rect x={SIZE.left} y={SIZE.top} width={PLOT.width} height={PLOT.height} fill="#fff" stroke="#dbe4eb" />
      {xTicks.map(t => <g key={t}>
        <line x1={x(t)} x2={x(t)} y1={SIZE.top} y2={SIZE.top+PLOT.height} className="md-grid"/>
        <text x={x(t)} y={SIZE.top+PLOT.height+19} className="md-tick" textAnchor="middle">{formatDemand(normalized?t:t*data.member_length)}</text>
      </g>)}
      {yTicks.map(t=><g key={t}>
        <line x1={SIZE.left} x2={SIZE.left+PLOT.width} y1={yNormalized(t)} y2={yNormalized(t)} className="md-grid" />
        <text x={SIZE.left-7} y={yNormalized(t)+4} className="md-tick" textAnchor="end">{formatDemand(t*magnitude)}</text>
      </g>)}
      <line data-zero-line="true" x1={SIZE.left} x2={SIZE.left+PLOT.width} y1={base} y2={base} className="md-zero-line" />
      {area && <path d={area} fill="#147d9c19" />}
      {curve.length > 1 && <path d={path} fill="none" className="md-curve" />}
      {curve.map((point,index)=>{
        const isExtreme=point.minimum||point.maximum;
        const label=`${point.minimum && point.maximum ? "Exact min/max" : point.minimum ? "Exact min" : point.maximum ? "Exact max" : "Sample"}: ${formatDemand(point.value,true)} ${units.demand}; station ${formatDemand(point.station)}, distance ${formatDemand(point.distance)} ${units.distance}`;
        const color=point.minimum&&!point.maximum?"#bd6c25":point.maximum?"#047e78":"#166b92";
        return <g key={point.station} data-extreme={point.minimum&&point.maximum?"min-max":point.minimum?"min":point.maximum?"max":undefined}
          tabIndex={isExtreme?0:undefined} aria-label={label}
          onMouseEnter={()=>setFocused(index)} onMouseLeave={()=>setFocused(null)}
          onFocus={()=>setFocused(index)} onBlur={()=>setFocused(null)}>
          <title>{label}</title>
          <circle cx={x(point.station)} cy={y(point.value)} r={isExtreme?8:7} fill="transparent" />
          {point.minimum&&!point.maximum
            ? <rect x={x(point.station)-4.5} y={y(point.value)-4.5} width="9" height="9" fill={color} stroke="white" strokeWidth="1.3" />
            : <circle cx={x(point.station)} cy={y(point.value)} r={isExtreme||focused===index?5:2.2} fill={color} stroke={isExtreme?"white":color} strokeWidth={isExtreme?1.4:0.5} />}
        </g>;
      })}
      <text x={SIZE.left} y={SIZE.top+PLOT.height+37} className="md-end">i · start</text>
      <text x={SIZE.left+PLOT.width} y={SIZE.top+PLOT.height+37} textAnchor="end" className="md-end">j · end</text>
      <text x={SIZE.left+PLOT.width/2} y={SIZE.height-9} textAnchor="middle" className="md-axis-title">
        {normalized?"Normalized station (0–1)":`Distance from i (${units.distance})`}
      </text>
      <text transform={`translate(15 ${SIZE.top+PLOT.height/2}) rotate(-90)`} textAnchor="middle" className="md-axis-title">
        {component} ({units.demand})
      </text>
    </svg>
    <div className="md-chart-caption">
      <span className="md-key"><i className="md-key-line"/> sampled section force</span>
      <span className="md-key"><i className="md-key-max"/> exact maximum</span>
      <span className="md-key"><i className="md-key-min"/> exact minimum</span>
      <span className="md-hover" role="status">{hovered??"Hover a sample or focus an extrema marker to inspect its signed action and station."}</span>
    </div>
    {curve.length<2 && <p className="md-note">Only one distinct station was returned; no line has been fabricated.</p>}
  </div>;
}

export default function MemberDemandChart({data,component,onComponentChange}: MemberDemandChartProps) {
  const [localComponent,setLocalComponent] = useState<ForceComponent>("Mz");
  const [normalized,setNormalized] = useState(false);
  if (!isMemberDemandResponse(data)) return <section className="md-card" role="alert">
    <strong>Member demand diagram unavailable</strong><p>The response is incomplete, inconsistent, or outside the supported native linear uniform-member method. No curve is displayed.</p>
  </section>;
  const current = data.components.includes(component??localComponent)
    ? (component??localComponent) : data.components.includes("Mz")?"Mz":data.components[0];
  const extrema=data.extrema[current]!;
  const units=demandUnits(data.unit_system,current);
  function change(value:ForceComponent){
    setLocalComponent(value);onComponentChange?.(value);
  }
  const stationText=(s:number,d:number)=>`s = ${formatDemand(s)} · ${formatDemand(d)} ${units.distance} from i`;
  const details: CSSProperties={fontVariantNumeric:"tabular-nums"};
  return <section className="md-card" aria-label="Selected member demand diagram">
    <header className="md-header">
      <div><div className="md-eyebrow">SHOW MEMBER FORCES · LOCAL SECTION CUT</div>
        <h3>{data.member} <span className="md-header-sub">/ {data.case_name}</span></h3></div>
      <span className="md-native">Native-derived · no re-solve</span>
    </header>
    <div className="md-source">
      <span>Step <b>{data.step_number}</b> · load factor <b>{formatDemand(data.load_factor)}</b></span>
      <span>Length <b>{formatDemand(data.member_length)} {units.distance}</b></span>
      <span>Declared units <b>{data.unit_system}</b></span>
    </div>
    <div className="md-controls">
      <label>Force / moment component
        <select aria-label="Force or moment component" value={current}
          onChange={event=>change(event.target.value as ForceComponent)}>
          {data.components.map(c=><option key={c} value={c}>{c} — {componentLabels[c]}</option>)}
        </select>
      </label>
      <fieldset><legend>Horizontal axis</legend>
        <div className="md-segmented">
          <button type="button" aria-pressed={!normalized} onClick={()=>setNormalized(false)}>Distance</button>
          <button type="button" aria-pressed={normalized} onClick={()=>setNormalized(true)}>Station 0–1</button>
        </div>
      </fieldset>
    </div>
    <div className="md-extrema" style={details}>
      <div className="md-extreme md-min"><span>EXACT MINIMUM</span><strong data-testid="demand-min" title={String(extrema.min)}>{formatDemand(extrema.min,true)} <small>{units.demand}</small></strong><p title={`station=${extrema.min_station}; distance=${extrema.min_distance}`}>{stationText(extrema.min_station,extrema.min_distance)}</p></div>
      <div className="md-extreme md-max"><span>EXACT MAXIMUM</span><strong data-testid="demand-max" title={String(extrema.max)}>{formatDemand(extrema.max,true)} <small>{units.demand}</small></strong><p title={`station=${extrema.max_station}; distance=${extrema.max_distance}`}>{stationText(extrema.max_station,extrema.max_distance)}</p></div>
    </div>
    <ForceDiagram key={`${data.run_id}:${data.member}:${data.step_number}:${current}`} data={data} component={current} normalized={normalized}/>
    <p className="md-note">Polyline through returned section samples and analytical extrema only; straight segments are display interpolation. Extrema can govern between sampled stations. Values are rounded for display; extrema cards retain the returned numbers in their tooltips.</p>
    <details className="md-trace">
      <summary>Sign convention, source and scope</summary>
      <p>{data.convention}</p>
      <dl><dt>Method</dt><dd>Linear elastic member with known uniform load; derived from recorded native converged end actions.</dd>
        <dt>Local uniform load</dt><dd>{data.local_uniform_load.map(v=>formatDemand(v,true)).join(", ")} (model force / length)</dd>
        <dt>Run ID</dt><dd>{data.run_id}</dd><dt>Input fingerprint</dt><dd title={data.input_sha256}>{data.input_sha256}</dd></dl>
      <p>Section-force resultants only. No stress recovery, nonlinear demand prediction, capacity checks or design checks.</p>
    </details>
  </section>;
}
