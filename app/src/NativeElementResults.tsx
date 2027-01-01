import type { Project, Result, Selection } from "./model";
import { loadLabels } from "./model";
import { resultConvention } from "./resultExport";

/** Native results at each connected node, never extrapolated stresses. */
export default function NativeElementResults({
  project, result, step, selection, onSelect,
}: {
  project: Project;
  result: Result;
  step: number | Result["steps"][number];
  selection?: Selection | null;
  onSelect?: (s: Selection) => void;
}) {
  const recorded = typeof step === "number" ? result.steps[step] : step;
  const native = recorded?.element_nodal_actions;
  const elements = result.model.elements.filter(e =>
    native && Object.hasOwn(native, e.name) &&
    (e.type === "ShellMITC4" || e.type === "stdBrick"),
  );
  if (!elements.length) return <p className="table-note">No native element nodal actions recorded.</p>;
  const selected = elements.find(e => selection?.kind === "element" && selection.name === e.name);
  const shown = selected ? [selected] : elements;
  return (
    <section aria-label="Native element nodal actions">
      <p className="table-note">{resultConvention.element_nodal_actions}. {result.unit_system}; unscaled.</p>
      <div className="table-scroll">
        <table>
          <thead><tr><th>Element</th><th>Native type</th><th>Connected node</th>
            {loadLabels(project.dimensionality).map(label => <th key={label}>{label}</th>)}
          </tr></thead>
          <tbody>{shown.flatMap(e => e.nodes.map(node =>
            <tr key={JSON.stringify([e.name,node])}
                className={selected ? "selected" : ""}
                onClick={onSelect ? () => onSelect({kind:"element",name:e.name}) : undefined}>
              <td>{e.name}</td><td>{e.type}</td><td>{node}</td>
              {native![e.name][node].map((v,i) => <td className="result-number" key={i}>{Number(v.toPrecision(6))}</td>)}
            </tr>,
          ))}</tbody>
        </table>
      </div>
    </section>
  );
}
