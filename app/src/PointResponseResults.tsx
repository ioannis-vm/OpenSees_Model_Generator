import { useEffect, useMemo, useState } from "react";
import type { Result, Selection, Step } from "./model";
import { type PointKind, pointComponents, pointLabels, pointPage, pointRows } from "./pointResponses";

export default function PointResponseResults({ result, step, kind, selection, onSelect }: {
  result: Result;
  step: Step;
  kind: PointKind;
  selection?: Selection | null;
  onSelect: (selection: Selection) => void;
}) {
  const rows = useMemo(() => pointRows(step, kind), [step, kind]);
  const selected = selection?.kind === "element" && rows.some(r => r.element === selection.name)
    ? selection.name : null;
  const [onlySelected, setOnlySelected] = useState(false);
  const [requestedPage, setRequestedPage] = useState(0);
  const filter = onlySelected ? selected : null;
  useEffect(() => setRequestedPage(0), [step, kind, filter]);
  useEffect(() => { if (selected === null) setOnlySelected(false); }, [selected]);
  const page = pointPage(rows, requestedPage, filter);
  return <section aria-label={pointLabels[kind]}>
    <p className="table-note">Native one-based integration point numbers. Values use {result.unit_system}; component units are shown below. No averaging or extrapolation.</p>
    <div className="result-tabs">
      <label><input type="checkbox" checked={onlySelected && selected !== null}
        disabled={selected === null} onChange={e => {
          setOnlySelected(e.target.checked);
          setRequestedPage(0);
        }}/> Selected element only</label>
      <span role="status">Rows {page.first}–{page.last} of {page.count} ({page.fullCount} total; CSV exports all)</span>
      <button type="button" disabled={page.page === 0}
        onClick={() => setRequestedPage(page.page - 1)}>Previous page</button>
      <span>Page {page.page + 1} of {page.totalPages}</span>
      <button type="button" disabled={page.page + 1 >= page.totalPages}
        onClick={() => setRequestedPage(page.page + 1)}>Next page</button>
    </div>
    <div className="table-scroll"><table>
      <thead><tr><th>Element</th><th>Point</th>
        {pointComponents[kind].map(c => <th key={c.name}>{c.name}<br/><small>{c.unit}</small></th>)}
      </tr></thead>
      <tbody>{page.rows.map(row => <tr key={JSON.stringify([row.element,row.point])}
        className={selected === row.element ? "selected" : ""}
        onClick={() => onSelect({kind:"element",name:row.element})}>
        <td>{row.element}</td><td>{row.point}</td>
        {row.values.map((v,i) => <td key={i} className="result-number">{Number(v.toPrecision(6))}</td>)}
      </tr>)}</tbody>
    </table></div>
  </section>;
}
