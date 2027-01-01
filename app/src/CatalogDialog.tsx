import { useEffect, useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import { validateProject, type Project, type Section } from "./model";

const recognizedUnits = ["lb-in", "lb-ft", "kip-in", "kip-ft", "N-m", "kN-m"];

type Preview = { source: string; shape: string; section: Section };

export default function CatalogDialog({
  project,
  onAccept,
  onCancel,
}: {
  project: Project;
  onAccept: (section: Section) => void;
  onCancel: () => void;
}) {
  const supported = recognizedUnits.includes(project.units);
  const [source, setSource] = useState("");
  const [shapes, setShapes] = useState<string[]>([]);
  const [shape, setShape] = useState("");
  const [name, setName] = useState("");
  const [e, setE] = useState("");
  const [g, setG] = useState("");
  const [axis, setAxis] = useState("");
  const [error, setError] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState(false);
  const key = JSON.stringify([shape, name, e, g, axis, project.units]);
  const [previewKey, setPreviewKey] = useState("");
  const displayed = previewKey === key ? preview : null;

  useEffect(() => {
    const controller = new AbortController();
    if (supported) {
      fetch("/api/section-catalog", {signal: controller.signal})
        .then(async (r) => {
          if (!r.ok) throw Error("Could not load the bundled W-shape catalog.");
          return r.json();
        })
        .then((data) => {
          if (typeof data.source !== "string" || !Array.isArray(data.shapes) ||
              !data.shapes.every((x: unknown) => typeof x === "string"))
            throw Error("Invalid catalog response.");
          setSource(data.source);
          setShapes(data.shapes);
        })
        .catch((err: unknown) => {
          if (!controller.signal.aborted) setError(String(err));
        });
    }
    return () => controller.abort();
  }, [supported]);

  function validateDraft() {
    if (!supported) throw Error("A supported explicit model unit system is required.");
    if (!shapes.includes(shape)) throw Error("Select an exact bundled W-shape label.");
    if (!name.trim() || project.sections.some((s) => s.name === name.trim()))
      throw Error("Enter a new unique section name.");
    if (!e.trim() || !g.trim() || !Number.isFinite(Number(e)) ||
        !Number.isFinite(Number(g)) || Number(e) <= 0 || Number(g) <= 0)
      throw Error("Enter positive E and G values in the declared model units.");
    if (axis !== "local_y" && axis !== "local_z")
      throw Error("Select the native principal major axis explicitly.");
  }

  async function requestPreview() {
    setError("");
    setPreview(null);
    try {
      validateDraft();
      setBusy(true);
      const response = await fetch("/api/section-catalog/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          shape, name: name.trim(), units: project.units,
          e_mod: Number(e), g_mod: Number(g), major_axis: axis,
        }),
      });
      if (!response.ok) throw Error("The section settings were rejected by the catalog API.");
      const data = await response.json() as Preview;
      if (data.shape !== shape || data.section.name !== name.trim() ||
          data.section.e_mod !== Number(e) || data.section.g_mod !== Number(g))
        throw Error("Preview response does not match the requested section.");
      validateProject({...project, sections: [...project.sections, data.section]});
      setPreview(data);
      setPreviewKey(key);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function accept() {
    try {
      validateDraft();
      if (busy || !displayed) throw Error("Preview the current properties before accepting.");
      validateProject({...project, sections: [...project.sections, displayed.section]});
      onAccept(displayed.section);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <DesktopDialog title="Import W-shape from catalog" onCancel={onCancel}
      onSubmit={accept} error={error}>
      <p>Historical W-shape geometry only. No material grade, design check, or automatic self-weight load.</p>
      <p>{source}</p>
      <p>Model units: <strong>{project.units}</strong>. E and G are force / length².</p>
      {!supported ? (
        <p role="alert">Catalog import requires model units lb-in, lb-ft, kip-in, kip-ft, N-m or kN-m. It does not infer or change units.</p>
      ) : (
        <>
          <label className="studio-dialog-field">Catalog shape <select value={shape} onChange={(event) => setShape(event.target.value)} disabled={busy}>
            <option value="">Select exact shape…</option>
            {shapes.map((s) => <option key={s}>{s}</option>)}
          </select></label>
          <label className="studio-dialog-field">New section name <input value={name} onChange={(event) => setName(event.target.value)} disabled={busy} /></label>
          <label className="studio-dialog-field">Young modulus E <input type="number" value={e} onChange={(event) => setE(event.target.value)} disabled={busy} /></label>
          <label className="studio-dialog-field">Shear modulus G <input type="number" value={g} onChange={(event) => setG(event.target.value)} disabled={busy} /></label>
          <label className="studio-dialog-field">Major inertia axis <select value={axis} onChange={(event) => setAxis(event.target.value)} disabled={busy}>
            <option value="">Select axis…</option>
            <option value="local_z">Native local z (2D bending inertia)</option>
            <option value="local_y">Native local y (2D weak-axis bending)</option>
          </select></label>
          <button type="button" disabled={busy || !shapes.length} onClick={() => void requestPreview()}>Preview properties</button>
          {displayed && (
            <div aria-label="Converted section properties">
              <p>Exact shape: {displayed.shape}. Model-unit properties:</p>
              <dl style={{display:"grid",gridTemplateColumns:"2fr 1fr",gap:"4px 12px",margin:0}}>
                <dt>Area (length²)</dt><dd>{displayed.section.area}</dd>
                <dt>Native Iz (length⁴)</dt><dd>{displayed.section.inertia}</dd>
                <dt>Native Iy (length⁴)</dt><dd>{displayed.section.i_y}</dd>
                <dt>Torsional J (length⁴)</dt><dd>{displayed.section.j_mod}</dd>
                <dt>Catalog weight (force / length, informational)</dt><dd>{displayed.section.weight_per_length}</dd>
              </dl>
            </div>
          )}
        </>
      )}
    </DesktopDialog>
  );
}
