import { useEffect, useRef, useState } from "react";
import { type Project, validateProject } from "./model";
import {
  type RevisionInfo,
  type ProjectSnapshot,
  type ModelDiff,
  type RevisionConflict,
  StoreApiError,
  storeStatus,
  listProjects,
  readHead,
  listHistory,
  readRevision,
  createProject,
  commitProject,
  revertProject,
  diffRevisions,
  diffModels,
} from "./projectStore";
import "./versions.css";

type Props = {
  model: Project;
  attached: RevisionInfo | null;
  dirty: boolean;
  onClose: () => void;
  onCommitted: (snapshot: ProjectSnapshot) => void;
  onOpen: (snapshot: ProjectSnapshot, confirmed?: boolean) => boolean;
};

const shortHash = (hash: string) => hash.slice(0, 12);

export default function VersionHistory({
  model,
  attached,
  dirty,
  onClose,
  onCommitted,
  onOpen,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [capability, setCapability] = useState<
    "checking" | "enabled" | "disabled" | "error"
  >("checking");
  const [projects, setProjects] = useState<RevisionInfo[]>([]);
  const [projectId, setProjectId] = useState(attached?.project_id ?? "");
  const [head, setHead] = useState<ProjectSnapshot | null>(null);
  const [revisions, setRevisions] = useState<RevisionInfo[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [before, setBefore] = useState<number | null>(null);
  const [after, setAfter] = useState<number | null>(null);
  const [newId, setNewId] = useState("");
  const [message, setMessage] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [conflict, setConflict] = useState<RevisionConflict | null>(null);
  const [difference, setDifference] = useState<{
    label: string;
    data: ModelDiff;
  } | null>(null);
  const [reading, setReading] = useState(false);
  const [writing, setWriting] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const busy = reading || writing;
  const sameBase = attached?.project_id === projectId;
  const selectedRevision = revisions.find((r) => r.revision === selected);
  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
    return () => {
      if (dialog.current?.open) dialog.current.close();
    };
  }, []);
  useEffect(() => {
    let alive = true;
    void (async () => {
      try {
        const state = await storeStatus();
        if (!alive) return;
        setCapability(state);
        if (state === "enabled") {
          const list = await listProjects();
          if (alive) {
            setProjects(list);
          }
        }
      } catch (e) {
        if (alive) {
          setCapability("error");
          setError(e instanceof Error ? e.message : String(e));
        }
      }
    })();
    return () => {
      alive = false;
    };
  }, [refresh]);
  useEffect(() => {
    if (capability !== "enabled" || !projectId) {
      setHead(null);
      setRevisions([]);
      setSelected(null);
      return;
    }
    let alive = true;
    setReading(true);
    void Promise.all([readHead(projectId), listHistory(projectId)])
      .then(([snapshot, history]) => {
        if (!alive) return;
        setHead(snapshot);
        setRevisions([...history].sort((a, b) => b.revision - a.revision));
        setSelected(snapshot.revision);
        setBefore(
          history.length > 1 ? snapshot.revision - 1 : snapshot.revision,
        );
        setAfter(snapshot.revision);
      })
      .catch((e) => {
        if (alive) {
          setHead(null);
          setRevisions([]);
          setError(e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (alive) setReading(false);
      });
    return () => {
      alive = false;
    };
  }, [capability, projectId, refresh]);

  function clearMessages() {
    setError("");
    setConflict(null);
    setNotice("");
  }
  function report(e: unknown) {
    setError(e instanceof Error ? e.message : String(e));
    setConflict(e instanceof StoreApiError ? e.conflict : null);
  }
  async function operation(action: () => Promise<void>) {
    if (busy) return;
    clearMessages();
    setWriting(true);
    try {
      await action();
    } catch (e) {
      report(e);
    } finally {
      setWriting(false);
    }
  }
  function requireMessage() {
    if (!message.trim())
      throw Error(
        "Enter a revision message before creating, committing or reverting.",
      );
    return message.trim();
  }
  function chooseProject(id: string) {
    clearMessages();
    setDifference(null);
    setHead(null);
    setRevisions([]);
    setSelected(null);
    setProjectId(id);
  }
  function committed(snapshot: ProjectSnapshot, label: string) {
    onCommitted(snapshot);
    setProjectId(snapshot.project_id);
    setMessage("");
    setNewId("");
    setDifference(null);
    setNotice(label + " • revision " + snapshot.revision);
    setRefresh((v) => v + 1);
  }

  const create = () =>
    void operation(async () => {
      validateProject(model);
      const msg = requireMessage();
      const snapshot = await createProject(
        model,
        msg,
        newId.trim() || undefined,
      );
      committed(snapshot, "Created model-only project");
    });
  const commit = () =>
    void operation(async () => {
      if (!attached || !sameBase)
        throw Error("Open this project or a revision before committing.");
      validateProject(model);
      const snapshot = await commitProject(attached, model, requireMessage());
      committed(snapshot, "Committed model revision");
    });
  const open = (revision?: number) =>
    void operation(async () => {
      if (!projectId) throw Error("Choose a project.");
      const snapshot =
        revision === undefined
          ? await readHead(projectId)
          : await readRevision(projectId, revision);
      if (onOpen(snapshot)) {
        setNotice("Opened model revision " + snapshot.revision);
        setDifference(null);
      } else setNotice("Current working model was not replaced.");
    });
  const revert = () =>
    void operation(async () => {
      if (!attached || !sameBase || selected === null)
        throw Error("Open a project and select a historical revision.");
      const msg = requireMessage();
      if (
        !window.confirm(
          "Append a new immutable revision restoring r" +
            selected +
            " in " +
            projectId +
            " and open the restored model? " +
            (dirty
              ? "This will replace unsaved working-model edits; Save JSON first if needed. "
              : "") +
            "Existing revisions will remain unchanged.",
        )
      )
        return;
      const snapshot = await revertProject(attached, selected, msg);
      // User already approved the replacement. A conflict throws before this
      // point, so no local edits are replaced on a rejected compare-and-swap.
      onOpen(snapshot, true);
      setMessage("");
      setDifference(null);
      setNotice(
        "Restored revision " +
          selected +
          " as new revision " +
          snapshot.revision,
      );
      setRefresh((v) => v + 1);
    });
  const compareHistory = () =>
    void operation(async () => {
      if (!projectId || before === null || after === null)
        throw Error("Select two revisions.");
      setDifference({
        label: "Revision " + before + " → " + after,
        data: await diffRevisions(projectId, before, after),
      });
    });
  const compareCurrent = () =>
    void operation(async () => {
      if (!head) throw Error("Choose a stored project first.");
      validateProject(model);
      setDifference({
        label: "Store head r" + head.revision + " → current working model",
        data: await diffModels(head.document, model),
      });
    });

  return (
    <dialog
      ref={dialog}
      className="studio-dialog versions-dialog"
      aria-label="Version history"
      onCancel={(event) => {
        event.preventDefault();
        if (!writing) onClose();
      }}
    >
      <div className="studio-dialog-title">
        <h2>Version history</h2>
        <button
          type="button"
          className="studio-dialog-close"
          aria-label="Close version history"
          disabled={writing}
          onClick={onClose}
        >
          ×
        </button>
      </div>
      <div className="versions-body">
        <div className="version-status">
          <strong>Model-only local revisions</strong>
          <span>
            {attached
              ? "Working base: " +
                attached.project_id +
                " · r" +
                attached.revision
              : "Working model is not attached to a stored project"}
          </span>
          <span className={dirty ? "version-dirty" : ""}>
            {dirty
              ? "Unsaved local model edits"
              : "No unsaved local model edits"}
          </span>
        </div>
        {capability === "checking" && (
          <p>Checking local project-store availability…</p>
        )}
        {capability === "disabled" && (
          <div className="version-help">
            <h3>Project store is not configured</h3>
            <p>
              Save and open JSON works without a revision store. To enable local
              version history, restart Studio with an explicit SQLite path:
            </p>
            <code>
              python -m osmg.app --ui-directory app/dist --project-store
              projects.sqlite
            </code>
            <p>No project data is sent to a remote service.</p>
            <button type="button" onClick={() => setRefresh((v) => v + 1)}>
              Check again
            </button>
          </div>
        )}
        {capability === "error" && (
          <div className="version-help">
            <p>Could not reach the local project store.</p>
            <button type="button" onClick={() => setRefresh((v) => v + 1)}>
              Retry
            </button>
          </div>
        )}
        {capability === "enabled" && (
          <>
            <section className="version-controls">
              <div>
                <h3>Create a model project</h3>
                <label>
                  Project ID (optional)
                  <input
                    aria-label="New project ID"
                    value={newId}
                    disabled={busy}
                    onChange={(e) => setNewId(e.target.value)}
                    placeholder="e.g. office-frame"
                  />
                </label>
                <button
                  type="button"
                  disabled={busy || !message.trim()}
                  onClick={create}
                >
                  Create from current model
                </button>
              </div>
              <div>
                <h3>Browse model projects</h3>
                <label>
                  Stored project
                  <select
                    aria-label="Stored project"
                    value={projectId}
                    disabled={busy}
                    onChange={(e) => chooseProject(e.target.value)}
                  >
                    <option value="">Select a project</option>
                    {projects.map((p) => (
                      <option key={p.project_id} value={p.project_id}>
                        {p.project_id} · r{p.revision}
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  disabled={busy || !projectId}
                  onClick={() => open()}
                >
                  Open head
                </button>{" "}
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    clearMessages();
                    setRefresh((v) => v + 1);
                  }}
                >
                  Refresh history
                </button>
              </div>
              <div>
                <h3>Revision message</h3>
                <label>
                  Describe model changes
                  <input
                    aria-label="Revision message"
                    value={message}
                    disabled={busy}
                    onChange={(e) => setMessage(e.target.value)}
                    placeholder="What changed, and why?"
                  />
                </label>
                <button
                  type="button"
                  className="primary"
                  disabled={busy || !sameBase || !message.trim()}
                  onClick={commit}
                >
                  Commit current model
                </button>
                <small>
                  Explicit action only; results are never committed.
                </small>
              </div>
            </section>
            {head && (
              <section className="versions-history">
                <div className="version-section-heading">
                  <h3>Immutable history · {projectId}</h3>
                  <span>
                    Store head r{head.revision} ·{" "}
                    <code title={head.fingerprint}>
                      {shortHash(head.fingerprint)}
                    </code>
                  </span>
                </div>
                {sameBase && attached!.revision !== head.revision && (
                  <p className="version-alert">
                    Working base r{attached!.revision} is not the current store
                    head r{head.revision}. Any commit still uses your original
                    expected revision and fingerprint; it cannot silently
                    overwrite the head.
                  </p>
                )}
                <div className="version-table">
                  <table>
                    <thead>
                      <tr>
                        <th>Revision</th>
                        <th>Message</th>
                        <th>Created</th>
                        <th>Fingerprint</th>
                      </tr>
                    </thead>
                    <tbody>
                      {revisions.map((revision) => (
                        <tr
                          key={revision.revision}
                          className={
                            selected === revision.revision ? "selected" : ""
                          }
                        >
                          <td>
                            <label>
                              <input
                                type="radio"
                                aria-label={"Revision " + revision.revision}
                                checked={selected === revision.revision}
                                onChange={() => setSelected(revision.revision)}
                                disabled={busy}
                              />{" "}
                              r{revision.revision}
                            </label>
                            {revision.reverted_from_revision !== null && (
                              <small>
                                {" "}
                                ← r{revision.reverted_from_revision}
                              </small>
                            )}
                          </td>
                          <td>{revision.message}</td>
                          <td>{revision.created_at}</td>
                          <td>
                            <code title={revision.fingerprint}>
                              {shortHash(revision.fingerprint)}
                            </code>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="version-actions">
                  <button
                    type="button"
                    disabled={busy || !selectedRevision}
                    onClick={() => open(selected!)}
                  >
                    Open selected revision
                  </button>
                  <button
                    type="button"
                    disabled={
                      busy || !sameBase || !selectedRevision || !message.trim()
                    }
                    onClick={revert}
                  >
                    Revert as new revision
                  </button>
                </div>
                <div className="version-actions">
                  <label>
                    Before{" "}
                    <select
                      aria-label="Diff before revision"
                      value={before ?? ""}
                      disabled={busy}
                      onChange={(e) => setBefore(Number(e.target.value))}
                    >
                      {revisions.map((r) => (
                        <option key={r.revision} value={r.revision}>
                          r{r.revision}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    After{" "}
                    <select
                      aria-label="Diff after revision"
                      value={after ?? ""}
                      disabled={busy}
                      onChange={(e) => setAfter(Number(e.target.value))}
                    >
                      {revisions.map((r) => (
                        <option key={r.revision} value={r.revision}>
                          r{r.revision}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={compareHistory}
                  >
                    Compare revisions
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={compareCurrent}
                  >
                    Compare current to head
                  </button>
                </div>
              </section>
            )}
            {difference && (
              <DiffPanel label={difference.label} diff={difference.data} />
            )}
          </>
        )}
        {error && (
          <div className="version-error" role="alert">
            <strong>
              {conflict ? "Revision conflict" : "Project-store warning"}
            </strong>
            <p>{error}</p>
            {conflict && (
              <p>
                Expected r{conflict.expected_revision} (
                {shortHash(conflict.expected_fingerprint)}), store head r
                {conflict.current_revision} (
                {shortHash(conflict.current_fingerprint)}). Your working model
                and its edits were retained. Refresh history and explicitly open
                a revision or save your working model separately.
              </p>
            )}
          </div>
        )}
        {notice && (
          <div className="version-notice" role="status">
            {notice}
          </div>
        )}
      </div>
      <div className="studio-dialog-actions">
        <span className="versions-footnote">
          Model definitions only · no run history or result retention
        </span>
        <button type="button" disabled={writing} onClick={onClose}>
          Close
        </button>
      </div>
    </dialog>
  );
}

function DiffPanel({ label, diff }: { label: string; diff: ModelDiff }) {
  const changes = Object.entries(diff.collections).filter(
    ([, c]) =>
      Object.keys(c.added).length ||
      Object.keys(c.removed).length ||
      Object.keys(c.changed).length ||
      c.order_changed,
  );
  return (
    <section className="version-diff" aria-label="Model-only diff">
      <h3>Model diff · {label}</h3>
      <p>
        <code title={diff.before_fingerprint}>
          {shortHash(diff.before_fingerprint)}
        </code>{" "}
        →{" "}
        <code title={diff.after_fingerprint}>
          {shortHash(diff.after_fingerprint)}
        </code>
      </p>
      {diff.identical ? (
        <div className="version-notice">Identical model documents.</div>
      ) : (
        <>
          {Object.keys(diff.scalar_changes).length > 0 && (
            <details open>
              <summary>Model properties changed</summary>
              <pre>{JSON.stringify(diff.scalar_changes, null, 2)}</pre>
            </details>
          )}
          {changes.map(([name, c]) => (
            <details key={name} open>
              <summary>
                {name} · +{Object.keys(c.added).length} −
                {Object.keys(c.removed).length} ~{Object.keys(c.changed).length}
                {c.order_changed ? " · order changed" : ""}
              </summary>
              {(["added", "removed", "changed"] as const).map(
                (kind) =>
                  Object.keys(c[kind]).length > 0 && (
                    <div key={kind}>
                      <strong>{kind}</strong>
                      {Object.entries(c[kind]).map(([id, value]) => (
                        <div key={id}>
                          <code>{id}</code>
                          <pre>{JSON.stringify(value, null, 2)}</pre>
                        </div>
                      ))}
                    </div>
                  ),
              )}
            </details>
          ))}
        </>
      )}
    </section>
  );
}
