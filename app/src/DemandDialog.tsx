/** Fetch native-derived signed section demands for one actual converged step. */
import { useEffect, useRef, useState } from "react";
import type { Result } from "./model";
import type { ProjectDocument } from "./projectDocument";
import MemberDemandChart, {
  isMemberDemandResponse,
  type MemberDemandResponse,
} from "./MemberDemandChart";

export default function DemandDialog({
  document,
  result,
  member,
  stepIndex,
  onClose,
}: {
  document: ProjectDocument;
  result: Result;
  member: string;
  stepIndex: number;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [data, setData] = useState<MemberDemandResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const beam = document.project.beams.find((b) => b.name === member);
  const provenance = result.provenance;
  const native = result.steps[stepIndex]?.member_forces?.[member];
  const unavailable = !beam
    ? "Member is unavailable in this model."
    : (beam.transf_type ?? "Linear") !== "Linear"
      ? "Derived section cuts are unavailable for non-Linear member transformations. Native nodal-end resisting actions and nodal results remain available."
      : !provenance
        ? "This backend did not return solver provenance; a traceable section diagram cannot be derived."
        : !native
          ? "This member has no native nodal-end action record at the selected step."
          : "";
  const stepNumber = stepIndex + 1,
    loadFactor = stepNumber / document.analysis.steps;
  function requestPayload() {
    return {
      request: {
        ...document.project,
        case_name: document.analysis.caseName,
        steps: document.analysis.steps,
      },
      provenance,
      member,
      step_number: stepNumber,
      load_factor: loadFactor,
      end_actions: native,
    };
  }
  useEffect(() => {
    const node = ref.current;
    if (node && !node.open) node.showModal();
    return () => {
      if (node?.open) node.close();
    };
  }, []);
  useEffect(() => {
    setData(null);
    setError("");
    if (unavailable) {
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    void (async () => {
      try {
        const response = await fetch("/api/member-demands", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(requestPayload()),
          signal: controller.signal,
        });
        const payload: unknown = await response.json();
        if (controller.signal.aborted) return;
        if (!response.ok) {
          const detail =
            payload && typeof payload === "object" && "detail" in payload
              ? payload.detail
              : "Member demand request failed.";
          throw Error(
            Array.isArray(detail)
              ? detail.map((d) => d?.msg ?? String(d)).join(" · ")
              : typeof detail === "string"
                ? detail
                : JSON.stringify(detail),
          );
        }
        if (!isMemberDemandResponse(payload))
          throw Error("Invalid or incomplete native-derived section response.");
        if (
          payload.member !== member ||
          payload.case_name !== document.analysis.caseName ||
          payload.step_number !== stepNumber ||
          payload.run_id !== provenance?.run_id ||
          payload.input_sha256 !== provenance.input_sha256 ||
          payload.unit_system !== document.project.units ||
          Math.abs(payload.load_factor - loadFactor) > 1e-8
        )
          throw Error(
            "Section demand response does not match the selected converged model and step.",
          );
        setData(payload);
      } catch (e) {
        if (!controller.signal.aborted)
          setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    })();
    return () => controller.abort();
    // All inputs are immutable model/result snapshots while this modal is open.
  }, [document, result, member, stepIndex, unavailable]);
  function save() {
    if (!data) return;
    const text = JSON.stringify(
      {
        format: "osmg-studio-member-demand",
        version: 1,
        request: requestPayload(),
        response: data,
      },
      null,
      2,
    );
    const url = URL.createObjectURL(
      new Blob([text], { type: "application/json" }),
    );
    const a = window.document.createElement("a");
    a.href = url;
    a.download =
      (member.replace(/[^a-z0-9-]+/gi, "_") || "member") +
      "_step" +
      stepNumber +
      ".osmg-demand.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <dialog
      ref={ref}
      className="studio-dialog demand-dialog"
      aria-label="Member demand diagram"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="studio-dialog-title">
        <h2>Show member forces · {member}</h2>
        <button
          type="button"
          className="studio-dialog-close"
          aria-label="Close member diagram"
          onClick={onClose}
        >
          ×
        </button>
      </div>
      <div className="demand-dialog-body">
        {unavailable ? (
          <div className="demand-unavailable" role="status">
            <strong>Member demand diagram unavailable</strong>
            <p>{unavailable}</p>
          </div>
        ) : loading ? (
          <p role="status">
            Deriving section demands from the converged native step…
          </p>
        ) : error ? (
          <div className="demand-unavailable" role="alert">
            <strong>Member demand diagram unavailable</strong>
            <p>{error}</p>
            <p>No curve is displayed.</p>
          </div>
        ) : data ? (
          <MemberDemandChart data={data} />
        ) : null}
      </div>
      <div className="studio-dialog-actions">
        <span className="versions-footnote">
          Native-derived linear uniform-member section cuts · not design checks
        </span>
        <button type="button" disabled={!data} onClick={save}>
          Export demand JSON
        </button>
        <button type="button" onClick={onClose}>
          Close
        </button>
      </div>
    </dialog>
  );
}
