/** Ephemeral case-batch execution response; not part of the model document. */
import { type Project, type Result, isResult } from "./model";
import { makeDocument } from "./projectDocument";
import { validateAnalysisResponse } from "./resultExport";

export type BatchOptions = { caseNames: string[]; steps: number; jobs: 1 | 2 };
export type BatchSuccess = {
  case_name: string;
  input_sha256: string;
  status: "succeeded";
  run_id: string;
  result: Result;
};
export type BatchFailure = {
  case_name: string;
  input_sha256: string;
  status: "failed";
  error: { kind: string; message: string };
};
export type BatchCase = BatchSuccess | BatchFailure;
export type CaseBatchResponse = {
  format: "osmg-studio-case-batch";
  version: 1;
  status: "succeeded" | "partial" | "failed";
  model_sha256: string;
  unit_system: string;
  requested: { cases: string[]; steps: number; jobs: 1 | 2 };
  succeeded_count: number;
  failed_count: number;
  cases: BatchCase[];
};
export type ActiveBatch = { project: Project; response: CaseBatchResponse };
const hash = (value: unknown): boolean =>
  typeof value === "string" && /^[a-f0-9]{64}$/i.test(value);

export function validateBatchOptions(
  project: Project,
  options: BatchOptions,
): void {
  const names = new Set(project.cases.map((c) => c.name));
  if (
    !options.caseNames.length ||
    new Set(options.caseNames).size !== options.caseNames.length ||
    options.caseNames.some((n) => !names.has(n))
  )
    throw Error(
      "Explicitly select existing, distinct static load cases to run.",
    );
  if (
    !Number.isInteger(options.steps) ||
    options.steps < 1 ||
    options.steps > 100
  )
    throw Error("Choose 1–100 static load steps.");
  if (options.jobs !== 1 && options.jobs !== 2)
    throw Error("Choose one or two parallel analysis workers.");
}

/** Require matching requested order/options and complete success/failure
 * accounting. Failed entries must not carry pretend result data. */
export function validateCaseBatch(
  project: Project,
  options: BatchOptions,
  value: unknown,
): CaseBatchResponse {
  validateBatchOptions(project, options);
  if (!value || typeof value !== "object")
    throw Error("Invalid case-batch response.");
  const batch = value as CaseBatchResponse;
  if (
    batch.format !== "osmg-studio-case-batch" ||
    batch.version !== 1 ||
    !hash(batch.model_sha256) ||
    batch.unit_system !== project.units ||
    batch.requested?.steps !== options.steps ||
    batch.requested?.jobs !== options.jobs ||
    !Array.isArray(batch.requested?.cases) ||
    batch.requested.cases.length !== options.caseNames.length ||
    batch.requested.cases.some((name, i) => name !== options.caseNames[i]) ||
    !Array.isArray(batch.cases) ||
    batch.cases.length !== options.caseNames.length
  )
    throw Error(
      "Case-batch response does not match the requested model, cases or execution settings.",
    );
  let success = 0;
  batch.cases.forEach((entry, i) => {
    if (entry.case_name !== options.caseNames[i] || !hash(entry.input_sha256))
      throw Error("Batch case identity or input fingerprint does not match.");
    if (entry.status === "succeeded") {
      if (
        !isResult(entry.result) ||
        !entry.result.provenance ||
        entry.result.provenance.run_id !== entry.run_id ||
        entry.result.provenance.input_sha256 !== entry.input_sha256
      )
        throw Error(
          "A successful batch case is missing matching native result provenance.",
        );
      validateAnalysisResponse(
        makeDocument(project, {
          caseName: entry.case_name,
          steps: options.steps,
        }),
        entry.result,
      );
      success++;
    } else if (entry.status === "failed") {
      if (
        !entry.error ||
        typeof entry.error.kind !== "string" ||
        typeof entry.error.message !== "string" ||
        "result" in entry
      )
        throw Error(
          "Invalid failed case record; no result may be attached to a failed solve.",
        );
    } else throw Error("Unrecognized batch case status.");
  });
  const failed = batch.cases.length - success;
  const status =
    success === 0 ? "failed" : failed === 0 ? "succeeded" : "partial";
  if (
    batch.succeeded_count !== success ||
    batch.failed_count !== failed ||
    batch.status !== status
  )
    throw Error("Batch outcome counts are inconsistent.");
  return batch;
}
