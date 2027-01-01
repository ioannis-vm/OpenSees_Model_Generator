/** Local, optional model-only revision-store client. Never sends execution or results. */
import { type Project } from "./model";

export type RevisionInfo = {
  project_id: string;
  revision: number;
  fingerprint: string;
  parent_revision: number | null;
  parent_fingerprint: string | null;
  created_at: string;
  message: string;
  reverted_from_revision: number | null;
};
export type ProjectSnapshot = RevisionInfo & { document: Project };
export type CollectionDiff = {
  added: Record<string, unknown>;
  removed: Record<string, unknown>;
  changed: Record<string, unknown>;
  order_changed: boolean;
};
export type ModelDiff = {
  before_fingerprint: string;
  after_fingerprint: string;
  identical: boolean;
  scalar_changes: Record<string, unknown>;
  collections: Record<string, CollectionDiff>;
};
export type RevisionConflict = {
  kind: "revision_conflict";
  message: string;
  project_id: string;
  expected_revision: number;
  expected_fingerprint: string;
  current_revision: number;
  current_fingerprint: string;
};

export class StoreApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
  ) {
    let message = "Project store request failed.";
    if (typeof detail === "string") message = detail;
    else if (Array.isArray(detail))
      message = detail.map((x) => x?.msg ?? String(x)).join(" · ");
    else if (detail && typeof detail === "object" && "message" in detail)
      message = String(detail.message);
    super(message);
  }
  get conflict(): RevisionConflict | null {
    const detail = this.detail as RevisionConflict;
    return this.status === 409 && detail?.kind === "revision_conflict"
      ? detail
      : null;
  }
}
async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    path,
    body === undefined
      ? undefined
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  let value: unknown;
  try {
    value = await response.json();
  } catch {
    throw new StoreApiError(
      response.status,
      "Local server did not return valid JSON.",
    );
  }
  if (!response.ok) {
    const detail =
      value && typeof value === "object" && "detail" in value
        ? value.detail
        : value;
    throw new StoreApiError(response.status, detail);
  }
  return value as T;
}
const projectPath = (id: string) => "/api/projects/" + encodeURIComponent(id);
const expected = (base: RevisionInfo) => ({
  expected_revision: base.revision,
  expected_fingerprint: base.fingerprint,
});
export const storeStatus = async () => {
  const health = await request<{
    status: string;
    project_store?: "enabled" | "disabled";
  }>("/api/health");
  return health.project_store === "enabled" ? "enabled" : "disabled";
};
export const listProjects = async () =>
  (await request<{ projects: RevisionInfo[] }>("/api/projects")).projects;
export const readHead = (id: string) =>
  request<ProjectSnapshot>(projectPath(id));
export const listHistory = async (id: string) =>
  (
    await request<{ project_id: string; revisions: RevisionInfo[] }>(
      projectPath(id) + "/history",
    )
  ).revisions;
export const readRevision = (id: string, revision: number) =>
  request<ProjectSnapshot>(projectPath(id) + "/revisions/" + revision);
export const createProject = (
  document: Project,
  message: string,
  projectId?: string,
) =>
  request<ProjectSnapshot>("/api/projects", {
    document,
    message,
    ...(projectId ? { project_id: projectId } : {}),
  });
export const commitProject = (
  base: RevisionInfo,
  document: Project,
  message: string,
) =>
  request<ProjectSnapshot>(projectPath(base.project_id) + "/commit", {
    document,
    message,
    ...expected(base),
  });
export const revertProject = (
  base: RevisionInfo,
  targetRevision: number,
  message: string,
) =>
  request<ProjectSnapshot>(projectPath(base.project_id) + "/revert", {
    target_revision: targetRevision,
    message,
    ...expected(base),
  });
export const diffRevisions = (id: string, before: number, after: number) =>
  request<ModelDiff>(
    projectPath(id) +
      "/diff?" +
      new URLSearchParams({
        before_revision: String(before),
        after_revision: String(after),
      }),
  );
export const diffModels = (before: Project, after: Project) =>
  request<ModelDiff>("/api/model-diff", { before, after });
