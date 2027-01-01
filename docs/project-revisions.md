# Local model revisions for direct and concurrent agents

OSMG stores **model definitions only**: geometry, elements, sections, support
assignments, unit-system label, and named load patterns, cases and combinations. Pattern assignments, case
and combination factors are model definitions; a selected case, load-step
count, solver results, manifests and run IDs are not. Each immutable revision
has a SHA-256 fingerprint of its canonical model JSON, a revision number,
commit message, UTC timestamp and parent revision/hash. Model and execution
fingerprints are intentionally different: changing selected case or step count
does not change the model hash.

The revision store is a local SQLite file, not a Git repository or remote
collaboration service. It provides Git-like immutable history, explicit
compare-and-swap commits, model diffs and non-destructive reverts. A valid
model definition alone does not establish solve readiness, stability or
engineering adequacy.

## CLI (no browser or server)

Use a Studio project, native request or bare model JSON. Reference-valid
drafts (including empty member/load collections) can be committed; solving
still requires a complete valid analysis request:

    python -m osmg.app.project_store --db model.sqlite create model.json --project-id tower -m "Initial framing"
    python -m osmg.app.project_store --db model.sqlite read tower
    python -m osmg.app.project_store --db model.sqlite history tower

To commit, take **both** revision number and fingerprint from the most recent
read, edit its exported document, and submit the complete new model:

    python -m osmg.app.project_store --db model.sqlite commit tower edited.json --expected-revision 1 --expected-hash <fingerprint> -m "Revise beam sizes"

If another process committed after your read, the command returns status 3
and a structured revision_conflict error with the current head revision and
fingerprint. Re-read the new head, inspect changes, reconcile deliberately,
and try a new commit. There is no automatic merge, and no force/reset command.

    python -m osmg.app.project_store --db model.sqlite diff tower 1 2
    python -m osmg.app.project_store diff-models model.json edited.json
    python -m osmg.app.project_store --db model.sqlite revert tower 1 --expected-revision 2 --expected-hash <revision-2-fingerprint> -m "Restore initial framing"

Revert creates revision 3 using the exact model bytes from revision 1; revision
2 remains in history. The two equal content hashes are distinct revisions,
and a stale writer still fails the revision-number check.

The semantic diff identifies additions/removals/changes by engineering names:
nodes, sections, beams, supports (node name), load patterns, cases and combinations.
It also shows changes to individual load assignments per target (including
duplicate assignments), pattern and combination factors, units, dimensions, and order
changes. Renames appear as remove/add; no identity is guessed.

**Solve an exact snapshot independently**, with execution choices explicit:

    python -m osmg.app.project_store --db model.sqlite read tower --revision 1 --document-only | python -m osmg.app.cli solve - --case Gravity --steps 4

Document-only output is standard JSON usable by the headless CLI or ordinary
Git. By default the store prints JSON to stdout and errors to stderr; status
2 is invalid input, 3 is a conflict, 4 is missing project/revision, and 5 is a
store error. Analysis output is produced only by an explicitly invoked solver;
it is not stored in model history.

## Python API

    from osmg.app.project_store import ProjectStore, RevisionConflictError

    store = ProjectStore("model.sqlite")
    base = store.read("tower")
    edited = base.document  # a detached copy of immutable historical JSON
    # Modify the named model definitions intentionally.
    try:
        saved = store.commit(
            "tower", edited,
            expected_revision=base.revision,
            expected_fingerprint=base.fingerprint,
            message="Document the model edit",
        )
    except RevisionConflictError as conflict:
        # Inspect the new head and reconcile; do not overwrite automatically.
        current = store.read(conflict.project_id)
        changes = store.diff("tower", base.revision, current.revision)

    request = store.read("tower", revision=1).to_request(
        case_name="Gravity", steps=4,
    )

For concurrent work, all processes must open the same database on a local
filesystem that supports SQLite locking. Revisions are append-only. A single
write transaction obtains the database lock, verifies both expected head
tokens and appends the new immutable revision. Readers see committed snapshots,
and competing commits with identical expected tokens cannot both succeed.

The database is not a security boundary against clients with full filesystem
access. Agents do not share an OpenSees domain: use separate native solver
processes for concurrent solves.

## Shared local Studio API

Start the optional loopback Studio service with an explicitly chosen local SQLite
database (the same database can also be opened by a local headless agent):

```sh
python -m osmg.app --project-store ./projects.sqlite --port 8765
```

The database path is chosen by the operator at launch, never by an HTTP request.
Without the flag the analysis API continues to work, while project-store requests
return HTTP 503. GET `/api/health` reports `project_store: "enabled"` or
`"disabled"`. This is a local trusted-user service, not a multi-tenant service or
a network authentication boundary; do not expose it through a remote proxy.
Local browser origins and trusted Host headers are required; JSON writes are
limited to 2 MiB. No CORS permission is granted.

| Method and endpoint | Request or response |
| --- | --- |
| GET `/api/projects` | `{projects: [head metadata, ...]}` |
| POST `/api/projects` | `{document, message, project_id?}` → initial snapshot (201) |
| GET `/api/projects/{id}` | Current head snapshot |
| GET `/api/projects/{id}/history` | `{project_id, revisions: [metadata, ...]}` (oldest first) |
| GET `/api/projects/{id}/revisions/{revision}` | Exact historical snapshot |
| POST `/api/projects/{id}/commit` | `{document, message, expected_revision, expected_fingerprint}` → new snapshot (201) |
| POST `/api/projects/{id}/revert` | `{target_revision, message, expected_revision, expected_fingerprint}` → new snapshot (201) |
| GET `/api/projects/{id}/diff?before_revision=1&after_revision=2` | Semantic diff between immutable revisions |
| POST `/api/model-diff` | `{before, after}` → semantic diff between model documents, without writing or requiring a configured store |

Snapshot fields are `project_id`, `revision`, `fingerprint`,
`parent_revision`, `parent_fingerprint`, `created_at`, `message`,
`reverted_from_revision`, and `document`. List/history metadata omits the
document. Documents use the model-only `ModelInput` schema: drafts are allowed,
but case selection, execution steps, results and arbitrary extra fields are not.
Valid drafts are not necessarily stable or ready to solve.

Commit/revert require the exact revision number and fingerprint previously read
by the caller. If another client or the local CLI has changed the head, HTTP 409
returns `detail.kind = "revision_conflict"` with expected and current revision
numbers and fingerprints. Re-read the head, compare changes and reconcile
explicitly before committing. The service never automatically merges or
silently replaces a competing writer's changes. A revert appends a new revision,
rather than modifying a historical snapshot. Analysis requests remain independent
and are never automatically stored as project revisions.
