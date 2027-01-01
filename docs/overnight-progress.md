# OSMG Studio development checkpoint (night of December 31)

Latest local integration verification (January 1, 00:29 Pacific):
**337 Python tests, 31 frontend model/drawing/result tests, five real Chromium
native workflows** (static, independent batch, retained-state sequence
including partial failure, modal/SRSS, immutable history), production build,
Ruff check/format and spelling all passed. The completed preceding remote
checkpoint passed all four GitHub Actions workflows; remote CI for this
checkpoint is to be verified separately.

The development target is a deadline-oriented structural analysis workbench
with SAP2000-like modeling and demand-inspection behavior, using explicit
OpenSees semantics. The [workflow comparison](sap-workflow.md) links official
CSI and OpenSees documentation. **Design checks and automatic code factors
are not included.** The engineer supplies consistent units, properties,
load definitions, cases, and combination factors. The GUI and direct agent
interfaces share the canonical validated model.

## Verified development slices

- **Modeling:** orthogonal 2D/3D work planes, exact grid/end/midpoint snapping,
  ortho and typed lengths, transactional connected splits, explicit member
  `Linear`, `PDelta` and `Corotational` transformations and 3D local-axis angle.
  The transient cursor preview does not redraw the underlying model canvas.
- **Model-only history:** versioned JSON, consistent incomplete drafts,
  model-only undo/redo and dirty state, local SQLite revision history with
  commit message/fingerprint, compare-and-swap conflict detection, immutable
  snapshots and non-destructive revert. Semantic model diffs and a portable
  visual geometry overlay compare revisions or two models. **Execution
  selection, run status and computed results do not belong to revisions.**
- **Case definition:** reusable named load patterns assigned to individual
  nodes/members, explicit signed pattern factors for simultaneous static cases,
  separate user-defined response combinations for compatible linear cases.
  Legacy inline static case assignments remain supported. No automatic weight,
  code spectrum or default combination factors are invented.
- **Execution:** direct model-only schema and draft validation, strict run
  validation, isolated native workers, named single/batch static runs,
  partial-failure status and explicit no-clobber result publication. Studio has
  a Set Cases to Run dialog and in-session results, not a persistent run
  archive. Linear postprocessed combinations are distinct from simultaneous
  pattern loading. Geometric nonlinear transformations reject unsupported
  member-load/linear-superposition combinations. Named retained-state static
  sequences now store ordered earlier load additions and hold their converged loads during later
  stages. Native CLI, API and Studio all expose stage steps, completion and
  total samples (including partial results); it is not the same as a
  frozen-tangent incremental load case.
- **Demands:** actual local native member end actions, nodal displacements and
  reactions, exact signed uniform-member section-force extrema and governing
  stations, selected-member diagram and explicit result exports. The native
  chart verifies source inputs and equilibrium; it does not invent a result
  for an unsupported non-linear state. Python modal/SRSS and headless named
  explicit mass/modal/spectrum definitions return modal and relative response
  demands; the GUI edits and executes these definitions using the same
  native worker. Modal periods, directional mass participation and a normalized projected
  eigenvector view are available. Unsigned SRSS nodal and within-mode
  relative responses are shown in tables, never as a simultaneous deformed
  shape. CQC and modal force recovery remain future work.
- **Engineering productivity:** a 27-node, 42-member two-story framing recipe
  uses named nonuniform grids, user sections, explicit base restraints and
  floor force distributions. It emits canonical model-only JSON with reusable
  patterns and cases. Native gravity and lateral cases satisfy global force
  and moment equilibrium. The historical bundled W-shape catalog exposes
  exact units and user-supplied E/G and principal-axis mapping; it is a source
  of elastic properties, not design checks or a claim of current code edition.

## Start the direct interface

```sh
python -m pip install -e '.[app]'
python -m osmg.app.cli schema --kind model
python -m osmg.app.cli validate-model examples/studio_cantilever.osmg.json
python -m osmg.app.cli solve examples/studio_cantilever.osmg.json --case WIND
python -m examples.building_frame --patterns --model building-model.json
python -m osmg.app.cli run-cases building-model.json --all --jobs 2
python -m osmg.app.sequence_workflow examples/studio_analysis_cases.osmg.json --sequence "Gravity then reversed wind" --steps 3 4
python -m osmg.app.modal_workflow examples/studio_analysis_cases.osmg.json --modal Modes
python -m osmg.app.modal_workflow examples/studio_analysis_cases.osmg.json --spectrum RSX --relative N1 N2 1
```

See [headless Studio](headless-studio.md), [model revisions](project-revisions.md),
[batch analysis](batch-analysis-api.md), [native member transformations](member-transformations.md),
[section-force demands](frame-demand-results.md), [modal and SRSS workflow](modal-response-spectrum.md),
[retained-state static sequences](static-sequence.md), and the
[section catalog](section-catalog.md). A versioned project can be solved
with independent case/step selections without changing its model fingerprint.
The optional local Studio `--project-store PATH` shares the same transactional
store with headless agents. No browser is required to create, validate, commit,
diff, revert, solve, or inspect a model by the direct interfaces.

## Remaining workflow priorities

1. Rich named grid/level and building-template GUI, selection groups/window,
   replicate and explicit assignment copying; reusable named materials and
   catalog section UI. Native offsets/releases/springs need formulation-specific
   verification before they become simple assignment flags.
2. Improve integrated case selection and result browsing across independent,
   retained-state and dynamic runs; keep frozen-tangent analysis a distinct
   future implementation, not a synonym for continuation.
3. Extend dynamic cases to time history only with explicit record, unit and
   damping conventions and numerical benchmarks.
4. Efficient all-member result diagrams, story and member demand tables,
   explicit topology/response schemas for shell and solid elements, object-to-
   analysis-element mapping and mesh/constraint validation.
5. Regression and performance verification using realistic but transparent
   examples. Keep unsupported operations explicit and ephemeral execution
   separate from model history.
