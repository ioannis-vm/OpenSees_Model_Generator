# OSMG Studio development checkpoint (night of December 31)

Latest local integration verification (January 1, 04:37 Pacific):
**380 Python tests, 37 frontend model/drawing/result tests, thirteen real
Chromium workflows** (static, independent batch, retained-state sequence,
modal/SRSS, immutable history, named grid, building template, catalog,
bulk frame modeling, native shell/solid, native structured mesh, native
batch assignment and offline native revision diff), production build,
Ruff check/format and spelling passed. The previous checkpoint
(f867f84) passed all four GitHub Actions workflows, including the
repaired version-store startup. Remote CI for this new checkpoint remains
to be verified separately. All changes remain on the isolated workbench
branch; main has not moved.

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
  Named nonuniform reference datums are now model data, with labels and
  exact snap intersections during drawing; they do not constrain or move
  geometry. In 3D choose a named normal datum to set the drawing work plane.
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
  and moment equilibrium. Studio now has the actual **New building template**
  editor and preview with explicit sections, nonuniform grids/levels, base
  restraints, optional signed floor forces and a portable model-only recipe.
  The same native model generator and direct CLI generate the exact geometry;
  its 18-node, 26-member browser test verified 18,000 N reaction equilibrium
  and one undo. The historical bundled W-shape catalog has real Studio
  preview/import with explicit E/G, units and principal-axis mapping. A new
  selection-driven preview/commit dialog supports batch section, restraint
  and signed pattern-load assignments and linear replication, with opt-in
  copy of physical loads, supports and masses. Native copied-cantilever and
  explicit Add/Replace pattern-load tests passed. These are model-only edits,
  not design checks or automatic persistent commits.
- **Native elements:** canonical named ShellMITC4 shell sections/elements in
  a compatible 3D six-DOF frame domain and stdBrick materials/elements in a
  separate 3D Solid three-translation domain. Explicit validated geometry,
  dependency-aware node edits, actual face/edge viewport rendering and
  native model-only JSON are shared by Studio, the CLI and Python/API
  callers. The structured mesh generator previews connected rectangular
  shell and brick candidates, with explicit exact-node reuse only. Batch
  node restraint and signed pattern load assignment work in both domains.
  Native static single and parallel case execution records actual unscaled
  global connected-node resisting actions alongside displacements, reactions
  and any frame local end actions. Named output, ordered topology, finite
  recorder samples and complete run identity are validated. The worked
  mixed wall-frame and connected brick meshes independently verified total
  reaction equilibrium and analytical axial deformation. Native CSV/JSON,
  atomic model editing, immutable revision compare-and-swap and revert,
  portable visual diff (4 shell perimeter and 12 brick edges) were tested.
  Continuum integration-point stresses/resultants, generalized mixed-DOF
  constraints, nonlinear/dynamic continuum workflows, and arbitrary native
  element types are not yet exposed by Studio; the core remains extensible
  through its declarative generic elements.

## Start the direct interface

```sh
python -m pip install -e '.[app]'
python -m osmg.app.cli schema --kind model
python -m osmg.app.cli validate-model examples/studio_cantilever.osmg.json
python -m osmg.app.cli solve examples/studio_cantilever.osmg.json --case WIND
python -m osmg.app.cli solve examples/studio_wall_frame_mesh.osmg.json --case Axial --steps 2
python -m osmg.app.cli solve examples/studio_brick_mesh.osmg.json --case Axial --steps 2
python -m examples.building_frame --patterns --model building-model.json
python -m osmg.app.cli run-cases building-model.json --all --jobs 2
# For a model-only recipe downloaded from the Studio template:
# python -m osmg.app.building_cli recipe.json > building-model.json
python -m osmg.app.sequence_workflow examples/studio_analysis_cases.osmg.json --sequence "Gravity then reversed wind" --steps 3 4
python -m osmg.app.modal_workflow examples/studio_analysis_cases.osmg.json --modal Modes
python -m osmg.app.modal_workflow examples/studio_analysis_cases.osmg.json --spectrum RSX --relative N1 N2 1
```

See [headless Studio](headless-studio.md), [model revisions](project-revisions.md),
[batch analysis](batch-analysis-api.md), [native member transformations](member-transformations.md),
[section-force demands](frame-demand-results.md), [modal and SRSS workflow](modal-response-spectrum.md),
[retained-state static sequences](static-sequence.md),
[section catalog](section-catalog.md), [modeling productivity](modeling-productivity.md),
and [native shell/solid models](native-element-model-schema.md). A versioned project can be solved
with independent case/step selections without changing its model fingerprint.
The optional local Studio `--project-store PATH` shares the same transactional
store with headless agents. No browser is required to create, validate, commit,
diff, revert, solve, or inspect a model by the direct interfaces.

## Remaining workflow priorities

1. Extend the new shell/solid result workflow to explicit native
   integration-point/section response quantities with labels, units, axes
   and numerical benchmarks. Investigate the actual OpenSees primary source
   response ordering before labeling, especially ShellMITC4 section
   generalized resultants versus brick stresses/strains. Never call shell
   nodal resisting actions stress, never average/extrapolate without a
   separately verified method, and distinguish integration-point indices
   from model node identities. Expose only validated data through the native
   recorder, result schema, GUI result table and direct API/CLI.
   Alternative independently useful slice: efficient all-member demands
   and visual overlays, benchmark larger models, improve navigation and
   inspection without changing solver behavior.
2. Expand canvas window selection, persistent groups, richer template/story
   views, reusable named materials, and explicit offsets/releases/springs
   when supported by formulation-specific numerical verification.
3. Improve integrated case selection and result browsing across independent,
   retained-state and dynamic runs; keep frozen-tangent analysis a distinct
   future implementation, not a synonym for continuation.
4. Extend dynamic cases to time history only with explicit record, unit and
   damping conventions and numerical benchmarks.
5. Efficient all-member result diagrams, story and member demand tables,
   object-to-analysis-element mapping and mesh/constraint validation.
6. Regression and performance verification using realistic but transparent
   examples. Keep unsupported operations explicit and ephemeral execution
   separate from model history.
