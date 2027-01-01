# The OSMG workbench: design direction and first implementation

OSMG should make engineering models **inspectable, reproducible and easy to
analyze**, whether an engineer or an AI writes the initial OpenSees model.
Generating a list of commands is only one small part of structural analysis.
The durable value is a common model, named load cases, validated runs, explicit
result semantics, engineering visualization and an interactive workspace.

## What changed in the unfinished 1.x rewrite

The rewrite gained model-level collections, explicit typed objects, more flexible
component assemblies and grid levels, load-case/analysis settings and disk-backed
OpenSees recorders. Those are worth keeping. But 1.x is **not** a finished
replacement for the pre-rewrite library. The historical code has useful workflows
that should return as tested recipes rather than a wholesale reversion:

| Area | Before the rewrite | Workbench direction |
|---|---|---|
| Modeling | Building-oriented component and tributary-load generators | Thin named builders, explicit connectivity, composable engineering recipes |
| Elements | A library of specialized steel-frame components | Typed common elements plus native element definitions and explicit topology/results |
| Analysis | Static, dynamic, modal and response-spectrum routines | Independent named cases and run records, then reusable engineering workflows |
| Results | Deformed shapes, animations, force calculations, modal response and drifts | Labeled result arrays, explicit units/convergence, portable views, correct combinations |
| UI | Programmatic plots | Independent interactive application consuming the same backend and data contracts |

Audit found silent exclusion of unsupported elements, collection initialization
errors, a stale test import, incorrect column pairing in result envelopes and a
static batch implementation that did not construct/run the cases correctly.
These are correctness issues, not reasons to preserve the old interface.

## Implemented foundation

### 1. Two levels of modeling

The named facade is deliberately small. A common model takes only a few lines;
no internal UIDs, manually linked components or low-level recorder setup:

```python
from osmg.preprocessing.builder import ModelBuilder
from osmg.analysis.solver import AnalysisRegistry
from osmg.analysis.workflow import StaticCaseOptions

b = ModelBuilder('Cantilever', '2D Frame', units='kN, m, s')
b.node('Base', 0, 0)
b.node('Tip', 3, 0)
b.elastic_section('S', e_mod=200e6, area=0.02, inertia=8e-5)
b.beam('B', 'Base', 'Tip', 'S')
b.fix('Base')
b.static_case('DEAD')
b.nodal_load('DEAD', 'Tip', 0, -10, 0)
b.static_case('WIND')
b.nodal_load('WIND', 'Tip', 0, 5, 0)
results = AnalysisRegistry(b.load_cases).run_static_batch(
    {'DEAD': StaticCaseOptions(num_steps=1), 'WIND': StaticCaseOptions(num_steps=4)},
    results_directory='results', unit_system=b.units,
)
print(results.final_table())
print(results.envelope())
```

The native model and case registry remain accessible. `GenericElement` and
`NativeDependency` are the escape hatch for OpenSees elements whose native
constructor is `(type, tag, *node_tags, *arguments)`. Dependencies are declared
in native creation order; tags and argument values are explicit. Edges and
faces reference local zero-based connected-node indices. This keeps geometry
separate from the native mechanical formulation. A solid or shell is not a beam
with an arbitrary result vector.

Validated examples include an eight-node `stdBrick`, a four-node `ShellMITC4`
wall, elastic 2D and 3D displacement-based beam-columns and a nonlinear generic
`dispBeamColumn` with an aggregated bilinear axial section. Element recorders
can declare response names per tag; their response widths need not be equal.

The general adapter does **not** guarantee that every OpenSees command is
supported. Models currently use uniform NDM/NDF, arguments must be native
scalars, tag dependencies must be declared, and geometry and response labels
are explicit. Mixed beam/solid DOFs, unusual constructor layouts, contact and
specialized wall kinematics need dedicated adapters or a more general domain
representation. Native OpenSees success is not engineering validation.

### 2. Analysis and results

Named static cases run independently with fresh output directories. Each case
has status and manifest (configuration, unit convention, recorder details and a
geometry/topology fingerprint, **not** a full material/section hash). Failed
cases cannot enter a final-result table silently. A case envelope reports
signed extrema and the governing case for each labeled response; it is not a
factored load combination or a dynamic envelope. Result combination validates
and matches actual labels; it cannot accidentally combine differently ordered
columns as though they were the same response.

`analysis.response_spectrum` restores linear nodal response-spectrum
post-processing: modal participation, effective mass, modal base-shear magnitude,
SRSS displacement and relative displacement formed mode by mode. It consumes
actual native modal results for models with diagonal nodal mass; the supplied
spectrum uses consistent acceleration units rather than g. SRSS is an unsigned
peak estimate, not a simultaneous deformed configuration. CQC, residual mass
correction, element-mass treatment and modal force recovery remain outstanding.

Transient analysis now clips integration to the requested absolute end time,
resumes the committed domain, supports irregular input ground-motion timestamps,
and reports time-limit, drift and convergence termination explicitly. The
linear SDOF regression compares true native displacement/velocity histories
with an independent Newmark solution at irregular steps, including stiffness
and modal damping. This is verification of that bounded workflow, not all
nonlinear dynamic and pushover behavior.

### 3. Visualization

`graphics.scene` separates connectivity and nodal positions from Plotly or GUI
rendering. It batches elements instead of sending separate figures for every
object, preserves element IDs for inspection and refuses to invent unknown
multi-node topology. Deformation is driven by labeled translational DOFs.
Legacy beam plots retain beam interpolation; the general scene is a nodal/chord
view, not a shape-function stress contour engine.

In a local Python benchmark of 10,000 undeformed bars (five warmed repetitions),
geometry preparation fell from roughly 0.030 s to 0.021 s and figure build plus
JSON serialization from 0.282 s to 0.218 s; adding hover IDs increases payload
size. A mixed 10,000-bar and 100-brick scene used three batched traces. These
measure Python-side preparation, **not** browser frame rate.

A self-contained offline results viewer makes solved models portable without
installing OSMG on the reviewing computer:

```sh
python -m osmg.workbench.demo brick.html
python -m examples.named_cases_workbench cantilever.html
```

Open the resulting HTML in a WebGL-enabled browser. The brick demo actually
solves a two-brick cantilever through OSMG with four load steps and checks
reaction equilibrium and linear displacement scaling. The named-case example
checks displacement against closed-form cantilever theory and exports one case.

## Independent application architecture

A browser-based engineering app should be a **real editable workspace**, not an
HTML report full of fake controls. Keep UI code independent from the Python
solver: a versioned, validated model document goes to a local request/response
service. OSMG translates that document into native objects and runs analyses in
separate processes. The GUI reads the same named results and topology as Python
callers. A desktop wrapper (Electron or a smaller system WebView) can package
this arrangement later without writing a second UI or embedding Python into
rendering code.

Long-running jobs need process boundaries because OpenSees maintains a global
mutable domain. Do not store that live domain in a GUI session. Use immutable
model revisions, a run identifier, unit convention, convergence status and
explicit result quantities. Never show results calculated for an earlier model
as current after editing. Model history records only model definitions. Analysis
execution, statuses, selected cases/steps and demands are derivative; export
results and per-run provenance only when requested, outside model revision history. Keep arbitrary code and native escape hatches in trusted Python workflows,
not an unauthenticated HTTP endpoint accepting executable text. Initial GUI is
local-only; remote collaboration requires a separate authentication/security
and storage design.

The first Studio implementation uses React/TypeScript and a local FastAPI
service. The viewport is a batched CPU-projected Canvas view with orthographic
camera controls; the offline exporter separately uses Plotly/WebGL. The UI
can edit named elastic frame sections, coordinates, connectivity, fixed
supports and multiple static nodal and uniform member-load cases, save/open
versioned project JSON, run a selected 2D or 3D case and inspect actual nodal
translations, reactions and labeled local frame end actions by load step. Context actions are tied to selected geometry. Successful results
are invalidated by input changes. Each native analysis runs in an isolated
subprocess; the JSON API is deliberately bounded and loopback-only.

The 2D XZ and three spatial orthogonal working planes (XY, XZ and YZ) provide
an explicit model-space offset and grid, endpoint and midpoint snaps,
orthogonal direction constraints and exact typed member lengths. Real spatial
coordinates are snapped only on the active plane, never merely to the projection
of an off-plane node or member. Preview geometry does not mutate the model; Escape cancels. A snapped
midpoint atomically splits the old frame member into two connected segments,
retaining its section and the existing support/load assignments. Merely crossing
an unsnapped member does not connect it. Member-load assignments are handled
transactionally on splits. Work-plane changes cancel pending construction.
A separate transient preview overlay avoids repainting the base model on hover.
The menu bar and load-case/analysis-options dialogs expose actual commands;
Cancel changes nothing. Numerical blanks are rejected rather than silently
interpreted as zero. Model changes can be undone/redone; selecting an execution
case or step count does not create a model edit or dirty its revision. This is a
small but end-to-end workspace, not a static page.

### Model-only collaborative revision history

The [revision store](project-revisions.md) uses a local SQLite transaction to
latch the expected revision number and content fingerprint before appending a
model snapshot and human commit message. Reverts append a new revision rather
than deleting history. Semantic diffs identify named engineering objects and
load assignments; a portable visual comparator can show added, removed and
changed geometry without executing a model. The optional local Studio Version
History panel uses the same store as concurrent headless agents; an HTTP 409
conflict leaves dirty working edits intact. No execution selection, run status,
result files or demands are stored in the model history. Reference-valid model
drafts can be committed before they are ready to solve.

### Deadline-oriented and AI-accessible modeling

The [headless CLI](headless-studio.md) validates the same input and runs the
same native worker as Studio. It emits structured JSON errors/results, has
explicit output conflict protection and independently isolated parallel solves.
The [static analysis API](static-analysis-api.md) reports named local native end
actions, reactions, displacements and separately identified run provenance.
The engineer provides the project unit convention, geometry, properties,
restraints, load patterns, cases and combination factors. OSMG does not impose
one design code or check compliance. A building recipe can generate an explicit
orthogonal multi-story frame from user-declared grids, levels, sections, supports
and signed floor forces specified as totals or intensities. See
`examples/building_frame.py`; the example numerically checks global force and
moment equilibrium of separate gravity and lateral cases. In a real project,
load derivation, effective stiffness, supports, diaphragm assumptions and
acceptance criteria remain the engineer's responsibility.

Python's signed linear-static combination helper requires caller confirmation
of linear-elastic response with the same reference and stiffness. It aligns
actual result labels and reports governing combinations from supplied factors;
it never infers code factors or combines response-spectrum peaks as signed
simultaneous static responses.

For the desktop interaction model (not branding or visual style), see CSI's
[modeling process](https://docs.csiamerica.com/help-files/sap/Getting_Started/Modeling_Process.htm),
[draw/select modes](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Draw_Mode.htm),
[drawing controls](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Drawing_Controls.htm),
and [snap tools](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Snap_To.htm).
These suggest a useful distinction between model definition, drawing objects,
assigning properties and loads, analysis and result display. OSMG Studio should
make those workflows natural with context actions and explicit dialogs, without
pretending unsupported SAP features are implemented.

## Next engineering milestones

1. **Project and drawing workflow:** the model-only revision store and visual
   comparison are implemented; extend richer grid/story templates, object
   replication and selection/assignment. No separate competing GUI model.
2. **Elements and recipes:** native element catalog with explicit compatible DOF
   layouts/arguments/topology/result descriptors; common frame, steel, diaphragm,
   tributary loads, slab/wall and nonlinear connection recipes. Partition mixed
   domains only with validated constraint assumptions; never silently equate a
   three-DOF solid node to a six-DOF frame node.
3. **Analysis manager:** gravity/preload sequencing, factored combinations,
   modes, response spectrum with CQC and force recovery, transient analysis with
   explicit step/convergence/termination metadata, job cancellation and isolated
   process workers.
4. **Post-processing:** per-element force diagrams and local coordinate checks,
   story drifts/reactions and envelopes, shell/solid stress extraction and
   extrapolation with documented integration point conventions, animations and
   efficient out-of-core time histories. Separate result components by physical
   quantity and units.
5. **Verification:** analytical benchmarks, native comparisons, difficult
   nonlinear and failed-run cases, cross-platform CI, browser interaction tests,
   performance profiles for representative models. Prototype is not a certified
   structural design product; every engineering result needs independent review.

The key is to make the fastest path the *verifiable* path, without preventing
an expert or AI from expressing native models that OSMG does not know in advance.
