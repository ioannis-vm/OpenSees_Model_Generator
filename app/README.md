# OSMG Studio

A local React/TypeScript engineering desktop-style application in the browser.
Edit the model in spreadsheet panels, pick geometry in the interactive
viewport, or right-click a node/member for relevant actions. Save and reopen
project JSON with the top toolbar. Data stays local.

## Launch

From the repository root, with Python and Node.js installed:

```sh
pip install -e '.[app]'
cd app
npm ci
npm run build
cd ..
python -m osmg.app --ui-directory app/dist
```

Open http://127.0.0.1:8765. (The API and production UI share the same origin.)
For development, launch the local Python backend in one terminal and use
`npm run dev` in `app/` in a second terminal. Vite proxies `/api` to
`127.0.0.1:8765`.

## Try the included model

1. The example is a 3 m cantilever with E = 200 GPa, I = 4e-5 m⁴ and a
   20 kN lateral point load. The expected tip displacement is 0.0225 m.
2. Choose WIND and four steps, and click **Run analysis**. Inspect the
   unscaled final value and the base reactions. Change the step and
   deformation scale to inspect the response.
3. Right-click N2 in the viewport or node table to assign a support/load,
   edit properties, inspect results, or request deletion. Objects with
   dependent references must be disconnected before deletion.
4. Add and edit nodes, sections, members, supports, and load cases in the
   data tables. Model edits invalidate results; rerun the analysis.
5. Save and reopen the model JSON. JSON contains model inputs and the last
   selected static case/step count as session convenience, not analysis
   output. The unit-system label does not convert values.
6. Add a global uniform distributed member load under Load cases. For the
   vertical cantilever, adding 2 kN/m lateral load to WIND gives the analytic
   total tip displacement 0.02503125 m and base reaction -26 kN. Inspect
   native local member-end resisting actions in Results; these are not
   section-force sign conventions.

This development preview executes independent named static frame cases
with explicit member transformations, retained-state frame loading sequences,
linear frame modal/SRSS response spectrum cases, and independent static
ShellMITC4/stdBrick cases through the local OSMG/OpenSeesPy API. The
native continuum domains and supported response conventions are deliberately
bounded; see [native element models](../docs/native-element-model-schema.md).
It is not a full 3D CAD application, general nonlinear/dynamic solver
front end, design-check tool or replacement for engineer-reviewed
verification. Project modeling assumptions, units, boundary conditions
and engineering interpretation remain the engineer's responsibility.

### Browser smoke test

With the production frontend and local backend running, install Chromium
using the locked Playwright development dependency and run:

```sh
npm ci
npx playwright install chromium
npm run test:model
npm run test:browser
```

The tests exercise real 2D/3D analysis, step selection, nodal and distributed
load editing, member-end actions and provenance export, undo/redo and model-only
dirty state, JSON version migration, dependency-aware deletion, explicit
combination definitions, and 2D/3D work-plane drawing followed by reanalysis.
Use `OSMG_STUDIO_URL` for a different local URL or
`CHROMIUM_EXECUTABLE_PATH` to use an installed compatible Chromium binary. Optional `OSMG_CHROMIUM_ARGS` accepts a JSON array of browser launch arguments for specialized headless environments.

### Direct drawing and desktop commands

Use **File → New model…** for a blank project or the included example.
The drawing toolbar provides Select, Node and Member modes. A 2D model
uses its XZ display plane (display Z corresponds to native OpenSees y).
For 3D models, select an XY, XZ or YZ work plane and its absolute normal
offset (respectively Z, Y or X). The grid interval is in model length units. Grid, endpoint and
midpoint snaps are independent; Ortho constrains a new member's direction
to horizontal or vertical. Choose the elastic section before drawing.
Move the cursor, then click a point. For a member, click its start, move
toward the desired direction, and either click its end or type the exact
positive member length and press Enter. Escape cancels drawing. A snapped
endpoint reuses the existing node. A snapped member midpoint creates a
common node and splits the original member into two connected segments,
both preserving its section and any uniform global distributed loads
(force per length is identical on each child). The entire operation is
atomic. Zero-length and duplicate members are rejected. Unsnapped geometric
crossings do not automatically connect. In 3D, only true world points on the
current work plane may snap; projected off-plane geometry is dimmed and
cannot create a false connection. Arbitrary 3D connections can be edited in
the tables; direct drawing is on orthogonal work planes, not free-form 3D.

File, Edit, Select, Draw, Define, Assign, Analysis, View and Options are functional command menus.
**Define → Load cases…**, **Define → Load combinations…** and
**Analysis → Analysis options…** open modal edit dialogs; Cancel does not
alter the model or analysis settings.

### Versioned projects and model-only edits

Studio saves a versioned JSON file of the following structure:

```json
{
  "format": "osmg-studio",
  "version": 1,
  "project": {"name": "Example", "...": "model inputs"},
  "analysis": {"caseName": "WIND", "steps": 4}
}
```

The project format is also suitable for the headless OSMG workflows. Legacy
bare model JSON is readable and migrates to version 1 when saved; unsupported
or invalid versions are rejected before replacing the active model.
Undo/redo (Ctrl/Command+Z, Ctrl/Command+Y or Ctrl/Command+Shift+Z) and dirty
state track **only model edits**, including cases, loads, section properties
and named combination factors. Static case selection and number of load
steps are session conveniences, not model revisions. Changing analysis
settings invalidates displayed results but does not dirty the model.
Opening or replacing a modified model requires an explicit discard
confirmation; saving clears the dirty indicator. Typing remains local to
a field until commit; a cleared/invalid numeric field never becomes zero.

Named combinations are user-defined signed factors on existing cases;
there are no automatic code-specific factors. Case renaming updates
references atomically, and deletion of a referenced case is blocked.
The browser currently solves single named static cases; combined demands
are evaluated in headless workflows.

### Defensible analysis output

The Results pane exposes actual recorded nodal displacements, reactions and
native local i/j member-end resisting actions, with consistent unit labels.
A completed solve includes solver version, run ID, input/topology hashes,
completed steps, load factor, timestamps and native solver settings when
provided by the local API. The browser checks that returned model geometry,
connectivity, case, units and completed steps match the requested model.
Use Export CSV for the selected recorded table, or Analysis JSON for an
explicit download of the request, complete native response and provenance.
These are result exports, not project revisions or automatically retained
analysis history. Neither results nor provenance establish design/code
compliance; interpret native signs and apply project-specific provisions
in your engineering workflow.

### Optional local model version history

Enable the explicit local project store when launching the Python API:

```sh
python -m osmg.app --ui-directory app/dist --project-store projects.sqlite
```

Choose **File → Version history…** or **Versions** in the toolbar. Enter a
project ID (optional) and revision message to create a revision from the
current model. An attached model is identified by project ID, base revision
and fingerprint. **Commit current model** uses both expected values to
prevent overwriting another person's or headless agent's newer revision.
The immutable history lists revision messages, dates and fingerprints.
Compare two revisions or compare the working model with the current store
head using the semantic model-only diff. Open a selected revision as a
working model, or explicitly **Revert as new revision** from the attached
project after confirmation; old revisions are not rewritten. A concurrent
head conflict retains the current model, including unsaved edits. Refresh
history to inspect the newer head, then explicitly choose how to proceed.
The browser does not automatically commit, merge conflicting changes,
retain analysis runs, or commit results. The SQLite store is local; normal
project JSON save/open still works without it.

To exercise actual store integration, use a disposable test database, run
the server with the above flag, and run `npm run test:versions` from `app/`.
This test creates its own uniquely named test project, verifies a conflict
with an independent headless API commit and appends a revert. It must not be
run on a production project store if test projects are unwanted.

### Reusable load patterns and frame properties

**Define → Load patterns…** defines named reusable assignments. Select a
pattern in **Load patterns**, then assign explicit nodal loads or global
uniform member loads to it; the Assign menu and object context menus can
target the active pattern. **Define → Load cases…** creates an independent
static case with explicit pattern factors. A case either has legacy inline
assignments or references patterns; it cannot mix the two. Blank factors
are omitted; an explicitly entered zero is allowed. Pattern definitions
and case factors are model content and participate in model undo, revision
history and serialization. Renaming a pattern updates referencing cases;
deleting a referenced pattern is blocked. Patterns have no assumed code
load types, factors or automatic self-weight. Section weight per length
is metadata; assign actual loads explicitly.

For example, define a pattern with a 10 kN lateral nodal load at N2, then
define a named static case with its pattern factor 2. Running that case
on the example cantilever yields the same 0.0225 m tip displacement as the
20 kN inline WIND case. Pattern assignments are shown for the active
pattern; static case preview arrows show the effective factored nodal
loads. Uniform member loads are listed in the editor, not drawn as nodal
arrows.

Right-click a frame member and choose **Edit properties** to open its
transactional frame-properties dialog. The geometric transformation
(Linear, PDelta, or Corotational) is **per member**, not a global SAP
nonlinear setting. A 3D local angle is in radians about the native member
axis according to the displayed vertical/nonvertical convention; 2D
angle is zero. The fields survive model load/save and connected midpoint
splits. Non-Linear members do not support uniform member loads or derived
section-cut diagrams; the native analysis still returns nodal results
and recorded local end actions where supported.

### Signed member force diagrams

After solving a static case, pick a member in the viewport or native
member-end action table, then click **Member diagram** (or
**View → Show member force diagram…**). Studio requests the actual
native-derived section cuts for the selected converged step, passing the
exact case request, run provenance and recorded end actions. It displays
the signed curve with governing analytical extrema, distances/stations,
model units, source hash and explicit local section sign convention.
These are linear uniform-member section cuts; they are not the native
nodal-end resisting-action sign convention or design-code checks.
Unsupported or mismatched data is explicitly reported and no fabricated
curve is drawn. Export demand JSON is an explicit download, not a
tracked model revision or persistent analysis history.

### Model-only dynamic definitions

**Define → Mass sources**, **Modal cases**, and **Response spectra** open the
dynamic definition editor. Add explicit diagonal nodal translational masses
and rotary inertias in model-consistent units, choose a named mass source
and requested eigenmode count, and paste project-supplied ordered period /
pseudo-spectral-acceleration pairs with an explicit global excitation
direction. No gravity-to-mass conversion, automatic self mass, generated
code spectrum, or assumed mode count is applied. References are preserved
on rename and dependent deletion is blocked. Dimension conversion is
blocked while dynamic definitions exist to avoid an implicit reinterpretation
of masses, inertias or excitation axes.

These definitions are saved and versioned as part of the model. Run a
named modal or response spectrum case in the definition panel to execute
the same native worker used by the [direct workflow](../docs/modal-response-spectrum.md).
Browse true modal periods, participating mass, projected eigenvectors,
and unsigned SRSS nodal/relative displacement peaks. SRSS peaks are not
a simultaneous signed deformed shape. The main Run analysis button
remains the independent static case command. No modal or sequence
execution is silently substituted for a static case.

### Independent static case batches

**Analysis → Set Load Cases to Run…** opens a checklist of named static
cases. Only the current case is selected initially; select additional cases
explicitly and choose one or two workers. Cancel leaves the model and
execution selection unchanged. OpenSees solves the selected cases independently
against one model snapshot. The Results panel shows the model fingerprint,
requested steps, and each case's success/failure status. Select successful
cases to inspect the native displacements, reactions, member-end actions and
derived diagrams without solving again. Failed cases display the actual
solver error, with no results attached. An unselected case has no batch result.

Batch results are ephemeral: model edits, undo/redo, project replacement,
changing the number of load steps or starting a new solve clear them.
Switching among cached cases does not alter model revisions or dirty state.
Nothing from the batch runs is included in saved model JSON or revision
history.

With the local native application serving the built UI, run
`npm run test:batch` for the Playwright test of both successful cases,
real native solver failure in an independent case, cached selection,
invalidated results and the model-only save state.


### Building, native elements and structured meshes

Select **File → New building template…** to preview a connected frame from
explicit named grids, user sections, base restraints and optional floor
forces, and download a reusable model-only recipe. **Define → Reference
grids and levels…** edits model datums without moving the structural
geometry. **Import W-shape from catalog…** previews explicit converted
elastic section properties. **Edit → Batch assign / replicate…** exposes
selection by name, section or elevation and one undoable assignment/edit;
linear replication is frame-only. See [modeling productivity](../docs/modeling-productivity.md).

Use **File → Load shell example** or **Load solid example** to inspect the
actual elastic native patch tests. In a compatible model, **Define →
Native elements…** edits ordered connectivity, shell sections or solid
materials. **Native structured mesh…** previews a rectangular mesh with
shared nodes; exact unambiguous existing-node reuse is opt-in. The
inspector and Results **Native element nodal actions** display real
unscaled global element resisting actions, not extrapolated stresses.
Separate **Shell section resultants/deformations** and **Brick stresses/strains**
Results views display native integration-point values with exact component
conventions and dimensional units, with bounded table pages and selected-element filtering.
CSV or JSON exports all raw rows regardless of display filter.
See [native continuum demands](../docs/native-continuum-demands.md).
Independent static cases can be executed directly or in a batch from the
same model-only JSON. See [native element models](../docs/native-element-model-schema.md)
for mixed wall-frame and multi-brick examples, supported bounds and
limitations. The portable visual revision comparison draws exact native
element edges as well as frame connectivity.


### Viewport performance

The viewport caches grid and mesh pixels independently of selection highlights
and annotations; projection inputs are memoized against immutable model/result
identities. Camera, geometry, deformation, grid, resize and pixel-density
changes still invalidate the appropriate cache. The actual Chromium
`test:viewport-performance` regression uses a 405-node, 256-brick mesh:
selecting a node performs no base mesh face fills (1,536 before caching),
deselecting restores identical pixels, and changing camera redraws the faces.
The test also exercises resize, display density, depth picking and actual model
annotation edits. This checks operation counts and visual behavior, not a
general speed or maximum-model-size claim.
