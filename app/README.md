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

This first release solves independent linear elastic static 2D and 3D
frame models through the local OSMG/OpenSeesPy API. It is not a full 3D CAD
editor, nonlinear/dynamic analysis application, design-check tool, or
replacement for verified engineering software. Model topology, case setups,
and section properties remain the engineer's responsibility.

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
