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
5. Save and reopen the model JSON. JSON contains model input, not analysis
   output. The unit-system label does not convert values.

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

The test exercises real analysis, step changes, load editing via a context
menu, reanalysis, JSON save/open, dependency-aware deletion, and 3D conversion.
Use `OSMG_STUDIO_URL` for a different local URL or
`CHROMIUM_EXECUTABLE_PATH` to use an installed compatible Chromium binary. Optional `OSMG_CHROMIUM_ARGS` accepts a JSON array of browser launch arguments for specialized headless environments.

### Direct drawing and desktop commands

Use **File → New model…** for a blank project or the included example.
The drawing toolbar provides Select, Node and Member modes in the 2D XZ
plane. The grid interval is in model length units. Grid, endpoint and
midpoint snaps are independent; Ortho constrains a new member's direction
to horizontal or vertical. Choose the elastic section before drawing.
Move the cursor, then click a point. For a member, click its start, move
toward the desired direction, and either click its end or type the exact
positive member length and press Enter. Escape cancels drawing. A snapped
endpoint reuses the existing node. A snapped member midpoint creates a
common node and splits the original member into two connected segments,
both preserving its section; the entire operation is atomic. Zero-length
and duplicate members are rejected. Unsnapped geometric crossings do not
automatically connect. Direct drawing is currently planar only; use the
tables to edit 3D frame models.

File, Edit, Select, Draw, Define, Assign, Analysis, View and Options are functional command menus.
**Define → Load cases…** and **Analysis → Analysis options…** open modal
edit dialogs; Cancel does not alter the model or analysis settings.
