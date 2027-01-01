# OpenSees Model Generator
![PyPI version](https://badge.fury.io/py/osmg.svg)
![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.7536062.svg)

This Python package aims to help users define, analyze, and post-process 3D models using OpenSees.
The 1.x rewrite is a work in progress. The [workbench foundation](docs/workbench-foundation.md) describes the engineering workflow, native element adapters, named analysis cases, result schemas, verification and user-interface direction.

Try the named cantilever and solid-element examples:

```sh
python -m pip install -e . openseespy
python -m examples.named_cases_workbench cantilever.html
python -m osmg.workbench.demo brick.html
```

Open the HTML files in a modern browser to inspect the solved models. The workbench examples are verification cases, not a substitute for engineering review.

### OSMG Studio (local application preview)

The [interactive Studio](app/README.md) is a React/TypeScript application
with a standalone local Python/OpenSees API. Create and edit frame, shell
and solid models using explicit compatible DOF domains, define named grids
and patterns, generate buildings and structured meshes, preview batch
assignments, run real analyses and inspect demands and provenance. To launch it from the source checkout:

```sh
python -m pip install -e '.[app]'
cd app && npm ci && npm run build && cd ..
python -m osmg.app --ui-directory app/dist
```

Open `http://127.0.0.1:8765`. This is an early engineering workspace for obtaining
analysis demands, not a design/code-compliance application. See the Studio
README for the tested scope. The [SAP2000 workflow reference](docs/sap-workflow.md)
describes the behavioral target and the OpenSees-specific analysis distinctions.

### Direct and concurrent engineering workflows

Engineers, scripts and AI agents can use the [headless interface](docs/headless-studio.md)
without a browser or a running server. It uses the same validated model and
native solver as Studio:

```sh
python -m osmg.app.cli schema
python -m osmg.app.cli validate examples/studio_cantilever.osmg.json
python -m osmg.app.cli solve examples/studio_cantilever.osmg.json --case WIND --steps 4
python -m examples.building_frame --patterns --model building.json
python -m osmg.app.cli run-cases building.json --all --jobs 2
python -m osmg.app.cli solve examples/studio_wall_frame_mesh.osmg.json --case Axial --steps 2
python -m osmg.app.cli solve examples/studio_brick_mesh.osmg.json --case Axial --steps 2
```

The [static analysis API](docs/static-analysis-api.md) documents named model
input, global uniform member loads, local member end actions and machine-readable
results. Independent requests run in isolated worker processes. Explicit
linear-static combinations use project-supplied factors, not assumed design-code
requirements. Model history belongs to model definitions; results are derived
and can be exported when needed, not stored as model revisions.

The [model revision store](docs/project-revisions.md) provides Git-like commit
messages, immutable model-only snapshots, semantic diffs, and non-destructive
reverts, using transactional local SQLite to prevent lost concurrent edits.
Start Studio with `--project-store ./projects.sqlite` for the optional Version
History panel, or use the direct revision CLI without a browser. The portable
model comparison viewer can inspect revisions or any two model JSON exports.
[Section-demand results](docs/frame-demand-results.md) describes verified local
cut forces/moments and exact extrema for supported uniform-load members.
[Modeling productivity](docs/modeling-productivity.md) describes native
building recipes, property catalog, grid datums and batch edit APIs.
[Native element models](docs/native-element-model-schema.md) describes
ShellMITC4 and stdBrick definitions, structured mesh generation, supported
independent static runs and verified connected-node global resisting actions.
[Native continuum demands](docs/native-continuum-demands.md) documents verified
shell integration-point section resultants/deformations and brick stress/strain
vectors as exposed in Studio and direct APIs, including axes and units.
[Retained-state sequences](docs/static-sequence.md) and
[modal / response spectrum](docs/modal-response-spectrum.md) document
the separate frame-only execution workflows. Unsupported analysis types
are rejected explicitly, not approximated by a different case.

### External resources

- Visit the OpenSees [homepage](https://opensees.berkeley.edu/) to learn more about the program.
- Explore the [OpenSeesWiki](https://opensees.berkeley.edu/wiki/index.php/Main_Page) for additional resources and documentation.
- Find the source code for OpenSeesPy on its [Github repository](https://github.com/zhuminjie/OpenSeesPy).
- Access the OpenSeesPy documentation [here](https://openseespydoc.readthedocs.io/en/latest/).
