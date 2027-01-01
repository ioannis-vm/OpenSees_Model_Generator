# Headless OSMG Studio

Agents, engineering scripts, and engineers at a terminal can use Studio's
native JSON interface without a browser, a running server, Node.js, or a GUI.
Install the optional solver/backend dependencies:

```sh
python -m pip install -e '.[app]'
```

Use either the installed `osmg-studio` command or `python -m osmg.app.cli`.
The latter also works directly from an installed Python environment.

```sh
osmg-studio schema > input-schema.json
osmg-studio schema --kind model > model-schema.json
osmg-studio schema --kind request > native-request-schema.json
osmg-studio schema --kind result > result-schema.json
osmg-studio validate-model examples/studio_cantilever.osmg.json
osmg-studio validate examples/studio_cantilever.osmg.json
osmg-studio solve examples/studio_cantilever.osmg.json --case WIND --steps 4 --output wind-result.json
osmg-studio solve examples/studio_cantilever.osmg.json --case GRAVITY --steps 2
```

`schema` derives the shape of accepted input and output from the native API
schemas. `schema --kind model` describes the model-only definition, including
valid drafts; the default input schema describes accepted run inputs.
Validation also checks engineering model references, dimensions, unique
identifiers, supported bounds, and finite numbers.

There are two explicit validation scopes:

- `validate-model` checks model definitions and returns `model_valid`, a model
  SHA-256, units, and object/load counts. Reference-consistent drafts can be
  empty or incomplete, and saved execution options (selected case/steps) are
  ignored. It does not start a solver or imply run readiness. Counts include
  reference grids, named load patterns, static/modal/spectrum/sequence cases, mass sources,
  combinations, stored sequence stages and nodal mass assignments. The `inline_case_*` and `pattern_*`
  load counts distinguish inline and reusable assignments; `nodal_loads` and
  `member_loads` are their respective totals. These are counts of stored
  records, including any zero assignments, not effective loads in a selected
  analysis. Reusing a pattern in several cases does not multiply its count.
- `validate` checks a complete static execution request, including selected
  load case, step count, and minimum geometry/restraints. It still does not
  establish stability or guarantee solver convergence.

Neither check establishes that a model is appropriate for its intended
engineering purpose.

## Accepted input documents

The [versioned example](../examples/studio_cantilever.osmg.json) is both a
GUI-openable file and an agent-editable JSON snapshot. The envelope is:

```json
{
  "format": "osmg-studio",
  "version": 1,
  "project": {
    "name": "My project",
    "dimensionality": "2D Frame",
    "units": "N-m",
    "nodes": [],
    "sections": [],
    "beams": [],
    "supports": [],
    "cases": []
  },
  "analysis": {"caseName": "WIND", "steps": 4}
}
```

The canonical definition also accepts named shell sections/shells in a 3D frame
domain and solid materials/bricks in a separate 3D Solid domain. See
[native element schema and execution](native-element-model-schema.md).

This abbreviated illustration shows field names only; see the complete example
for a valid solvable model. Unknown versions, unknown fields, duplicate JSON
keys, nonfinite values and blank required fields are rejected.

The CLI also accepts the API's direct request (the same project fields, plus
`case_name` and `steps`), and older unwrapped project files. As in the GUI,
legacy files migrate to their first case and four load steps; an explicit
native request defaults to one step if omitted. Explicit `--case` and
`--steps` options override valid saved settings without rewriting the input.
Pass `-` instead of a project filename to read JSON from standard input.

Use a consistent system of force, length, and time units. The model's
`units` field declares the convention; OSMG does not convert mixed units.
In the example, the fixed-base horizontal load is 20,000 N and the final
tip displacement is 0.0225 m. Native local member end actions are reported
alongside nodal displacements and reactions.

## Model generation and batch editing

[Modeling productivity](modeling-productivity.md) documents model-only
building recipes, named construction grids/levels and atomic selected-object
edits. The same Python and JSON operations as Studio are available without
the browser: `python -m osmg.app.building_cli recipe.json` expands a recipe,
`osmg.app.bulk_api.edit_model` generates validated batch assignment or
replication candidates, and the [section catalog](section-catalog.md) returns
explicit elastic W-shape section properties. Publishing a persistent model
revision is separate from previewing these candidates.

## Reusable load patterns and simultaneous load cases

A **load pattern** defines physical loads on named nodes or members. A
**load case** applies one or more patterns at user-supplied signed factors
simultaneously in a native static analysis. A response combination instead
combines completed case results under an explicitly appropriate contract.

For example, in a model containing the cantilever node and member names:

```json
"load_patterns": [
  {"name": "D", "loads": [{"node": "N2", "values": [0, -5000, 0]}]},
  {"name": "W", "member_loads": [
    {"member": "B1", "coordinate_system": "global", "values": [1000, 0]}
  ]}
],
"cases": [
  {"name": "Gravity", "pattern_factors": {"D": 1}},
  {"name": "Wind", "pattern_factors": {"W": 1}},
  {"name": "Concurrent", "pattern_factors": {"D": 1.2, "W": 0.5}}
]
```

Run the complete example:

```sh
osmg-studio solve examples/studio_load_patterns.osmg.json --case Concurrent --steps 2
```

No design code or self-weight pattern is generated automatically. In this
workflow the supplied pattern loads use the same signed global units and
DOF/coordinate conventions as the legacy inline case assignments. Patterns
are reused without mutation, and all their factored assignments to the same
target add in each independent case. Finite signed and zero factors are
valid; a nonempty all-zero factor map explicitly applies zero loads.
Legacy inline case loads remain valid, but a case cannot mix nonempty inline
assignment lists with a nonempty pattern factor map. An empty map means
the case has inline or no loads. Unknown names and nonfinite effective
loads or totals are rejected.


## Select independent cases and run them as a batch

As in a desktop analysis-case selection dialogue, execute only the named cases
you explicitly request. They all use the same model-only snapshot, independent
of any saved case selection or step count:

```sh
osmg-studio run-cases examples/studio_cantilever.osmg.json --case WIND --case GRAVITY --steps 4 --jobs 2 --output independent-demands.json
osmg-studio run-cases project.osmg.json --all --steps 1
```

The repeated `--case` options select and order the cases; `--all` must be
explicit and selects all cases in model order. They are mutually exclusive.
The default execution is one static load step and one worker. With
`--jobs 2`, the CLI runs at most two isolated native worker processes at
a time. Each case receives its own validated native request and request
fingerprint. The complete batch is bounded to 100,000 node-steps and
100,000 member-steps, in addition to the native per-case limits. Split bigger
campaigns into separate batches.

The batch reports `status: succeeded` only if every selected case completed;
`partial` means some independently completed cases and some failures;
`failed` means no successful case. Every requested case has its own status,
and a failed case has an error and **no result**. The returned result envelope
includes only genuine complete results with native provenance. A failure in
one case does not recreate, erase, or prevent the independent results from
other cases.

All three batch statuses are JSON on stdout (exit 0 for succeeded, exit 4
for partial/failed). With explicit `--output`, the complete batch artifact is
atomically published even if some cases failed; stdout then contains a compact
status summary identifying the file and cases. Without `--output`, no
persistent result file is generated. Invalid input/selection exits 2
before launching workers or writing an output, and output collisions exit 3.
Neither batch results nor run settings become model history.

This is independent static case selection, not a nonlinear state-dependent
case dependency scheduler or an automatic result combination. If a selected
case references multiple load patterns, their user-supplied factors are applied
simultaneously within that case by the native worker, including its explicit
member transformations. In contrast, the named combination command combines
already computed compatible linear demands. A batch does not add responses
from different cases, nor assume one case preloads the next.

## Explicit named load combinations

Specify combinations in the model using named cases and explicit signed factors,
for example:

```json
"combinations": [
  {"name": "FACTORED", "factors": {"GRAVITY": 1.2, "WIND": -1.0}}
]
```

Run an independent linear-elastic combination via:

```sh
osmg-studio combine project.osmg.json --combination FACTORED --assume-linear-elastic --output factored.json
```

The command solves the required source cases using their native worker and
combines like-labeled results, including signed local end actions and
governing combinations. It never selects code provisions or invents load
factors. Confirm that linear superposition is appropriate before using it.
Explicitly name combinations to select only a subset; otherwise all defined
combinations are evaluated.

## Machine-readable output and parallel execution

All successful commands print JSON to standard output, except ordinary
`--help` text. `validate` emits the selected case, units, requested steps,
and two distinct fingerprints. `model_sha256` identifies only the validated
model and its load-case definitions; it excludes the selected case and step
count. `input_sha256` identifies the full normalized execution request,
including the analysis options. Changing only the selected case or step count
changes the latter, not the former.
`solve` emits the checked native result schema, including per-step response
data and provenance, unless an output filename is specified. With
`--output`, it writes that same result JSON and prints a compact success
summary. The native provenance uses the same per-run request hash, plus a run ID.
Neither these analyses nor their outputs modify the model or create
model-history revisions; persist derivative results only by explicitly
choosing an output path.

Each invocation starts an isolated OpenSees worker in its own temporary
directory. Independent agents can launch parallel commands on different
project snapshots/cases:

```sh
osmg-studio solve project.osmg.json --case DEAD --output dead.json &
osmg-studio solve project.osmg.json --case WIND --output wind.json &
wait
```

Each process validates and copies a complete immutable request before solving.
The output is published atomically only after a successful solve. Concurrent
attempts to write the same filename cannot silently overwrite each other.
Use distinct output paths; `--overwrite` explicitly permits replacing an
existing result (last successful writer wins). The input project itself
cannot be overwritten by the solver.

This is **snapshot-based parallel analysis**, not simultaneous collaborative
editing of the same JSON file. Agents should coordinate model revisions and
use immutable snapshots; the request fingerprint identifies exactly which
validated input was analyzed.

Errors print a JSON object to standard error, with no fabricated result, e.g.:

```json
{"error":{"kind":"invalid_project","message":"Model validation failed.","details":[]}}
```

Exit codes: `0` success; `2` invalid input/arguments; `3` file IO or
output conflict; `4` native solver failure or inconsistent result;
`5` internal runtime error.

Studio provides analysis demands, not automatic design/code-compliance
checks. The engineer chooses project-specific provisions, load cases,
combinations, units, and acceptance criteria and reviews the results.
