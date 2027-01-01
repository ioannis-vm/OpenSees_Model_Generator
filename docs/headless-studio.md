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
  ignored. It does not start a solver or imply run readiness.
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
