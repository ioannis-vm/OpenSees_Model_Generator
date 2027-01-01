# Static frame analysis contract

OSMG Studio and agent clients use the same validated request and native
OpenSees worker. The current analysis slice is elastic 2D/3D beam-column
frames, named independent static cases, fixed supports, nodal loads and
uniform member loads. Results are **analysis demands**, not design checks,
capacity evaluations, load-factor recommendations or code-compliance claims.

## Input and units

Use consistent model units throughout. The label `units` (e.g. `"kN, m, s"`)
is descriptive; no numerical conversion is performed. Nodal coordinates,
forces, moments, elastic moduli, areas, inertias and uniform loads must all
use that convention. A section's `weight_per_length` records the supplied
property; self weight is not applied unless a load is explicitly assigned.

A named case can contain `loads` (nodal forces and moments) and
`member_loads` (uniform forces per unit member length). Both default to
empty lists. For a 2D model, coordinates and uniform loads use OpenSees
global X and Y. A viewport can render Y as the vertical elevation on screen
but must preserve the same model component in the request. For 3D, use
global X, Y, Z.

Uniform loads must explicitly specify `"coordinate_system": "global"`.
The backend rotates these into native element axes. A local-axis input is
rejected; it is never silently treated as global. Multiple nodal loads on
the same node or uniform loads on the same beam in one case are added.
Cases remain independent.

Example: a 3 m horizontal cantilever, E = 200 GPa, in kN and m:

```json
{
  "name": "Cantilever",
  "dimensionality": "2D Frame",
  "units": "kN, m, s",
  "nodes": [
    {"name": "Base", "coordinates": [0, 0]},
    {"name": "Tip", "coordinates": [3, 0]}
  ],
  "sections": [
    {"name": "S", "e_mod": 200000000, "area": 0.02, "inertia": 0.00008}
  ],
  "beams": [
    {"name": "Beam", "start": "Base", "end": "Tip", "section": "S"}
  ],
  "supports": [
    {"node": "Base", "dofs": [true, true, true]}
  ],
  "cases": [
    {
      "name": "Uniform",
      "member_loads": [
        {"member": "Beam", "coordinate_system": "global", "values": [2, -4]}
      ]
    }
  ],
  "case_name": "Uniform",
  "steps": 3
}
```

Use `POST /api/analyze` with application/json on the local server, or
the programmatic `osmg.app.schemas.AnalyzeRequest` schema. The API rejects
unknown fields and malformed or nonfinite inputs before launching the solver.
It limits the request to 2 MiB, 1,000 nodes, 2,000 beams, 256 sections, 50
cases, 10,000 total load assignments, 100 load steps, and at most 50,000
node-steps and 50,000 member-steps. Each solve starts in its own subprocess
with its own temporary input and results directory. There are at most two API
workers at once and a 90-second timeout; the service binds to loopback only.
An invalid or failed solve returns an error, not invented results.

## Results and resisting-action sign convention

All steps include the native nodal displacements and reactions by node name.
The result geometry preserves member start/end order. Each step also includes
`member_forces`, which is obtained from the native OpenSees `localForce`
recorder with explicit labeled response components:

```json
{
  "member_forces": {
    "Beam": {
      "i": {"Fx": -6.0, "Fy": 12.0, "Mz": 18.0},
      "j": {"Fx": 0.0, "Fy": 0.0, "Mz": 0.0}
    }
  }
}
```

Here forces are kN, moments are kN-m. The example values are the converged
full-load resisting actions (numerical residuals near zero may appear).
The 2D local x-axis runs from i to j, local y is the perpendicular +90°
in the model plane, and Mz is the out-of-plane moment. In 3D, the local
basis is defined by the member's native geometric transformation; all six
keys `Fx, Fy, Fz, Mx, My, Mz` appear at both ends. These are **local
nodal-end resisting actions**, not conventional signed section-force diagrams.
A section-force diagram requires equilibrium with the actual member loading
and a declared cut/sign convention; do not interpret these end actions as a
section-demand diagram without that step.

The same opt-in native recorder is available in Python through
`StaticCaseOptions(record_frame_end_actions=True)` with
`AnalysisRegistry.run_static_batch()`. Its manifest identifies the exact
native recorder response and labels.

## Analysis provenance

The response includes `provenance`: a unique run ID, solver version,
analysis type, actual native solver/integrator settings, start/finish times,
completed steps and final load factor, unit convention, an exact canonical
validated input hash, and a topology hash. The topology hash covers node
coordinates and element IDs/connectivity only. The full `input_sha256`
covers validated geometry, sections, cases and loads, units, selected case
and steps. Serialize with
`osmg.app.schemas.canonical_analyze_input_json(request)` to reproduce the
UTF-8 bytes that are hashed by `analyze_input_sha256(request)`.
JSON keys are sorted; list order is preserved and omitted defaults are
materialized. Repeated runs of the same snapshot share an input fingerprint
but have distinct run IDs. This provides analysis traceability without
implying a capacity check or any project-specific code provision.

## Model revisions versus run inputs

`ModelInput` is the validated model-only JSON schema. It contains geometry,
section properties, connectivity, supports, all named load case assignments,
and optional named combination *definitions*. It contains neither
`case_name` nor `steps`, never solves a model, and never stores results.
Use the model-document canonical serialization and fingerprint for revision
identity. Model history should preserve definitions, not execution selection.

`AnalyzeRequest` extends that same schema, adding a selected `case_name` and
`steps`. It has the same flat JSON shape as before. Its canonical input
fingerprint includes these execution settings and all model definitions;
its result provenance is specific to the run. Run-size bounds involving
the number of steps apply only when validating an execution request.

A revisionable draft may have no nodes, members, sections, supports or cases
yet, or have only unrestrained nodes. `ModelInput` validates every present
definition and reference but does not require minimum entity counts or
restraints. `AnalyzeRequest` retains strict required geometry, section,
member, support and case counts and at least one restrained DOF. A consistent
draft is not a solve-ready or stable structural model.

A user may optionally define signed static load combinations in the model:

```json
{
  "combinations": [
    {
      "name": "Project combination 1",
      "factors": {"DEAD": 1.2, "LIVE": 1.6, "WIND": -0.5}
    }
  ]
}
```

All factor keys must reference existing named cases; combination names are
unique. Each combination has one to 50 finite factors and at least one
nonzero factor, and the model may have up to 100 combinations. An individual
zero or negative factor is permitted. These factors are supplied by the
engineer and **do not imply any particular design code, load factors, limit
state, safety check or design compliance**. A combination definition is
not an execution request: `/api/analyze` still solves only the selected
independent static case. No analysis results are stored in model revisions.

Canonical validated requests now include the optional combination list
(default `[]`). Their SHA-256 algorithm remains unchanged; historical
hashes and their original canonical bytes, if saved under an earlier schema,
remain the record of those runs.
