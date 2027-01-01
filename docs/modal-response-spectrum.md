# Studio and headless modal and response spectrum demands

A model revision can include named explicit nodal mass sources, native modal
cases, and user-defined pseudo-acceleration spectra. These are model inputs,
not saved execution or results. There is no automatic gravity or self-weight
conversion, code spectrum generation, mass participation adequacy decision,
or design/check functionality.

Example definition fields in a normal model document:

```json
{
  "mass_sources": [
    {"name": "Explicit", "masses": [
      {"node": "N1", "values": [2.0, 0.0, 0.0]},
      {"node": "N2", "values": [2.0, 0.0, 0.0]}
    ]}
  ],
  "modal_cases": [
    {"name": "Modes", "mass_source": "Explicit", "num_modes": 1}
  ],
  "response_spectrum_cases": [
    {"name": "RSX", "modal_case": "Modes", "excitation_dof": 1,
     "periods": [0.0, 10.0], "accelerations": [4.0, 4.0]}
  ]
}
```

Each mass vector gives one nonnegative diagonal nodal mass per native DOF:
three components in 2D (X, Y, rotation Z), six in 3D (X/Y/Z translations,
X/Y/Z rotations). Use consistent translational mass (force × time² / length)
and rotary inertia (force × time² × length). They are not weights. Duplicate
nodes within one mass source are disallowed. Missing nodal masses are zero.
Mass assigned on a restrained DOF is currently rejected at run time. Spectral
periods must increase strictly; ordinates are nonnegative model length/time²,
not fractions of g. Convert externally if necessary. No extrapolation beyond
the supplied period range.

Run a named case with the normal local OSMG environment and OpenSees installed:

```sh
python -m osmg.app.modal_workflow model.json --modal Modes > modes.json
python -m osmg.app.modal_workflow model.json --spectrum RSX --relative N1 N2 1 > rsx.json
```

`--relative NODE_I NODE_J DOF` is repeatable for spectrum cases. It requests
the signed displacement difference within each mode, then combines via SRSS;
it does not subtract two unsigned nodal SRSS peaks. No automatic drift
ratio is inferred from the node positions. The caller may divide an
appropriate translational difference by the relevant story height.

Direct Python, without GUI or service:

```python
from osmg.app.modal_workflow import ModalRunRequest, run_modal_workflow
from osmg.app.schemas import ModelInput

model = ModelInput.model_validate_json(open("model.json").read())
result = run_modal_workflow(
    ModalRunRequest(model=model, kind="modal", case_name="Modes")
)
```

Both paths start an isolated native child process, bounded to 90 seconds.
The child solves unstressed linear-elastic eigenmodes from the actual native
model and explicit nodal masses. Non-Linear transformations are rejected.
The tool does not approximate a prestressed/geometrically nonlinear state.
The number of requested modes is bounded to 100 and node-mode products to
50,000; requesting too many modes for native eigenanalysis is an explicit
failure, not a partial success. No element-based mass is used.

Modal output contains the source model hash, run input hash, unique run ID,
case and mass source names, model units, native solver version, timestamps,
periods, native labeled nodal eigenvectors, generalized mass, directional
participation factors and effective mass/fraction. Eigenvector sign and
normalization are arbitrary; they are not displacement demands. Effective
mass fraction is null where the source has zero directional mass.

Spectrum output additionally contains signed per-mode pseudodisplacement
contributions, spectral ordinates interpolated at each native modal period,
unsigned SRSS estimates for nodal DOFs and any requested relative
displacements. It also reports per-mode base shear magnitude. Spectrum
analysis assumes classical linear response under uniform support excitation.
SRSS may not be appropriate for closely spaced modes; CQC, directional
combination, missing-mass corrections, modal member-force recovery, and
code-generated spectra are **not** implemented here. SRSS peaks are not a
simultaneous signed displacement state or a valid deformed shape.
Results are explicit separate output; no project history commit or
automatic archival occurs.


## Studio and direct local HTTP API

Open [the analysis cases example](../examples/studio_analysis_cases.osmg.json)
in Studio. Under **Define → Modal cases**, choose Modes and run it.
The pane shows native periods, directional participating mass, raw eigenvectors
and a normalized projected shape (straight member chords, arbitrary sign and
amplitude, not physical displacement). Select **Response spectra**, choose RSX
and optionally add a relative displacement between N1 and N2 in the horizontal
direction before running. For this linear cantilever the first period is about
0.210744 s; the horizontal SRSS relative displacement is 0.00225 m. Displayed
SRSS values are unsigned, not a displaced geometry. These results are discarded
on model edits or request changes and do not enter model revisions.

Send the same input directly to the local service without using Studio:

```json
{"model": "<complete model document object>", "kind": "spectrum", "case_name": "RSX",
 "relative": [{"node_i": "N1", "node_j": "N2", "dof": 1}]}
```

Replace the model placeholder with the actual model JSON object. POST to
`/api/modal-run` (for a modal run, use kind `"modal"`, the modal case name,
and an empty relative array). The typed endpoint validates request references,
result provenance, node-vector dimensions and returned modes; both static and
dynamic runs share the bounded worker pool.
