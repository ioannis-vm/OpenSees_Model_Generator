# Sequential native static loading (gravity then retained-state lateral)

OSMG provides two distinct static workflows:

- Independent static cases (run_static_batch): rebuild and solve each case in
  its own undeformed reference domain. This is the basis of explicitly linear
  independent-case superposition.
- Sequential static continuation (run_static_sequence): retain the converged
  OpenSees domain and previously applied loads, then introduce another named
  incremental load case into that deformed/committed state.

Neither is a linear analysis about a separately frozen tangent. That third
workflow is not implemented here. Native PDelta and Corotational members
continue using their active transformations and equilibrium iterations.
This is a bounded native implementation, not an assertion of equivalence
to a SAP2000 global nonlinear/PDelta analysis-case setting.

## Example: apply gravity, keep it, then apply lateral loads

    from osmg.preprocessing.builder import ModelBuilder
    from osmg.analysis.static_sequence import (
        StaticStage, StaticSequenceError, run_static_sequence,
    )

    builder = ModelBuilder("Column", "2D Frame", units="consistent")
    builder.node("Base", 0.0, 0.0)
    builder.node("Top", 0.0, 4.0)
    builder.elastic_section("S", e_mod=2000, area=100, inertia=2)
    builder.beam("Column", "Base", "Top", "S", transf_type="PDelta")
    builder.fix("Base")
    builder.static_case("Gravity")
    builder.nodal_load("Gravity", "Top", 0.0, -60.0, 0.0)
    builder.static_case("Lateral")
    builder.nodal_load("Lateral", "Top", 2.0, 0.0, 0.0)

    result = run_static_sequence(
        builder.load_cases,
        (
            StaticStage("Gravity", steps=3),
            StaticStage("Lateral", steps=4),
        ),
    )
    print(result.stages["Gravity"].displacements)
    print(result.final_stage.displacements)
    print(result.final_stage.reactions)
    print(result.final_stage.member_end_actions)

Each stage is a named **incremental load addition**, not an instruction to
remove or replace the previous loads. An optional signed load_scale multiplies
the entire reference case. For example a separate unload case with an
identical reference load and load_scale=-1 explicitly subtracts that load.
No gravity, load factors, stiffness changes or load order are inferred.

The first stage creates the domain, constraints and native members once.
After it converges, OpenSees freezes all existing load patterns via
loadConst("-time", 0.0), discards only the analysis objects via wipeAnalysis,
and applies the next stage under a distinct Linear time series and Plain
pattern. The converged committed domain is retained. Each pattern progresses
from 0 to 1 over that stage's explicit steps; earlier pattern factors must
remain 1. The recorded indices are the **stage's own load factor**: not
elapsed time and not cumulative factors. Results are total native
displacements, total static reactions, and total native local nodal-end
resisting actions, indexed respectively by (node, DOF) and
(element, end, component). They are not incremental deltas or engineering
section-cut diagrams.

The result includes the model name, dimensionality, OpenSees version and
fixed solver settings (Transformation constraints, RCM, Umfpack,
KrylovNewton, EnergyIncr tolerance 1e-8 with 20 iterations and LoadControl).
Numerical convergence in consistent model units does not establish stability
or adequacy.

## Checked scope and failures

- Standard active elastic beam-column elements in 2D/3D frames, with
  Linear/PDelta/Corotational geometric transformations and zero rigid offsets.
- Identical model object, fixed supports and constraints throughout all
  named stages. Elastic spring supports, rigid diaphragms, changed supports,
  ignored components and custom restricted-DOF/constraint/solver settings
  are currently rejected rather than changed silently.
- Signed nodal force/moment loads. Uniform member loads are supported only
  for Linear members, consistent with the other native workflows.
- Distinct case names, positive integral steps, existing named cases and
  finite load vectors/scales are validated before native domain creation.

A failed convergence, setup or result extraction raises StaticSequenceError
carrying its partial result, including successful stages, validated samples
of the failed stage, and later stages marked not_run. No nonconverged samples
are presented as results. final_stage is available only when every requested
stage succeeds. For example:

    try:
        results = run_static_sequence(builder.load_cases, stages)
    except StaticSequenceError as error:
        print(error.failed_stage)
        for name, stage in error.results.stages.items():
            print(name, stage.status, stage.completed_steps, stage.error)

Results are in-memory derivative artifacts, not revisions of the model.
The native domain is always wiped when an owned sequence ends, succeeds or
fails. A pre-existing nonempty domain is rejected rather than overwritten.
Use independent processes for concurrent native operations; the domain is
process-global and should not be shared between threads or mutated during
the sequence.

Native tests independently construct OpenSees gravity/continuation domains
for 2D and 3D PDelta and Corotational columns and compare every converged
step's displacements, reactions and member end actions. A separate linear
UDL-plus-point-load case confirms retained loads and signed unloading.

## Studio model and headless sequence runs

Store the ordered physical loading history in the model-only document, alongside
its independent static cases. A stage refers to a distinct existing static
case, with a finite, nonzero signed scale:

```json
{
  "sequence_cases": [
    {
      "name": "Gravity then wind",
      "stages": [
        {"case_name": "Gravity", "load_scale": 1.5},
        {"case_name": "Wind", "load_scale": -2.0}
      ]
    }
  ]
}
```

The excerpt assumes both static cases and valid geometry, sections, and supports
already exist in the document. Stage order, references and multipliers affect
the model fingerprint and model diff. The number of load increments is a run
setting, not a physical revision. Execute directly:

```bash
python -m osmg.app.sequence_workflow model.json --sequence "Gravity then wind" --steps 3 4
```

The local Studio API accepts `POST /api/sequence-run` with
`{"model": <model document>, "case_name": "Gravity then wind", "steps": [3, 4]}`.
Each ordered count is a positive integer. The worker is isolated; no run data
are written into the model or revision store.

The JSON result records model and exact execution input SHA-256 hashes, a unique
run ID, timestamps, native solver/version/settings and stage completion status.
Each stage reports prior held cases, requested and completed steps, actual
convergence status, and complete sampled total nodal displacements, reactions
and native local member end resisting actions. Load factors apply only to the
active stage (progress from zero to one); previous patterns stay at their full
factors. Physical prescribed multipliers may be negative. If a native stage
fails, the response retains its last complete converged samples (if any); later
stages remain `not_run` with no samples. The API returns this partial envelope
and the CLI writes it to stdout and exits with solver-failure code 4. Worker
crashes/timeouts cannot report unrecorded samples. There is no frozen tangent,
code design check, or assumption that an incomplete analysis is acceptable.


In Studio, open [the analysis cases example](../examples/studio_analysis_cases.osmg.json).
Use **Define → Static sequences** to edit the order and signed scale of the
stages; enter increments only in the separate execution controls. Run the named
sequence and inspect a stage, step, and native total-response table. In this
Linear cantilever the gravity stage compresses the column and the reversed wind
addition produces -0.0225 m horizontal tip displacement with gravity held.
The actual PDelta continuation is verified separately in native tests.
A failed stage's converged samples remain available, and not-run stages
do not fabricate responses. Saving the model or committing a model revision
does not save stage steps, completion status or computed samples.
