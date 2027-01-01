# Explicit case selection through the local API

The optional Studio backend exposes the same independent static case runner
as `osmg-studio run-cases`. It is intended for the Studio **Set Load Cases to
Run** workflow and local scripts or agents that prefer a JSON HTTP interface.
No browser interaction is required, and the backend never saves analysis
results to model history.

Start the local server in the usual way:

```sh
python -m osmg.app --port 8765
```

Send `POST /api/analyze-batch` using an `application/json` body:

```json
{
  "model": {
    "name": "Model definitions only",
    "dimensionality": "2D Frame",
    "units": "N-m",
    "nodes": [],
    "sections": [],
    "beams": [],
    "supports": [],
    "load_patterns": [],
    "cases": [],
    "combinations": []
  },
  "case_names": ["WIND", "GRAVITY"],
  "all_cases": false,
  "steps": 4,
  "jobs": 2
}
```

The abbreviated model here illustrates the envelope. Replace it with a
complete model definition, e.g. the `project` field of
[studio_cantilever.osmg.json](../examples/studio_cantilever.osmg.json),
without the file's `analysis` field or the single-run `case_name` and
`steps` fields. A selected case must be valid for actual native execution;
being a revisionable model draft is not sufficient.

- `case_names`: ordered explicit selection, nonempty and without duplicates.
- `all_cases`: true selects all defined cases in model order. If true,
  omit `case_names` or supply an empty list. No case is implicitly selected.
- `steps`: one to 100 load steps per case; default one.
- `jobs`: one or two isolated native workers; default one.

The native per-case limits apply, as do the aggregate batch limits
(100,000 node-steps and 100,000 member-steps). Every case is validated before
any solve begins. Each requested case is an independent native execution
of its defined loads, including simultaneous factored load patterns where
specified. Selecting cases for one batch does not make one case a preload
of another and does not combine their responses.

## Response and partial results

HTTP 200 means the batch operation finished, **not** that every analysis
converged. Check aggregate and individual statuses before using any result:

```json
{
  "format": "osmg-studio-case-batch",
  "version": 1,
  "status": "partial",
  "model_sha256": "<canonical model fingerprint>",
  "unit_system": "N-m",
  "requested": {"cases": ["WIND", "GRAVITY"], "steps": 4, "jobs": 2},
  "succeeded_count": 1,
  "failed_count": 1,
  "cases": [
    {
      "case_name": "WIND",
      "input_sha256": "<request fingerprint>",
      "status": "succeeded",
      "run_id": "<native run identifier>",
      "result": "<complete AnalyzeResponse object, omitted here for brevity>"
    },
    {
      "case_name": "GRAVITY",
      "input_sha256": "<request fingerprint>",
      "status": "failed",
      "error": {"kind": "solve_failed", "message": "Native solver failure details"}
    }
  ]
}
```

A successful case's `result` is the same verified
[AnalyzeResponse](static-analysis-api.md) model as the single-case API.
It contains its own native run provenance, labeled demands and model
geometry. A failed case has no result. `succeeded` means all cases
completed, `partial` means at least one succeeded and one failed, and
`failed` means none succeeded. The batch returns cases in requested
order even if native workers finish in a different order.

An already busy server can return an individual `worker_busy` failure.
The worker cap is shared with `POST /api/analyze`; the batch interface
does not increase it or execute overlapping OpenSees analyses in one
process. Retry a failed case explicitly when appropriate. No automatic
rerun or reuse of stale results occurs.

Malformed, ambiguous or invalid analysis selections return HTTP 422
without starting workers. Existing API middleware enforces local origins,
trusted hosts, JSON request type, and the 2 MiB request body limit.
The request and typed response schemas are also available through the
backend's OpenAPI interface.

The response is ephemeral. The GUI should associate each complete result
with this model fingerprint and request-specific input fingerprint,
clear stale views after model edits, and expose per-case failures without
fabricating a result. Neither this endpoint nor the native worker commits
a project revision or archives analysis output in the project store.
