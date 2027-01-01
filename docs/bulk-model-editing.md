# Batch model editing and linear replication

Studio **Edit → Batch assign / replicate** opens a temporary multi-object
selection dialog. Select explicit node and member names, add members using
their section, or add nodes and members at one exact horizontal elevation
(both member endpoints must be at that elevation). These filters change the
current dialog selection; they do not change the model or create saved groups.

- **Batch assign:** replace selected member sections, assign all node
  restraint flags (all unchecked explicitly removes the restraint), and/or
  assign a signed global force/moment vector per explicitly selected node to
  an existing named load pattern. Add appends a separate physical record;
  Replace removes all existing records on the selected nodes within that
  pattern and adds the new vector. No load-case factor is applied at edit
  time. Other patterns/cases and member loads remain unchanged.
- **Linear replicate:** translate selected nodes and members by integer
  multiples of a user-defined offset in model length units. Selected member
  endpoints are automatically included once per copy, preserving connectivity
  among selected members. Sections, transformations, and local-axis angle
  are retained. Generated names end in `.R1`, `.R2`, etc. Name collisions,
  exact coincident coordinates, overflow, and invalid model references are
  rejected transactionally. No tolerance-based welding or intersection
  splitting is performed. Supports, physical pattern/inline-case loads,
  and explicit nodal masses are copied **only** when opted in. Copies are
  disconnected from original objects; verify support, connectivity and
  stability before solving.

Preview validates a candidate against the same native model schema used by
every solver. Apply makes one undoable model edit. Neither preview nor apply
runs a solver or automatically commits a persistent revision. The optional
project history can commit the accepted model later.

## Direct Python and REST (no browser)

The same operation is available as a pure function:

```python
from osmg.app.bulk_api import ModelEditRequest, edit_model

# model is a canonical model-only dictionary.
request = ModelEditRequest.model_validate({
    "model": model,
    "nodes": [],
    "members": ["B1"],
    "operation": {
        "kind": "replicate",
        "offset": [5., 0.],       # 2D; use [dx, dy, dz] for 3D
        "count": 2,
        "copy_supports": True,
        "copy_loads": False,
        "copy_masses": False,
    },
})
candidate = edit_model(request)
new_model = candidate.model.model_dump(mode="json")
```

Send the same JSON object to `POST /api/model-edit` for the local API. The
response contains `model`, `selected_nodes`, and `selected_members`. For
replication, these lists identify newly created objects. For assignment they
are the explicitly selected objects. The input snapshot is never mutated;
the endpoint does not write to a revision store. Concurrent callers operate
against their own snapshots. Commit through the revision API with its
expected-head check when sharing a model.

For batch assignment, use for example:

```json
{
  "kind": "assign",
  "section": "W14",
  "support_dofs": [true, true, true],
  "nodal_load": {
    "pattern": "LIVE",
    "mode": "replace",
    "values": [0, -2500, 0]
  }
}
```

Each of the three assignment fields may independently be omitted or null.
Section assignment requires selected members; restraint and nodal load
assignment require explicitly selected nodes. The vector dimensions must
match the 2D Frame (FX, FZ, M2D), 3D Frame (FX, FY, FZ, MX, MY, MZ),
or 3D Solid (FX, FY, FZ) model. The node assignment subset also works for
native shell and solid meshes: use the exact elevation filter to select
base or top nodes, then set restraint flags or pattern loads. Shell/brick
connectivity and properties remain unchanged. Member section assignments
apply only to selected frame beams. Linear replication remains unavailable
when shell or brick elements are present or the model is 3D Solid, so
unsupported topology cannot be silently omitted. Values
must be finite and in the declared consistent model units. No design checks,
code factors, stability guarantees, or self-weight are inferred.
