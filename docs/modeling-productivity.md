# Practical model generation and batch editing

Studio and direct callers use the same immutable model document. A template
or batch preview does not run analysis, write a model file, or commit a
revision. Applying one preview is one model edit; undo/redo changes the model
without resurrecting stale outputs. Agents can independently produce candidates
from a shared snapshot and use the normal revision-store compare-and-swap when
committing their selected model.

## Building templates

Use **File → New building template…** to enter your declared consistent units,
named nonuniform X and Y grid ordinates, named elevations, one or more explicit
elastic sections, column/X-beam/Y-beam assignments, and each base restraint
DOF. Use optional floor-force entries to assign signed global forces equally,
in proportion to rectangular tributary area, or as force per area. Nothing
adds self-weight, mass, diaphragms, automatic code factors, or design checks.

Preview the validated counts before accepting the template. The template
expands into shared grid-intersection nodes, adjacent horizontal frame members
at elevated levels, and columns between levels. There are no beams at the
base. A new building replaces the current editable model in a single undoable
operation; the stored project revision does not change unless you explicitly
commit it.

The **Download model recipe JSON** action exports the exact successful model-only
recipe. You can edit this independently, without reconstructing a form or
writing any browser automation:

```sh
python -m osmg.app.building_cli recipe.json > building-model.json
python -m osmg.app.cli validate-model building-model.json
python -m osmg.app.cli run-cases building-model.json --all --jobs 2
```

The same recipe is accepted by local `POST /api/building-template`, with a
canonical model object in the response. Python agents can call
`BuildingModelInput.model_validate(recipe)` and `building_model(spec)` from
`osmg.app.building`. Case definitions, user-supplied factors and combination
definitions are physical model inputs. Selected case and step count are
not recipe definitions. Legacy `BuildingInput` and `building_frame` still
produce an explicit analysis request for clients that intentionally request
a static run.

The full headless recipe supports named load patterns, point loads,
per-story section overrides and user-defined combinations. The graphical
template currently exposes the basic section-role assignments, base restraints
and one inline static case with optional floor forces; other load definitions
can be added in Studio after expansion.

## Named reference grids and levels

Use **Define → Reference grids and levels…** to enter named, strictly
increasing nonuniform coordinates on any global axis supported by the model.
For spatial models use the **Named work plane datum** selector to put the
orthogonal drawing plane exactly at a grid line or level. In drawing mode,
the named datums are labeled on the canvas. The Grid snap option snaps to
the nearest named coordinate on defined axes; a missing axis uses the uniform
grid interval. Disconnect Grid snap to place freely. Nearby endpoint and
midpoint snaps take priority, ortho keeps its locked coordinate, and typed
lengths remain exact.

The datums are editable model reference information, not parametric restraints
or ownership of objects. Editing a coordinate never moves a node, changes a
member, automatically applies loading, or changes structural analysis. Model
history retains grid data and its semantic diff by axis. Example model fragment:

```json
"reference_grids": [
  {"axis": "X", "lines": [{"name": "A", "coordinate": 0}, {"name": "B", "coordinate": 4.5}]},
  {"axis": "Z", "lines": [{"name": "Base", "coordinate": 0}, {"name": "Roof", "coordinate": 3.2}]}
]
```

The building template populates X, Y and Z reference datums as well as actual
frame geometry. The direct model generator emits the same data. Grids are
stored definitions, whereas the selected plane, current viewport, snap
settings, and run selection are session settings.

## Catalog sections

Use **Define → Import W-shape from catalog…** for the bundled historical
geometric property data. Preview the exact converted section with explicit
units, E, G, and major principal axis assignment; accepting adds one normal
editable section. The section's weight is informational and creates no
loads. See [section catalog](section-catalog.md) for the direct API and CLI.

## Selection, batch assignment and linear replication

Open **Edit → Batch assign / replicate…** (also available in Assign).
Select exact node/member names or add members by section and nodes/horizontal
members at a specific elevation. This temporary selection belongs only to
the operation. It is not a named persistent group or a change in a revision.

Batch assignment can replace the section on selected members and fixity
flags on selected nodes, and add or replace signed global nodal loads in a
selected existing load pattern. An all-free flag vector explicitly removes
the selected joint's support entry. See [batch model editing](bulk-model-editing.md)
for precise Add/Replace semantics. Linear replication creates translated copies
using the entered model-unit offsets and copy count. Each copied member's
endpoints are included once and retain connectivity to the copy, with the
original member section, transformation and orientation. Supports, existing
pattern/inline-case loads, and nodal masses are copied **only when individually
enabled**. The copies are otherwise independent of the source geometry.
No automatic welding, intersection splitting, implicit loads or near
coincident merge is performed. An exactly coincident translated node or
existing generated name is rejected, rather than silently connected.

Direct Python/API input has the same semantics. For example, replicate the
member B1 of the supplied cantilever model, including its original loads
and support, at offset X=5 in the declared units:

```python
from pathlib import Path
from osmg.app.cli import read_model_project
from osmg.app.bulk_api import ModelEditRequest, edit_model
from osmg.app.model_document import canonical_model_json

model = read_model_project(Path("examples/studio_cantilever.osmg.json"))
request = ModelEditRequest.model_validate({
    "model": model,
    "nodes": [],
    "members": ["B1"],
    "operation": {
        "kind": "replicate",
        "offset": [5, 0],
        "count": 1,
        "copy_supports": True,
        "copy_loads": True,
        "copy_masses": False
    }
})
candidate = edit_model(request)
print(canonical_model_json(candidate.model))
```

Alternatively send the same request object to `POST /api/model-edit`, which
returns `model`, `selected_nodes`, and `selected_members`. The source remains
unchanged. The candidate contains no execution selection or results, and is
checked against the same schema as ordinary editing. Reviewing and committing
it are separate from generating it.

An assignment uses `{"kind":"assign","section":"NewSection"}` with the explicit
selected member names and an existing section. To replace restraints, include
`"support_dofs":[true,true,true]` for a fully fixed 2D node, or six flags in 3D.
This is not an automatic stability or adequacy check.

The regression model uses the real native solver rather than a mock:
the translated cantilever with copied load and restraints retains the
original 0.0225 m tip displacement and each base balances its 20,000 N
horizontal load. The building template browser verification uses nonuniform
grids, two elevated levels, 18 nodes, 26 members and 18,000 N vertical force
and checks native reaction equilibrium.
