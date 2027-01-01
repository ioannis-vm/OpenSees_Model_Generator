# Native shell and solid model definitions

The canonical model document accepts distinct native element collections.
This describes model input, not a certification of numerical results or
code compliance.

A `3D Frame` domain (six DOFs per node) can contain elastic frame beams
and ShellMITC4 quadrilateral shells. A separate `3D Solid` domain (three
translational DOFs per node) accepts stdBrick elements. Shell and solid
nodes cannot be mixed in one domain. Properties are explicit: there is no
implicit density, mass, gravity or body force.

```json
"shell_sections": [{"name":"Plate","e_mod":30000000000,"poisson":0.2,"thickness":0.2}],
"shells": [{"name":"Wall1","nodes":["A","B","C","D"],"section":"Plate"}],
"solid_materials": [],
"bricks": []
```

Shell nodes must be distinct and form a planar, nondegenerate, convex
quadrilateral in consecutive boundary order (no crossed connections).
The geometric test normalizes coordinates by the maximum translated
coordinate span and uses a dimensionless tolerance of 1e-10 for the
coplanarity and convexity checks. The shell normal follows the supplied
order; reverse the order to reverse that normal.

```json
"solid_materials": [{"name":"Concrete","e_mod":30000000000,"poisson":0.2}],
"bricks": [{"name":"Block1","nodes":["N1","N2","N3","N4","N5","N6","N7","N8"],"material":"Concrete"}]
```

This first supported brick geometry is an axis-aligned rectangular cuboid.
The eight coordinates must be ordered exactly as follows, with finite
positive spans in all axes:

| Node | x | y | z |
|---|---|---|---|
| N1 | x0 | y0 | z0 |
| N2 | x1 | y0 | z0 |
| N3 | x1 | y1 | z0 |
| N4 | x0 | y1 | z0 |
| N5 | x0 | y0 | z1 |
| N6 | x1 | y0 | z1 |
| N7 | x1 | y1 | z1 |
| N8 | x0 | y1 | z1 |

Distorted or rotated bricks are not silently accepted. Frame member uniform
loads remain specific to beams. Nodal loads and supports follow their
model's correct DOF vector length. Element names are unique across beam,
shell, and brick collections, and exact duplicate connectivity is rejected.
The overall model limits total elements to 2,000 and requires at least one
supported element and explicit supports for static runs.

Properties and ordered connectivity enter the canonical model fingerprint
and semantic diff. New fields are optional and default to empty collections.
The model document does not include any recorder values or execution status.

## Studio and direct native analysis workflow

Use **File → Load shell example** or **File → Load solid example** to open
a reproducible patch. **File → New solid model…** starts a separate blank
three-translational-DOF model; converting a populated frame to a solid domain
is not allowed. **Define → Native elements…** defines explicit shell
membrane-plate sections or isotropic solid materials, and accepts an ordered
list of existing node names. Its changes are one undoable model edit. Node
renames preserve connectivity; referenced nodes cannot be deleted until the
assignments and elements referring to them are removed. Geometry changes
are validated before acceptance.

With the case selector and **Run analysis**, the same native OSMG
`ModelBuilder.add_element`, `GenericElement`, dependencies and
OpenSees solver/recorders used by direct agents run in an isolated worker.
Shells can share six-DOF nodes with frame beams, but solids must have their
own three-translation domain. Studio translates the latter to the native
three-dimensional translational domain (historically labeled 3D Truss by
the core). It does not introduce a fictitious truss or rotational DOF.

These element formulations are documented at
[OpenSeesPy ShellMITC4](https://openseespydoc.readthedocs.io/en/stable/src/ShellMITC4.html),
[ElasticMembranePlateSection](https://openseespydoc.readthedocs.io/en/latest/src/elasticMembranePlateSection.html),
[stdBrick](https://openseespydoc.readthedocs.io/en/latest/src/stdBrick.html),
and [ElasticIsotropic](https://openseespydoc.readthedocs.io/en/latest/src/elasticIsotropic.html).
The bounded Studio interface deliberately implements a subset of the native
options and does not substitute another formulation.

Run and inspect the exact same examples without interacting with the GUI:

```sh
python -m osmg.app.cli validate-model examples/studio_shell.osmg.json
python -m osmg.app.cli solve examples/studio_shell.osmg.json --case Axial --steps 2 --output shell-result.json
python -m osmg.app.cli solve examples/studio_solid.osmg.json --case Axial --steps 2 --output solid-result.json
```

Independent selected or batch static cases work; each worker reconstructs
its own domain. The native continuum result path rejects incompatible
modal, SRSS, staged sequence and response-combination execution rather
than silently dropping elements. Native element linear replication is
not supported yet; node batch support and signed pattern assignments are
supported on explicitly selected native-domain nodes. Beam
section-cut diagrams remain available for actual compatible beam members
of a mixed shell-and-frame solve; they are not substituted for continuum
stresses.

In the Results panel, choose **Native element nodal actions** and inspect
the recorded load step and selected element. The exact native element
connectivity is displayed in the viewport, including true shell perimeter
and brick outline/faces. Result exports maintain complete model inputs,
run provenance and named output values. At any recorded step:

- `displacements` and `reactions` are model nodal vectors.
- `member_forces` contains only native beam local end actions (if beams exist).
- `element_nodal_actions` maps each shell/brick to its ordered connected nodes
  with native **global element resisting actions**: [Fx, Fy, Fz, Mx, My, Mz]
  for a shell and [Fx, Fy, Fz] for a brick, in consistent force/moment units.
  These are element actions, not supports' reactions, stress tensors,
  averaged nodal stresses, membrane force per length or design capacities.
- `shell_point_responses` and `brick_point_responses` contain native,
  unaveraged one-based integration-point quantities as documented in
  [continuum demands](native-continuum-demands.md). Shell section resultants
  and generalized deformations use native local axes; brick stress and
  engineering strain tensors use global Cartesian components. Separate
  Results tables and exports label these correctly.

Result verification checks actual named vectors, exact topology, full-load
completion, native recorder width, finite values, run provenance and correct
element/node associations. The patch tests independently verify analytical
axial stiffness and global equilibrium. A unit-force extension of the
provided shell is 0.005 model length units, and the brick is 0.001;
each case records the corresponding per-node resisting action. This is
an elastic benchmark, not a claim of general model stability or engineering
adequacy.

## Structured native meshes

After defining a compatible property, **Define → Native structured mesh…**
generates a validated candidate rectangle (ShellMITC4, in XY/XZ/YZ) or cuboid
(stdBrick). Specify an origin in global coordinates, positive spans, integer
subdivisions and a unique mesh name prefix. The generated adjacent cells share
nodes exactly. Existing coincident nodes are rejected unless you explicitly
opt into exact unambiguous reuse. This is useful for connecting a new shell
mesh to existing compatible frame nodes, but it does not split intersecting
members, weld near-coincident nodes, detect overlap between cells and existing
elements, generate supports or loading, or certify mesh quality. After generation,
use batch assignment to select nodes at an elevation and explicitly
apply the correct three- or six-DOF restraints and signed pattern loads.

Preview reports created/reused nodes and created elements before one undoable
model edit. The same operation is available to a direct caller by
`POST /api/native-mesh` with a complete model object and mesh specification
(example values for an already defined shell section):

```json
{
  "kind": "shell",
  "origin": [0, 0, 0],
  "plane": "XZ",
  "spans": [4, 3],
  "subdivisions": [4, 3],
  "property_name": "Plate",
  "prefix": "Wall",
  "reuse_existing_nodes": false
}
```

Wrap the specification as `{"model": model, "mesh": specification}`. The
response includes `model`, `created_nodes`, `reused_nodes`, and
`created_elements`. For a brick use kind `"brick"`, three spans and division
counts, omit plane and supply a compatible solid material. Direct Python
uses `NativeMeshRequest.model_validate(...)` and `create_native_mesh` from
`osmg.app.native_mesh`. No execution setting or result is part of the
candidate. The test suite verifies multi-element shell and brick axial patch
stiffness, shared node identities and force/reaction equilibrium; no
solver is started during mesh preview.

Additional ready-to-solve, model-only examples are
[the mixed frame-and-wall mesh](../examples/studio_wall_frame_mesh.osmg.json)
and [the connected eight-brick mesh](../examples/studio_brick_mesh.osmg.json).
Open either JSON in Studio or solve the `Axial` case directly. The wall
mesh has nine shared nodes, four ShellMITC4 quadrilaterals and four edge
beam segments. The solid has 27 shared nodes and eight bricks. Both are
restrained axial verification patches with a total applied force of one.
Native full-load reaction sums were -1, with expected top extension
2/600 and 0.001 model length units, respectively.

Model-only revision diffs now identify native elements, property changes
and their effects on element geometry. The portable visual comparison
draws the true shell perimeter and the twelve brick edges, with no
invented diagonals, or derived analysis data in the model history.
