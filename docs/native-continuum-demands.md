# Native continuum integration-point demands

The elastic static Studio workflow now records integration-point responses in
addition to connected-node global resisting actions. The GUI, CLI and API use
the same isolated native OpenSees worker and capture every converged load step,
not only the final increment. The output distinguishes actual integration-point
responses from reactions, member end actions and surface or solid nodal values.

## ShellMITC4 (elastic membrane-plate section)

The native recorders `stresses` and `strains` return **section resultants**
and **generalized section deformations** respectively, not a material stress
tensor. Each named shell has four records, in native one-based point order,
in `steps[].shell_point_responses[name]`:

```json
{"point":1,"resultants":[0,1,0,0,0,0,0,0],"deformations":[0,0.0025,0,0,0,0,0,0]}
```

This is the example at full unit axial load. The exact component convention,
local orthonormal axes, natural coordinates and negative native bending
constitutive sign are in [shell section responses](shell-section-responses.md).
The shear resultants Q1 and Q2 (also labeled Q13 and Q23) are transverse shear
force per unit length. The membrane resultants have force/length units,
bending resultants have moment/length units (dimensionally force),
and curvatures have inverse-length units. Other deformations are dimensionless.

## stdBrick (three-dimensional elastic isotropic material)

The native `stresses` and `strains` recorders return eight records per
named brick in `steps[].brick_point_responses[name]`:

```json
{"point":1,"stresses":[0,0,1,0,0,0],"strains":[0,0,0.0005,0,0,0]}
```

Both vectors follow the exact global Cartesian native order
xx, yy, zz, xy, yz, xz. Stress has force/length² units. The last three
dimensionless strain values are engineering shear gamma, not tensor shear
components (gamma equals twice the corresponding tensor shear strain).
The integration-point natural coordinates are as follows, with a = 1/sqrt(3):

| Point | r | s | t |
|---|---:|---:|---:|
| 1 | -a | -a | -a |
| 2 | -a | -a | a |
| 3 | -a | a | -a |
| 4 | -a | a | a |
| 5 | a | -a | -a |
| 6 | a | -a | a |
| 7 | a | a | -a |
| 8 | a | a | a |

The ordering follows the nested native Gauss quadrature loops; it is **not**
the model's eight-node ordering. The native basis/strain-displacement matrix
and output were verified against OpenSees v3.7.1 source:
[quadrature enumeration](https://github.com/OpenSees/OpenSees/blob/v3.7.1/SRC/element/brick/Brick.cpp#L935-L975),
[Cartesian gradients and engineering shear](https://github.com/OpenSees/OpenSees/blob/v3.7.1/SRC/element/brick/Brick.cpp#L1294-L1345),
[aggregate response and material ordering](https://github.com/OpenSees/OpenSees/blob/v3.7.1/SRC/element/brick/Brick.cpp#L1680-L1831).

## Inspect or consume the results

Run a native shell or solid example and select **Shell section resultants**,
**Shell section deformations**, **Brick stresses**, or **Brick strains**
in Studio's Results panel. Tables contain named elements, native point
numbers, components and dimensional units. CSV uses the exact native numeric
values, explicit units, response convention, selected case, converged step
and run identity. JSON retains full analysis request and response.

Without the GUI:

```sh
python -m osmg.app.cli solve examples/studio_wall_frame_mesh.osmg.json --case Axial --steps 2
python -m osmg.app.cli solve examples/studio_brick_mesh.osmg.json --case Axial --steps 2
```

In native Python static batch execution, opt in using
`StaticCaseOptions(record_element_point_responses=True)`. Four possible
recorder names are `shell_resultants`, `shell_deformations`,
`brick_stresses`, and `brick_strains`, depending on the active element
type. They have explicit point-major component labels. A native
`element_nodal_actions` forces recorder is also installed first, because
evaluating the shell's resisting forces refreshes section state. The core
manifest includes actual recorder labels and execution options.

Each supported response is validated for ordered topology, exact element
and point association, widths, finiteness, and all converged step factors.
To prevent unbounded retained output, a static case is limited to 1,200,000
scalar continuum point response values, in addition to existing model and
step limits; a batch to 2,400,000. Split bigger batches or reduce recorded
steps. These outputs are reproducible derived results and do not form part of
model history.

## Numerical verification and boundaries

Native tests exercise all six solid stress and engineering strain components
using an affine displacement field, and nonuniform fields independently
confirm point ordering; every aggregate point matches the corresponding
native material point response. Shell tests cover membrane extension and
shear, pure bending and twist, transverse shear and nonuniform fields,
including elements rotated out of the global XY plane. They verify native
file recorder ordering and constitutive response. Studio/API/CLI elastic
single-element and connected mesh tests independently check every component
under axial load and reaction equilibrium over multiple recorded steps.
Independent case batch tests check signed reversal and reject missing or
misordered point records.

No extrapolation, nodal averaging, stress contours, section-layer stresses,
shell face stress recovery, design-code interpretation or capacity checks
are implied. The supported continuum formulations remain elastic static,
with the existing explicit connectivity and domain restrictions.
