# Per-member OpenSees geometric transformations

The canonical OSMG model records an explicit native transformation and section
orientation for every elastic frame member:

    {
      "name": "Column",
      "start": "Base",
      "end": "Top",
      "section": "S",
      "transf_type": "PDelta",
      "angle": 0.0
    }

transf_type is one of Linear (default), PDelta or Corotational. These are
the native OpenSees beam-coordinate transformations, passed to
geomTransf through the existing ModelBuilder. They are not SAP/ETABS global
analysis-case switches and do not guarantee identical formulations or
results. In particular, OpenSees' PDelta transformation accounts for
large-P-Delta effects, not every local P-small-delta effect; element
subdivision or other modeling choices may be needed for specific behavior.

angle is a finite section-orientation rotation in radians; nonzero angle is
only supported for 3D. Native local x points from start to end. For a
nonvertical 3D member, the default local y is global +Z projected perpendicular
to local x; angle rotates that reference about local +x, and z = x cross y.
For a vertical member angle sets the azimuth of local z in global XY (projected
perpendicular to x); local y follows z cross x. For 2D, angle must be zero.

The independent static load case applies all its nodal loads proportionally
through one load progression. It is NOT an initially preloaded domain, a
sequential gravity-plus-lateral nonlinear workflow, a load-control stability
study, code-required design analysis, or a guarantee of convergence.

The bounded native API currently supports:

- Linear elastic frame members with nodal and uniform member loads and
  verified section-resultant sampling.
- PDelta and Corotational elastic members with explicitly assigned nodal forces
  and moments. Native nodal displacements, reactions and native local element
  end resisting actions remain available.
- No uniform member load assignments on PDelta or Corotational members until
  those combinations are individually validated. In particular, the official
  OpenSees documentation explicitly warns that 3D Corotational beam-column
  element loads do not work.

The linear static combination tool refuses any model containing a non-Linear
member, even when the user affirms the linear-elastic superposition assumption.
The section-cut resultants and their exact interior extrema likewise require
Linear members. Nonlinear local end actions are native resisting actions,
not section-cut demands, and must not be interpreted using the unloaded or UDL
linear section-diagram formulas.

Native regression checks verify the one-element compressed cantilever's
increased lateral displacement and base moment under PDelta, compare 2D/3D
Corotational responses to independently constructed OpenSees domains, and
verify that rotating a 3D unequal-inertia section by π/2 swaps the expected
bending stiffness.

Transformation and angle are model data, included in model-only fingerprints,
project revision history and named-member semantic differences. Ordinary legacy
beam objects default to Linear with zero angle.

## Native documentation

- [Geometric transformations](https://openseespydoc.readthedocs.io/en/latest/src/geomTransf.html)
- [PDelta transformation and limitation](https://openseespydoc.readthedocs.io/en/stable/src/pdelta.html)
- [Elemental load command and Corotational limitation](https://openseespydoc.readthedocs.io/en/latest/src/eleload.html)
