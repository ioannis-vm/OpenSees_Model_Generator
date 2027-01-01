# OSMG Workbench

An offline inspection/reporting GUI for OSMG models and nodal translations.
No server, additional GUI dependency, browser extension or internet connection
is required. It embeds the Plotly JavaScript library that OSMG already uses.
Open the generated HTML with a modern WebGL-enabled browser.

```python
from osmg.workbench import export_workbench

# Given an existing Model and NodeRecorder:
export_workbench(
    model,
    'model.html',
    displacements=recorder.get_data(),
    length_unit='in',
    analysis_name='Wind · static',
)
```

The recorder must contain **displacement**, not acceleration, velocity or an
envelope; its columns are the OSMG NodeRecorder's `(node UID, one-based DOF)`
MultiIndex. Use the model's consistent length unit for the label (no
conversion). The index is displayed verbatim as the recorded step, and may
represent load factor, analysis time or an ordinary row number. Model-only
inspection also works: omit `displacements`.

The explorer lists elements and nodes by their IDs. Pick geometry or use its
searchable navigator; selecting a node exposes unscaled coordinates and
translations. The toolbar switches camera views, geometry layers, recorded
steps and deformation scale. Frames with incomplete/nonfinite translations
remain inspectable, but deformation is disabled; absent values are never
silently treated as zero. 2D model coordinates are shown in the XZ plane.
The camera retains its state when selecting objects and changing layers.

The renderer uses the backend-independent `osmg.graphics.scene` connectivity.
Generic elements can provide explicit local node-index edges and faces, so
shell and solid elements need not be mistaken for lines. Geometry is rendered
as batched WebGL traces, not one trace per member. Unknown topology is listed
without guessing. Faces are triangulated: this is a nodal/chord viewer, not
a higher-order shape-function or stress-contour renderer.

### Real solid-element demo

With OpenSeesPy installed:

```sh
python -m osmg.workbench.demo brick.html
```

The demo creates two stacked OSMG generic `stdBrick` elements, a linear
elastic material and a fixed base. It uses OSMG NativeDependency, StaticLoadCase and Analysis to run four
OpenSees static steps up to a 400 kN lateral load, then exports actual
translations from OSMG’s default node recorder (in metres). The demo checks
support-reaction equilibrium, zero support displacement and linear scaling
of the four recorded displacement steps. The initial deformation scale is 300× to make the small elastic
displacements visible. The OSMG analysis owns and wipes the OpenSees domain; use a separate
process if you have another live model.

### Boundaries

Starting point for a stable GUI, not a full SAP/ETABS replacement: no model
editing, analysis launch, design checks, section offsets/curvature, stress
contours, or local-coordinate force diagrams. All frames are embedded in the
HTML, so large dynamic histories should be sampled before export. Files contain
model and result data; share accordingly. A browser with WebGL is required.
