# Defining elastic frame sections from the bundled W-shape catalog

OSMG includes a historical subset of **283 W shapes** in
`src/osmg/data/sections.json`. Its repository source is the AISC Shapes
Database v15.0 workbook and conversion notebook under `section_data/`.
The repo's existing GPLv3 license and any applicable third-party data
terms remain unchanged. The lookup reads only the existing local data,
does not download or redistribute a new edition, and does not establish
whether any shape/property is current or suitable for a particular project.

Use it as a convenient source of **geometric elastic section properties**,
not a design check, code lookup, material grade assumption, or approved
section selection.

## Direct API or command line (no solver/browser required)

List exact bundled labels or query one shape in native table units:

```sh
python -m osmg.app.section_catalog list --prefix W14
python -m osmg.app.section_catalog query W14X90
```

Query returns native table area (in²), principal moments of inertia and
St. Venant torsional constant (in⁴), approximate catalog weight (lbf/ft)
and basic dimensions (in). Shape labels are matched exactly after case
normalization. Unsupported shapes are not guessed or substituted.

Generate one ready-to-use `SectionInput` JSON object:

```sh
python -m osmg.app.section_catalog elastic-section W14X90 \
    --units N-m --e-mod 200000000000 --g-mod 77000000000 \
    --major-axis local_z --name MainBeam
```

Insert the result in the model's `sections` array and reference its name
in each beam's `section` field. The separate Python interface returns the
same validated object:

```python
from osmg.app.section_catalog import elastic_section, query_shape, list_shapes

section = elastic_section(
    "W14X90",
    units="N-m",
    e_mod=200e9,
    g_mod=77e9,
    major_axis="local_z",
    name="MainBeam",
)
print(section.model_dump(mode="json"))
```

## Units and axis conventions

The supported **explicit force-length systems** are `lb-in`, `lb-ft`,
`kip-in`, `kip-ft`, `N-m`, and `kN-m`. Here lb means pound-force
(lbf). Area and inertia are converted with squared and fourth-power
length scales, respectively. The exact conversion definitions are
1 in = 0.0254 m, 1 ft = 0.3048 m, and 1 lbf = 4.4482216152605 N.
Weight is converted as force per length. E and G must be supplied in
**the selected model force/length² units**; they are not silently converted
or inferred from the unit label. The CLI result is section data, not a
model unit declaration. Set the encompassing model's units consistently.

The AISC catalog columns Ix and Iy are the major and minor principal
moments of inertia, respectively. In the OSMG `SectionInput`,
`inertia` corresponds to `ElasticSection.i_x`, passed as Iz to native
OpenSees; `i_y` corresponds to Iy. For a 2D frame, `inertia` is the
in-plane bending inertia. In a 3D frame, the required `--major-axis`
selects which native local bending axis receives the catalog major
principal inertia:

| Major-axis choice | SectionInput.inertia (native Iz) | SectionInput.i_y (native Iy) |
|---|---|---|
| local_z | catalog Ix (major) | catalog Iy (minor) |
| local_y | catalog Iy (minor) | catalog Ix (major) |

This is an explicit **section principal-axis assignment**, not a rotation
of the member. Member local axis geometry/orientation is defined separately
from its section (e.g., the beam's `angle` in a spatial frame). For a
2D weak-axis model, assigning the major inertia to local_y intentionally
leaves the minor inertia in the 2D bending equation.

The converted `weight_per_length` is a section property and informational
in this workflow. It **does not create an automatic self-weight load**.
Define desired load patterns and factors explicitly.

The catalog command emits machine-readable JSON on stdout and structured
errors on stderr with nonzero status. It has no browser or internet dependency.

## Studio and local JSON API

Choose **Define → Import W-shape from catalog…** in Studio. The dialog lists
the same historical catalog, accepts only recognized explicit model units,
and requires a unique section name, positive E and G in model units, and a
deliberately selected major axis. Preview the converted geometry first.
Changing an input invalidates the preview; Cancel does not edit the model.
Accepting adds one normal editable section and is one undoable model edit.
The preview does not assign the section to a member or add loading.

Agents can obtain the same list from `GET /api/section-catalog` and preview
the identical conversion with `POST /api/section-catalog/preview`, e.g.:

```json
{
  "shape": "W14X90",
  "name": "MainBeam",
  "units": "N-m",
  "e_mod": 200000000000,
  "g_mod": 77000000000,
  "major_axis": "local_z"
}
```

The response envelope contains the exact resolved `shape`, catalog `source`,
and the validated `section` ready to insert into model JSON. Neither endpoint
writes to a model or revision store.
