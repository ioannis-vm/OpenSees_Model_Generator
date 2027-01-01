# Studio workflow reference: SAP2000, with OpenSees semantics

**Purpose.** Make OSMG Studio familiar to a structural engineer working on a
deadline: the sequence of decisions, assignments, analyses, and demand
inspection should feel like SAP2000. This is a behavioral reference, not an
attempt to reproduce the appearance, all capabilities, file formats, or
proprietary analysis implementation of SAP2000. Design-code checking, member
sizing, capacity verification, and automatic code-generated combinations are
outside scope.

The reference below is based on CSI's public SAP2000 documentation and the
OpenSeesPy command reference, checked January 1, 2027. The descriptions of
Studio's capabilities reflect the workbench development snapshot including
the native retained-state sequence, the explicit case-batch API, and the
Studio and headless modal/spectrum workflows. Consult the corresponding tests and
[native analysis contract](static-analysis-api.md) for exact supported inputs.
**Studio** denotes a GUI action available in this snapshot. **Headless/API**
denotes a validated direct CLI, JSON or Python service without implying a GUI
command. **Native** denotes a lower-level Python capability.
**Next** means proposed implementation, not an existing capability.

## The engineering workflow to preserve

The organizing sequence is the one in CSI's
[Modeling Process](https://docs.csiamerica.com/help-files/sap/Getting_Started/Modeling_Process.htm):

1. Create the model, select its dimensionality and units, and establish grids
   or generate a starting template.
2. Define reusable properties, load patterns and, if needed, mass sources.
3. Draw objects, establish connectivity, select objects and assign properties,
   restraints, loads, and connection behavior. Inspect assignments.
4. Define how the loads are analyzed, including any prerequisite analysis
   cases. Define result combinations separately.
5. Select cases to run; inspect completion, warnings, and the actual model and
   analysis state associated with the results.
6. Select a case or result combination, component, and step. View the
   deformed shape, force diagrams, detailed tables, and governing demands.
7. Make a deliberate model revision, retain the model lineage, and invalidate
   incompatible results. Rerun only when requested.

The same decisions and model definitions should be available through the
desktop UI, JSON, Python and CLI. The GUI is one client of the model, not a
separate model format or the only way to execute an engineering workflow.

## Workflow and capability gap matrix

| Workflow | SAP2000 behavior (public reference) | Studio / OSMG now | Next target |
|---|---|---|---|
| New model, units, grids | Blank, grid-only, and structural templates; grids provide coordinate references and drawing aids. [Modeling Process](https://docs.csiamerica.com/help-files/sap/Getting_Started/Modeling_Process.htm), [Example C](https://docs.csiamerica.com/help-files/sap/Example_Problems/Problem_C.htm) | **Studio:** reference-consistent blank/draft or example frames, declared units, 2D/3D and exact orthogonal drawing planes, [building templates and named reference grids/levels](modeling-productivity.md), with explicit section/loads, validated preview, downloadable recipe and one undoable expansion. Named datums label and snap drawing coordinates; editing datums never moves nodes. **Headless:** the same model-only recipe plus reusable patterns and continuous model generation. | Add more structural templates, live selection/filtering and richer story/level views without hidden parametric constraints, loading or section defaults. |
| Define properties | Materials are reusable property definitions referenced by sections; general, library, and specialized sections may be assigned to objects. [Materials](https://docs.csiamerica.com/help-files/sap/Menus/Define/Material/Define_Materials.htm), [General Section](https://docs.csiamerica.com/help-files/sap/Menus/Define/Section_Properties/Frame_Sections/General_Section.htm) | **Studio:** named elastic sections, explicit E, G, area, inertias, torsion and weight per length (informational unless applied). **Studio and headless:** [historical bundled W-shape catalog](section-catalog.md) supplies geometry for 283 shapes with explicit units and principal-axis mapping; E and G are engineer-supplied. Studio previews and imports a normal editable section. Named explicit elastic shell sections and isotropic solid materials are also supported in [native model definitions](native-element-model-schema.md). The core exposes generic native declarative element and dependency objects. | Reusable named material definitions across formulations; additional section and element families by explicit inputs, not automated grades or design checks. |
| Draw and select | Distinct draw/select cursor modes; a draw command chooses object properties; joints may be created automatically. Perspective drawing snaps to known geometry rather than inventing an arbitrary point in space. [Draw Mode](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Draw_Mode.htm), [Draw Frame](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Draw_Frame_Cable_Tendon.htm), [Snap To](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Snap_To.htm) | **Studio:** distinct draw/select, connected node/member construction on exact 2D or orthogonal 3D planes, preview, grid/endpoint/midpoint snap, orthogonal/exact lengths, connected midpoint split and transactional undo/redo. Named nonuniform construction datums and multi-object selection dialog by name, section or elevation. | Canvas window/crossing and persistent group selections; consistent snap tolerance and priority, connectivity inspection, and explicit selection count. Perspective view remains inspection unless target geometry is unambiguous. |
| Edit and replicate | Replication by translation, rotation or reflection can transfer chosen assignments. Groups enable selection/assignment by engineering purpose. [Replicate](https://docs.csiamerica.com/help-files/sap/Menus/Edit/Replicate.htm), [Select Groups](https://docs.csiamerica.com/help-files/sap/Menus/Select/Select/Select_Groups.htm) | **Studio and headless:** named tables and contextual edits, dependency-aware deletes, member splitting, [previewable multi-object assignment and linear replication](bulk-model-editing.md), explicit opt-in support/load/mass copying and undo/redo. Batch section, restraint and signed nodal pattern loads. Coincident nodes/names are rejected, not welded. | Batch move, mirror/radial replication and persistent groups; rotate local directions and remap names explicitly. |
| Assign restraints, property, axes, releases | Assign after selection and inspect the object on right click. Joint restraints use joint axes; frame orientation and end releases are separate assignments. [Joint Restraints](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Joint/Joint_Restraints.htm), [Frame Axes](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Frame/Frame_Local_Axes.htm), [Releases](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Frame/Frame_Releases_and_Partial_Fixity.htm) | **Studio and native static request:** fixed DOFs, sections, i/j ordering, explicit per-member Linear/PDelta/Corotational and 3D local angle, including member property dialog. [Transformation contract](member-transformations.md) validates orientation and rejects uniform member loads on non-Linear members and invalid linear superposition. | Named/batch property and restraint assignments, axis visualization and validated bending releases, partial fixity, rigid offsets, springs and constraints. Preserve physical orientation when connectivity is reversed; do not fake a frame release by unfixing a shared joint. |
| Loads, cases and combinations | Named patterns organize assignments; named analysis cases specify what is applied and how it is solved; result combinations act on computed responses. [Patterns](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Pattern/Define_Load_Patterns.htm), [Cases](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Define_Load_Cases.htm), [Combinations](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Combination/Load_Combination.htm) | **Studio and model schema:** distinct reusable patterns and assignments, independent static cases with explicit simultaneous pattern factors, named user-factor response-combination definitions. Legacy inline cases remain valid but cannot mix assignment sources. **Headless:** solve each case with its actual factored patterns, or combine compatible linear completed results and identify governing extrema. No automatic code factors or self-weight loading. | Complete batch pattern assignments and combination result browsing in Studio; combination diagrams only under the verified compatible linear contract. Define dependent analysis recipes separately from run selection, and clearly show effective loads before execution. |
| Mass and dynamic functions | Mass derives from explicit mass sources; modal analysis and spectrum/time-history functions are defined independently of static load assignments. [Mass Source](https://docs.csiamerica.com/help-files/sap/Menus/Define/Mass_Source.htm), [Modal Form](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Modal_Form.htm) | **Headless/native:** [named explicit diagonal nodal mass sources, modal cases and SRSS spectrum cases](modal-response-spectrum.md) are model definitions and revision-diff data; isolated modal/spectrum CLI and Python run actual unstressed Linear eigenanalysis and modal displacements/participations and unsigned SRSS nodal or relative peaks. **Studio:** model-only mass source, modal and explicit spectrum editors with safe references, isolated native execution, period/participation tables, projected eigenvector shapes and unsigned SRSS nodal/relative demand tables. Low-level transient/pushover remain native. | Explicit engineer-defined weight-to-mass rules, later verified time-history inputs/damping, CQC, modal member demands and missing-mass treatment; no automatic adequacy or code spectra. |
| Analyze | Select which cases to execute, automatically satisfy prerequisites, distinguish never run / blocked / incomplete / completed, review solver log. [Set Cases to Run](https://docs.csiamerica.com/help-files/sap/Menus/Analyze/Set_Load_Cases_to_Run_and_Run_Analysis.htm), [Analysis Options](https://docs.csiamerica.com/help-files/sap/Menus/Analyze/Set_Analysis_Options.htm) | **Studio:** single static cases or explicit Set Cases to Run dialog, independent sequential/parallel batch execution, per-case success/partial failure, cached in-session inspection without rerun and actual native step/result provenance. **Headless/API:** explicit case selection, bounded parallel [independent batch API](batch-analysis-api.md), partial/failed outcomes and checked complete results. **Studio, API and native Python:** [retained-state static sequence](static-sequence.md) with named staged load additions, separate run step counts, converged domain carryover and not-run successors; total response inspection. Not a frozen tangent solve. | Unify the independent, sequence and dynamic case selection and ephemeral result browsers without conflating their different execution contracts. Keep solver settings visible; never mix independent, sequential or frozen-reference analysis semantics. |
| Inspect and export demands | Select case/combination, force component, output station spacing, step; view diagrams, detailed object output, and tabular results. [Force Diagrams](https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Forces_Stresses/Show_Forces_Stresses_Frames_Cables_Tendons.htm), [Output Stations](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Frame/Frame_Output_Stations.htm), [Tables](https://docs.csiamerica.com/help-files/sap/Database_Tables/Choose_Tables_For_Form.htm) | **Studio:** deformed shape, recorded-step selector, named displacement/reaction/end-action tables and JSON/CSV export; selected-member diagram/detail uses the demand API for verified Linear member section cuts, signed components and exact governing stations. **Native/API:** [uniform-load cut and result convention](frame-demand-results.md), exact extrema and checked provenance. Non-Linear member end actions are available but not reconstructed section diagrams. ShellMITC4 and stdBrick results include exact native connected-node global resisting actions, separate from frame end actions; native topology, labels and provenance are verified. [Native integration-point demands](native-continuum-demands.md) add shell section resultants/deformations and brick stress/engineering strain tables and exports, verified against native constitutive patch tests. | Full-model force-diagram overlays and case/compatible-combination browsing, governing stations and source in exportable tables; contour interpolation or averaging only with explicit verified methods. |
| Save, revise, stale output | Automatically lock after analysis; unlocking normally discards results; editing a case invalidates dependent cases. [Model Lock](https://docs.csiamerica.com/help-files/sap/Menus/Options/Locking_and_Unlocking_the_Model.htm), [Case Dependencies](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Define_Load_Cases.htm) | **Studio:** versioned project files, model-only undo/redo/dirty state, stale result clearing, opt-in local revision history/commit/diff/revert UI with conflict-safe compare-and-swap. **Headless/API:** reference-valid draft validation, immutable model snapshots, compare-and-swap commits and independent execution; [revision contract](project-revisions.md) excludes run selection/results. | Connect per-case status and inspectable results to immutable model/request identities, explicit dependency invalidation, and clear revision comparison in the user workflow. Never make edits to a solved snapshot or store analysis products in model revisions. |

## Analysis semantics that must not be disguised

### 1. Load patterns are not solve requests

Studio now exposes distinct pattern and case definitions. Existing inline
cases remain valid, or can be deliberately converted to a pattern carrying
the same assignments and a case referencing that pattern with factor 1.0.
The schema forbids mixing nonempty inline assignments and a case's pattern
factor map. A creation convenience can offer a matching case, as
[SAP2000 does](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Define_Load_Cases.htm),
provided both definitions remain independently inspectable and editable.
See [the headless pattern example](headless-studio.md) and the
[explicit batch execution API](batch-analysis-api.md).

For example, suppose an engineer explicitly supplies `Dead` and `Wind`
patterns. A named analysis case may reference the two patterns with signed
factors and an analysis method. An additive result combination instead
uses outputs from named cases that have already been solved. A model can
define one without executing it. Never turn a result combination into an
implicit rerun with new loading, or invent factors from project type or
jurisdiction.

This distinction matters especially for nonlinear behavior: simultaneous
gravity and lateral loading, or lateral loading after gravity, may have a
different response than independent solves added together. The factors,
loading order, and analysis assumptions are engineer-supplied. Keep
self-weight and additional load contributions explicit (one reviewed source
of member self-weight, no silent double counting). CSI likewise treats
[self-weight as a pattern-level choice](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Pattern/Define_Load_Patterns.htm).

OpenSees compiles actual applied loads to
[load patterns with time series](https://openseespydoc.readthedocs.io/en/latest/src/plainPattern.html).
Record the selected pattern factors and time-series convention in the
execution manifest, and maintain the separate model/request fingerprints.

### 2. OpenSees member transformations are not a SAP global nonlinear switch

CSI's [Geometric Nonlinearity Parameters](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Static/Nonlinear/Geometric_Nonlinearity_Parameters.htm)
belong to the nonlinear case definition. In OpenSees, beam-column coordinate
transformation is an element-level choice, made using
[`geomTransf`](https://openseespydoc.readthedocs.io/en/latest/src/geomTransf.html).
A model may contain members with different transformation types. Studio's
frame property editor now exposes these assignments; see
[the verified native transformation contract](member-transformations.md):

- **Linear:** reference-geometry transformation for independent linear-elastic
  calculations, subject to other element/material/constraint assumptions.
- **PDelta:** beam-column transformation with second-order effects
  ([OpenSees reference](https://openseespydoc.readthedocs.io/en/stable/src/pdelta.html)).
  This is not every form of geometric nonlinearity.
- **Corotational:** moving element basis for geometrically nonlinear member
  behavior. Element load support depends on formulation; the
  [OpenSees element-load reference](https://openseespydoc.readthedocs.io/en/latest/src/eleload.html)
  specifically warns about 3D corotational beam-column element loads.
  Do not silently ignore or approximate a load when the requested
  formulation cannot apply it.

A future case dialogue can show available analysis algorithms and summarize
the selected members' transformations; it must not silently change all
element definitions. The current API rejects uniform member loads on
PDelta/Corotational members and the linear combination and section-cut
tools refuse non-Linear models/members where their assumptions do not hold. End-release flags, partial-fixity springs and offsets must map
to native formulation-specific capabilities, not arbitrary generic Boolean
flags. The [elastic beam-column reference](https://openseespydoc.readthedocs.io/en/latest/src/elasticBeamColumn.html)
documents its particular release options. For unsupported release/element
combinations, reject the request or use an explicitly modeled and separately
verified connection representation.

Local-axis orientation affects section stiffness, loading and output.
Expose the element i-to-j axis, the transverse reference basis, right-hand
sign convention, and local vs global assignments. Reversing connectivity
must not silently flip the intended physical load or attachment. For
3D members, verify the reference vector is not parallel to the member.
For 2D, the native OpenSees X-Y plane may be displayed as X-Z elevation
in Studio; that is a presentation mapping, not permission to reinterpret
load or rotational component labels.

### 3. Preload and frozen tangent analyses are distinct

CSI has a separate [Stiffness to Use](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Stiffness_to_Use.htm)
setting for a linear analysis about a previously established nonlinear
state. Such a linear case does not include the earlier gravity load in
its reported incremental loading, and additional nonlinearity is not
considered in that linear increment.

Do not claim this behavior merely because OpenSees can continue from a
previous converged state. Keep three clearly distinguished execution recipes:

1. **Implemented, Studio and headless/API:** independent solve from the
   initialized model, with the selected simultaneous pattern factors.
   Batch runs remain independent from one another.
2. **Implemented, Studio, API, headless and native Python:** [state-dependent static continuation](static-sequence.md).
   Solve an explicit preload, require successful
   convergence, keep the committed domain and freeze existing patterns using
   [`loadConst`](https://openseespydoc.readthedocs.io/en/stable/src/loadConst.html).
   Reconfigure the next step with
   [`wipeAnalysis`](https://openseespydoc.readthedocs.io/en/latest/src/wipeAnalysis.html)
   and the next pattern, retaining the domain rather than calling
   [`wipe`](https://openseespydoc.readthedocs.io/en/latest/src/wipe.html).
   The native sequence returns total committed displacements, reactions and
   local end actions at each stage's own load factor, with explicit case
   scales and failed/not-run stages. It does not return incremental deltas
   automatically, does not reinitialize between stages, and is not frozen
   tangent analysis. It has bounded fixed-support elastic-frame scope; the
   model stores named ordered cases/scales, and run step counts stay outside
   model revisions.
3. **Not implemented:** a verified linearized solve about a specified
   committed reference stiffness, with that reference identified and only
   the requested incremental loading reported. This remains a separate
   future feature until implementation and analytical tests establish
   its meaning.

Cases depending on earlier states need a declared dependency graph and cannot
reuse a stale or failed prerequisite. A fresh worker can deterministically
reproduce the necessary predecessor states; unrelated workers never share a
process-global OpenSees domain. Algebraic superposition is allowed only for
compatible independent linear responses, or a deliberately implemented and
verified common fixed-reference linearization. PDelta, Corotational or
nonlinear material assignments are not automatically linear merely because
the section material is elastic.

### 4. Mass, modes, analysis controls and completion

A mass source is a physically different definition from a force pattern.
The model schema now supports named, explicit diagonal nodal translational
mass and rotational inertia; they are not automatically calculated from
weight. Future element mass and engineer-selected weight-to-mass conversion
must specify their source and consistent units. Avoid counting both element mass and the same converted
self-weight. The [CSI mass-source form](https://docs.csiamerica.com/help-files/sap/Menus/Define/Mass_Source.htm)
and the OpenSees [nodal mass command](https://openseespydoc.readthedocs.io/en/latest/src/mass.html)
are useful behavioral references.

Modal cases need positive verified modal properties from the intended
stiffness state, a mass ledger and mode count. The OpenSees
[modal properties](https://openseespydoc.readthedocs.io/en/latest/src/modalProperties.html)
reference explains normalization and participation. The
[headless modal and SRSS workflow](modal-response-spectrum.md) stores named
mass/modal/spectrum definitions in the model and runs an isolated native
child process when explicitly requested. It checks unstressed Linear
members, diagonal nodal masses and modal bounds, and reports labeled
periods, participation properties, signed modal contributions and unsigned
SRSS nodal/relative peak estimates under well-separated-mode assumptions.
Studio exposes native modal and spectrum runs with a schematic projected
eigenvector view, directional participation and unsigned peak tables. It
does not automatically combine directions; CQC, complete modal force
recovery, prestressed modal states
and code spectra remain outside current support. For time history, expose acceleration/time units, damping,
sampling and integration settings, and whether reported displacements or
accelerations are relative/absolute (see
[UniformExcitation](https://openseespydoc.readthedocs.io/en/latest/src/uniformExcitation.html)).

OpenSees analysis is assembled from explicit solver components
([Analysis Commands](https://openseespydoc.readthedocs.io/en/latest/src/analysiscmds.html)).
The actual algorithm, system, constraints, integrator, test and tolerances
used are run provenance. A native
[`analyze`](https://openseespydoc.readthedocs.io/en/stable/src/analyze.html)
failure must surface as a failure, not a successful full-load result.
Expose requested vs completed steps and final load/time state, relevant
warnings, and equilibrium checks appropriate to the analysis. A partial
response may be useful for diagnosis but must be marked partial and cannot
become a completed source case for combinations.

## Viewing engineering demands, not just plots

The CSI [internal-force conventions](https://docs.csiamerica.com/help-files/sap/Output/Frame_Element_Internal_Forces_Output_Conventions.htm)
distinguish signed internal section forces and moments from a pair of nodal
end actions. OSMG currently preserves the native local resisting actions;
do not rename them into a conventional section diagram without a documented
equilibrium and sign transformation. See
[OSMG frame-demand conventions](frame-demand-results.md).

The current Studio selected-member detail dialog calls the native
section-demand API and shows signed component curves, exact governing
min/max positions and units for supported Linear members, for the selected
recorded step. The [uniform-load result contract](frame-demand-results.md)
derives section cuts from actual recorded end actions and factored loads;
the exact extrema come from the verified equilibrium solution, not the
nearest plotted point. The remaining display target is a full-model
case/compatible-combination selector and member-force overlays in addition
to selected-member detail plots and tables. For future concentrated or changing distributed
loads, station selection must include discontinuity sides and actual
connection/offset boundaries. A result-combination envelope must identify
the controlling source or combination separately for each response; its
individual extreme values do not constitute one simultaneous force vector
or a valid deformed shape. For shells/solids, expose native response location
and whether contour values are raw integration-point data, extrapolated,
or averaged; those are different representations. CSI likewise provides
[shell stress averaging options](https://help.csiamerica.com/help/sap2000/26/26.0.0/SAP2000/WebHelp/Menus/Display/Show_Forces_Stresses/Display_Shell_Stresses.htm).

## Model revisions, analysis artifacts and agent automation

The engineering model, including named load-case definitions and user-supplied
combination factors, is versioned; the selected execution case, step count,
native results and run records are not. OSMG can preserve the intent of SAP's
model lock without forcing deletion of separately exported result files:
warn or clear the current result view on incompatible model change, keep
explicitly exported results identifiable by their immutable model/request
fingerprint, and do not treat them as results for the new head revision.

See [Project revisions](project-revisions.md) for the available Studio and
direct compare-and-swap history, revision diff and non-destructive revert,
and [Headless Studio](headless-studio.md) and the
[local batch analysis API](batch-analysis-api.md) for direct invocation. Native solving is isolated per request so agents can work on
different snapshots at the same time. All GUI actions should use the same
validated model operations as agent automation. This is not an assertion that
SAP2000 lacks automation: [CSI describes its own API and model/result table
access](https://www.csiamerica.com/products/sap2000/features). OSMG's
opportunity is a transparent, reproducible native OpenSees workflow with
inspectable assumptions, direct data access and no embedded design policy.

## Development sequence and acceptance criteria

Prioritize coherent vertical slices (schema, native translation, GUI/CLI,
results and verification together), not extra menu entries alone.

1. **New model, grid and template workflow.** Named nonuniform datum grids
   and levels, model-only template recipe, preview and atomic undo now work
   in Studio and through the direct interface. Extend to more structural
   templates and detailed level/section/assignment views.
2. **Selection, replication and assignment productivity.** Explicit
   multi-object selection by name, section and elevation, linear replication,
   opt-in copying and batch section/restraint/nodal pattern assignments now
   work. Add canvas window/crossing, persistent groups, mirror/radial
   operations and more compatible assignment types; preserve connectivity,
   local axes and unambiguous explicit load definitions.
3. **Reusable material and connection properties.** Catalog import with
   explicit units, material properties and principal axis now works. Introduce
   named material reuse and visible effective properties. Add only validated releases, partial fixity,
   offsets and springs with explicit native semantics. Test a released
   simply supported beam, rigid offsets/clear length, reversed connectivity,
   unequal 3D principal inertias and local-axis rotations; fail closed for
   unsupported formulations. Preserve the existing signed demand checks.
4. **Analysis selection, dependencies and result browsing.** Studio now
   supports explicit independent case selection, per-case completion/failure
   and browsing current complete results without model-history commits.
   Retained-state sequences now have explicit ordered load additions,
   stage/status display and total response labeling. Integrate their result
   browsing with the broader analysis workspace. Keep any future frozen-tangent option
   distinct. Finish compatible linear combination browsing, full-model
   member-force overlays and exact station tables. Verify actual case
   selection, partial/blocked runs, native equilibrium, provenance, model-edit
   invalidation and concurrent independent workers.
5. **Mass and modal/spectrum UI, then dynamic cases.** Studio now edits and
   inspects explicit nodal mass sources, modal cases and SRSS spectrum
   definitions and executes the same verified direct workflow. It shows
   projected mode shapes, participation and unsigned SRSS responses correctly,
   never as a simultaneous deformed shape. Extend with independently verified
   time-history settings and response types; test unit conversions,
   damping, modal normalization, relative response and unsupported-state
   rejection. No automatic code spectrum/adequacy decision.
6. **General OpenSees elements and larger models.** ShellMITC4 and stdBrick
   now use the native element/recorder abstraction in canonical Studio,
   API and CLI models, with 6/3 DOF domain distinction, verified topology,
   static patch tests, global nodal resisting actions and CSV/JSON. Extend
   beyond verified integration-point stress/strain and section resultants to more
   formulations and explicit compatible coupling constraints. Cache topology and load results
   as needed. Mixed-DOF and integration-point response assumptions need
   explicit validation and analytical benchmarks.

A slice is finished only when the same model can be created, checked,
executed and inspected from the GUI and a direct programmatic interface;
model changes and execution outputs have independent provenance; unsupported
operations are explicit; and analytical verification tests accompany the
feature. The product is a structural analysis workbench for engineer-reviewed
demands, not an automatic design/checking engine.
