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
Studio's capabilities reflect the workbench development branch in progress;
consult the corresponding tests and [native analysis contract](static-analysis-api.md)
for the exact supported inputs. **Native** means a Python OSMG capability that
is not necessarily exposed in Studio's model schema, menus, or worker.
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
| New model, units, grids | Blank, grid-only, and structural templates; grids provide coordinate references and drawing aids. [Modeling Process](https://docs.csiamerica.com/help-files/sap/Getting_Started/Modeling_Process.htm), [Example C](https://docs.csiamerica.com/help-files/sap/Example_Problems/Problem_C.htm) | Blank/example frame, declared consistent units, 2D/3D model and orthogonal drawing planes. Native grid system; [building recipe](headless-studio.md) generates explicit spatial framing from named grid lines and levels. A display grid is not yet a full editable structural grid definition. | Grid/level editor with nonuniform coordinates and named elevations; templates preview explicit geometry before commit, no hidden loading or section defaults. Keep model grid metadata distinct from view-only snap grid. SAP's general coordinate grids need not impose an ETABS-style per-story object repository. |
| Define properties | Materials are reusable property definitions referenced by sections; general, library, and specialized sections may be assigned to objects. [Materials](https://docs.csiamerica.com/help-files/sap/Menus/Define/Material/Define_Materials.htm), [General Section](https://docs.csiamerica.com/help-files/sap/Menus/Define/Section_Properties/Frame_Sections/General_Section.htm) | Elastic frame sections with explicit E, G, A, inertias and torsion; weight per length is descriptive unless assigned as load. Native uniaxial materials, sections and extensible elements. | Named material catalog and named sections referencing material, with effective properties inspectable. User-supplied material/section values and modifiers remain engineering inputs, not a code verdict. |
| Draw and select | Distinct draw/select cursor modes; a draw command chooses object properties; joints may be created automatically. Perspective drawing snaps to known geometry rather than inventing an arbitrary point in space. [Draw Mode](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Draw_Mode.htm), [Draw Frame](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Draw_Frame_Cable_Tendon.htm), [Snap To](https://docs.csiamerica.com/help-files/sap/Menus/Draw/Snap_To.htm) | Nodes and members created on exact 2D or 3D orthogonal planes, preview, endpoint/midpoint and grid snap; a midpoint operation establishes actual connectivity. Transactional editing and undo/redo. | Clearly separate selection from drawing, support exact coordinates/length, consistent snap tolerance and priority, selection window/crossing, groups, and connectivity inspection. Perspective view remains an inspection tool unless the target is unambiguous. |
| Edit and replicate | Replication by translation, rotation or reflection can transfer chosen assignments. Groups enable selection/assignment by engineering purpose. [Replicate](https://docs.csiamerica.com/help-files/sap/Menus/Edit/Replicate.htm), [Select Groups](https://docs.csiamerica.com/help-files/sap/Menus/Select/Select/Select_Groups.htm) | Direct model tables/context edits, dependency-aware deletes, member splitting and explicit scripted generation. | Preview-and-commit translation/replicate; select by group, section and level. Transfer assignments only by explicit rule, including orientation of local loads, and remap stable names/references. Reject unresolved overlaps or duplicated physical connections. |
| Assign restraints, property, axes, releases | Assign after selection and inspect the object on right click. Joint restraints use joint axes; frame orientation and end releases are separate assignments. [Joint Restraints](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Joint/Joint_Restraints.htm), [Frame Axes](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Frame/Frame_Local_Axes.htm), [Releases](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Frame/Frame_Releases_and_Partial_Fixity.htm) | Explicit Boolean support DOFs, section assignment, native member end order and contextual inspection. Python builder accepts geometric transformations; the bounded Studio frame request has historically used a linear elastic member. | Member-level transformation and orientation, individually verified bending releases/partial fixity, explicit joint springs and constraints. Show axes and i/j labels; don't emulate a member hinge by freeing the shared joint's rotational DOF. |
| Loads, cases and combinations | Named patterns organize assignments; named analysis cases specify what is applied and how it is solved; result combinations act on computed responses. [Patterns](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Pattern/Define_Load_Patterns.htm), [Cases](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Define_Load_Cases.htm), [Combinations](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Combination/Load_Combination.htm) | Named independent static cases each contain signed nodal and full-length uniform global member loads. Named user-factor linear combinations and governing extrema; no automatic provisions. These static cases currently conflate pattern and case concepts. | Distinct pattern definitions/assignments, reusable cases with explicit pattern factors, and combinations that reference cases, not patterns. Deterministic migration from current named cases without changing the loads. |
| Mass and dynamic functions | Mass derives from explicit mass sources; modal analysis and spectrum/time-history functions are defined independently of static load assignments. [Mass Source](https://docs.csiamerica.com/help-files/sap/Menus/Define/Mass_Source.htm), [Modal Form](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Modal_Form.htm) | Native node mass, modal analysis, transient and pushover solvers; native SRSS nodal spectrum response for diagonal nodal mass. These are not yet general Studio JSON analysis-case types. | Explicit mass ledger and source, modal case first, then spectrum/time-history cases. Record mass origin, period, modal participation, units and damping; never silently infer inertia from the existence of a gravity case. |
| Analyze | Select which cases to execute, automatically satisfy prerequisites, distinguish never run / blocked / incomplete / completed, review solver log. [Set Cases to Run](https://docs.csiamerica.com/help-files/sap/Menus/Analyze/Set_Load_Cases_to_Run_and_Run_Analysis.htm), [Analysis Options](https://docs.csiamerica.com/help-files/sap/Menus/Analyze/Set_Analysis_Options.htm) | One explicit native static request at a time (multiple isolated requests can run concurrently), recorded steps, checked convergence, request fingerprint, run provenance and equilibrium. | Case list, requested action, dependency DAG, progress and completion state, visible actual solver/integrator settings and warnings. Do not label a partial run complete or present stale data as the current model. |
| Inspect and export demands | Select case/combination, force component, output station spacing, step; view diagrams, detailed object output, and tabular results. [Force Diagrams](https://docs.csiamerica.com/help-files/sap/Menus/Display/Show_Forces_Stresses/Show_Forces_Stresses_Frames_Cables_Tendons.htm), [Output Stations](https://docs.csiamerica.com/help-files/sap/Menus/Assign/Frame/Frame_Output_Stations.htm), [Tables](https://docs.csiamerica.com/help-files/sap/Database_Tables/Choose_Tables_For_Form.htm) | Deformed model, step selection, named nodal reactions/displacements and labeled native member end actions, JSON export. [Native uniform-load cut helper](frame-demand-results.md) computes signed station demands and exact extrema under its stated assumptions. | Expose true station-based diagrams/tables and extrema for supported analysis types and combinations; pick a member to inspect signed component, governing case, station and units. Distinguish end action, section cut, and stress. |
| Save, revise, stale output | Automatically lock after analysis; unlocking normally discards results; editing a case invalidates dependent cases. [Model Lock](https://docs.csiamerica.com/help-files/sap/Menus/Options/Locking_and_Unlocking_the_Model.htm), [Case Dependencies](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Define_Load_Cases.htm) | Versioned project files, model-only undo/redo/dirty state, stale in-memory results cleared; local immutable model revisions, compare-and-swap commits and independent snapshot execution. [Project revisions](project-revisions.md) | Use an explicit results-valid / stale state and model-only revision reference. Never mutate a solved snapshot or track run products in model history. An agent can edit a new revision while another solves the old one. |

## Analysis semantics that must not be disguised

### 1. Load patterns are not solve requests

A simple migration can preserve today's convenient one-load-case workflow:
for every existing named static case, create a pattern carrying exactly its
assignments and create an independent static analysis-case definition with a
1.0 reference to that pattern. A new pattern may offer to create the matching
static case, as [SAP2000 does](https://docs.csiamerica.com/help-files/sap/Menus/Define/Load_Cases/Define_Load_Cases.htm),
but the definitions must remain independently inspectable and editable.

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
A model may contain members with different transformation types. Studio should
make these assignments visible and inspectable:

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

A case dialogue can show available analysis algorithms and summarize the
selected members' transformations; it must not silently change all element
definitions. End-release flags, partial-fixity springs and offsets must map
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
previous converged state. Provide three clearly distinguished execution
recipes as their numerical implementations are verified:

1. Independent solve from the initialized model, with the selected loading.
2. State-dependent continuation: solve an explicit preload, require successful
   convergence, keep the committed domain and freeze existing patterns using
   [`loadConst`](https://openseespydoc.readthedocs.io/en/stable/src/loadConst.html).
   Reconfigure the next step with
   [`wipeAnalysis`](https://openseespydoc.readthedocs.io/en/latest/src/wipeAnalysis.html)
   and the next pattern, retaining the domain rather than calling
   [`wipe`](https://openseespydoc.readthedocs.io/en/latest/src/wipe.html).
   Distinguish full post-preload responses from increments relative to the
   preload state. This is not a frozen-tangent linear analysis.
3. A verified linearized solve about a specified committed reference
   stiffness, with that reference identified and only the requested
   incremental loading reported. This remains a separate future feature
   until the implementation and analytical tests establish its meaning.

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
Support explicit nodal/translational/rotational mass, consistent unit handling
and, where implemented, element mass and engineer-selected conversion of
weight to mass. Avoid counting both element mass and the same converted
self-weight. The [CSI mass-source form](https://docs.csiamerica.com/help-files/sap/Menus/Define/Mass_Source.htm)
and the OpenSees [nodal mass command](https://openseespydoc.readthedocs.io/en/latest/src/mass.html)
are useful behavioral references.

Modal cases need positive verified modal properties from the intended
stiffness state, a mass ledger and mode count. The OpenSees
[modal properties](https://openseespydoc.readthedocs.io/en/latest/src/modalProperties.html)
reference explains normalization and participation. Existing OSMG
response-spectrum results are SRSS nodal displacement/relative displacement
estimates under stated diagonal-mass and well-separated-mode assumptions;
do not claim CQC, complete modal force recovery or code spectra until
implemented. For time history, expose acceleration/time units, damping,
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

A useful display should have a case/combination selector, component, step,
automatic or user scale, clear axis/units labels, and a selected-member
detail plot/table. For supported uniform-load elastic members, signed extrema
and physical positions should come from the verified equilibrium solution,
not nearest plotted sample. For future concentrated or changing distributed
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

See [Project revisions](project-revisions.md) for compare-and-swap editing
and immutable snapshots, and [Headless Studio](headless-studio.md) for direct
invocation. Native solving is isolated per request so agents can work on
different snapshots at the same time. All GUI actions should use the same
validated model operations as agent automation. This is not an assertion that
SAP2000 lacks automation: [CSI describes its own API and model/result table
access](https://www.csiamerica.com/products/sap2000/features). OSMG's
opportunity is a transparent, reproducible native OpenSees workflow with
inspectable assumptions, direct data access and no embedded design policy.

## Development sequence and acceptance criteria

Prioritize coherent vertical slices (schema, native translation, GUI/CLI,
results and verification together), not extra menu entries alone.

1. **Complete the linear frame workflow.** Separate patterns and independent
   cases with exact migration; implement signed selected-member load
   inspection, member-oriented axes and station diagrams, table export and
   user-defined combinations. Verify a cantilever, simply supported uniform
   beam, reversed connectivity, inclined 3D member, signed combination and
   intermediate-load-step extrema. Compare end actions and section cuts
   against independent equilibrium/closed-form expectations.
2. **Model creation and assignments.** Named grids/levels, exact templates,
   grouped selection and linear replication with controlled assignment
   copying, reusable material/section properties and supported releases/
   springs. Test topology and shared joint identity, transformation of local
   axes/load direction on edits, section/reference updates, no hidden
   duplicate loads, undo and semantic revision diff.
3. **Case execution and nonlinear geometry.** Expose per-member transformations
   and their supported loads, then explicit pattern application and preload
   dependencies. Verify PDelta response against a documented analytical or
   native benchmark; verify the held-preload/secondary response and its
   absolute/incremental distinction. Refuse unsupported load-formulation
   pairings and invalid superposition. Check blocked prerequisite, partial
   convergence, result invalidation and parallel independent workers.
4. **Mass and dynamic cases.** Build explicit mass sources and modal cases,
   then connect supported spectrum and transient workflows. Test analytical
   single-/multi-DOF benchmarks, modal mass and periods, signed relative
   response before SRSS, time/unit conversions and damping. Do not promise
   results outside the verified modal/transient assumptions.
5. **General OpenSees elements and large models.** Promote the existing
   native element/recorder abstraction into named object definitions with
   explicit topology, units, DOFs, response schemas and rendering primitives;
   start with verified wall/shell/brick examples. Make result data lazy and
   selection-linked rather than rebuilding the viewport for every frame.
   Mixed-DOF and integration-point response assumptions require explicit
   validation and benchmarks.

A slice is finished only when the same model can be created, checked,
executed and inspected from the GUI and a direct programmatic interface;
model changes and execution outputs have independent provenance; unsupported
operations are explicit; and analytical verification tests accompany the
feature. The product is a structural analysis workbench for engineer-reviewed
demands, not an automatic design/checking engine.
