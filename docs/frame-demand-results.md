# Native frame demands and exact uniform-load section resultants

OSMG's labeled native frame action recorder preserves OpenSees end i and j
in original element-connectivity order, with native local force components
2D: Fx, Fy, Mz; 3D: Fx, Fy, Fz, Mx, My, Mz. These are nodal resisting
actions, not basic-system forces and not conventional section diagrams.

For a standard linear elastic beam without offsets and with a constant
uniform force intensity q along its complete clear length L, use
osmg.analysis.frame_results.uniform_member_actions. The caller must specify
the signed load intensity (force/length) at the recorded load factor, with
coordinates explicitly global or native local, and affirm that the member
has only this uniform member loading (no internal point forces, other
distributed loads, initial strains or inertia). Concentrated nodal forces
and couples are represented by the recorded end actions.

The cut acts on the left-hand portion; positive Fx denotes tension.
At physical distance x from end i the force cut is -F_i - q x, and the
moment cut is -M_i + x (e_x cross F_i) + x² (e_x cross q) / 2.
The computed j-end limit must match native recorded end actions, or the
helper refuses to provide demands. This check does not prove that a
self-equilibrating unmodeled member load is absent: the caller's load
assumption remains necessary.

The table indexed by normalized station (0=start, 1=end) contains signed
local force/moment samples. The extrema table contains each component's
exact signed minimum, maximum, and governing normalized station and
physical distance from i. Linear/quadratic extrema are obtained from
endpoints and analytic interior derivative roots, not a coarse station
sampling grid. First equal station governs a tie. Force and moment units
are consistent with the model, not silently converted.

Python example for an already defined model, named static load case, and
one standard elastic element:

    from osmg.analysis.frame_results import (
        frame_local_force_recorder, frame_end_actions, uniform_member_actions,
    )

    recorder = frame_local_force_recorder(model)
    analysis.recorders["frame_end_actions"] = recorder
    analysis.run_static(load_case)
    action_row = frame_end_actions(recorder).iloc[-1]
    demands = uniform_member_actions(
        action_row, beam,
        uniform_load=(0.0, -4.0),  # global 2D load intensity at this step
        load_coordinates="global",
        stations=(0.0, 0.25, 0.5, 0.75, 1.0),
        member_has_only_uniform_loads=True,
    )
    print(demands.samples)
    print(demands.extrema)

For a unit-load-factor run, supply the case's full uniform force intensity.
For an intermediate static step, supply the intensity multiplied by the
actual load factor. In models with multiple uniform-load assignments, use
the aggregate intensity for that member. Zero vector is valid for
unloaded members; the existing sample_unloaded_member_actions convenience
helper still provides the previous sample-only API.

This feature provides elastic section **demands**, not stress, plastic
capacity, drift code compliance, design optimization, or safety verdicts.
