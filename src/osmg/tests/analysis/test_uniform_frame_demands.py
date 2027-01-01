"""Analytical, native OpenSees regressions for uniform member demands."""

from pathlib import Path

import numpy as np
import pytest

from osmg.analysis.common import UDL, PointLoad
from osmg.analysis.frame_results import (
    frame_end_actions,
    frame_local_force_recorder,
    uniform_member_actions,
)
from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model
from osmg.core.osmg_collections import BeamColumnAssembly
from osmg.creators.component import BeamColumnCreator
from osmg.model_objects.element import ElasticBeamColumn
from osmg.model_objects.node import Node
from osmg.model_objects.section import ElasticSection


def _beam(
    end_coords: tuple[float, ...],
) -> tuple[Model, BeamColumnAssembly, ElasticBeamColumn]:
    dimension = len(end_coords)
    model = Model('Uniformly loaded member', f'{dimension}D Frame')
    nodes = [
        Node(model.uid_generator, coords)
        for coords in ((0.0,) * dimension, end_coords)
    ]
    section = ElasticSection(
        model.uid_generator,
        'elastic',
        1000.0,
        2.0,
        0.25,
        0.5,
        400.0,
        0.1,
        0.0,
    )
    beam = BeamColumnCreator(model, 'elastic').define_beamcolumn(
        *nodes,
        np.zeros(dimension),
        np.zeros(dimension),
        'Linear',
        section,
    )
    assert isinstance(beam, ElasticBeamColumn)
    assembly = BeamColumnAssembly(model.uid_generator, tags={'beam'})
    assembly.elements.add(beam)
    for node in nodes:
        model.nodes.add(node)
        assembly.external_nodes.add(node)
    model.components.add(assembly)
    return model, assembly, beam


def test_simply_supported_exact_midspan_extremum(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model, assembly, beam = _beam((6.0, 0.0))
    case = StaticLoadCase(model=model)
    case.fixed_supports[beam.nodes[0].uid] = FixedSupport((True, True, False))
    case.fixed_supports[beam.nodes[1].uid] = FixedSupport((False, True, False))
    case.load_registry.component_udl[assembly.uid] = UDL((0.0, -4.0))
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    recorder = frame_local_force_recorder(model)
    analysis.recorders['native_actions'] = recorder
    analysis.run_static(case)
    actions = frame_end_actions(recorder).iloc[-1]
    assert np.allclose(actions[beam.uid, 'i'], [0.0, 12.0, 0.0])
    assert np.allclose(actions[beam.uid, 'j'], [0.0, 12.0, 0.0])
    # Do not sample midspan: extrema must still find it analytically.
    result = uniform_member_actions(
        actions,
        beam,
        uniform_load=(0.0, -4.0),
        load_coordinates='global',
        stations=(0.0, 1.0),
        member_has_only_uniform_loads=True,
    )
    assert np.allclose(result.samples['Mz'], [0.0, 0.0])
    moment = result.extrema.loc['Mz']
    assert moment['max'] == pytest.approx(4.0 * 6.0**2 / 8)
    assert moment['max_station'] == pytest.approx(0.5)
    assert moment['max_distance'] == pytest.approx(3.0)
    assert result.extrema.loc['Fy', 'min'] == pytest.approx(-12.0)
    assert result.extrema.loc['Fy', 'max'] == pytest.approx(12.0)
    assert result.extrema.loc['Fy', 'min_station'] == pytest.approx(0.0)
    assert result.extrema.loc['Fy', 'max_station'] == pytest.approx(1.0)


def test_inclined_2d_cantilever_combined_udl_and_tip_force(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    # L=5, native local x=(.6,.8), local y=(-.8,.6).
    # q_local=(2,-3), P_tip_local=(4,1), M_tip=2.
    model, assembly, beam = _beam((3.0, 4.0))
    global_udl = (3.6, -0.2)
    case = StaticLoadCase(model=model)
    case.fixed_supports[beam.nodes[0].uid] = FixedSupport((True, True, True))
    case.load_registry.component_udl[assembly.uid] = UDL(global_udl)
    case.load_registry.nodal_loads[beam.nodes[1].uid] = PointLoad((1.6, 3.8, 2.0))
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    recorder = frame_local_force_recorder(model)
    analysis.recorders['native_actions'] = recorder
    analysis.run_static(case, num_steps=2)
    actions = frame_end_actions(recorder)
    assert np.allclose(actions.iloc[-1][beam.uid, 'i'], [-14.0, 14.0, 30.5])
    assert np.allclose(actions.iloc[-1][beam.uid, 'j'], [4.0, 1.0, 2.0])
    result = uniform_member_actions(
        actions.iloc[-1],
        beam,
        uniform_load=global_udl,
        load_coordinates='global',
        stations=(0.0, 0.5, 1.0),
        member_has_only_uniform_loads=True,
    )
    assert result.local_uniform_load == pytest.approx((2.0, -3.0))
    assert np.allclose(result.samples.loc[0.0], [14.0, -14.0, -30.5])
    assert np.allclose(result.samples.loc[0.5], [9.0, -6.5, -4.875])
    assert np.allclose(result.samples.loc[1.0], [4.0, 1.0, 2.0])
    assert result.extrema.loc['Mz', 'max_station'] == pytest.approx(14 / 15)
    assert result.extrema.loc['Mz', 'max'] == pytest.approx(13 / 6)
    assert result.extrema.loc['Mz', 'min'] == pytest.approx(-30.5)
    assert result.extrema.loc['Fx', 'max'] == pytest.approx(14.0)
    assert result.extrema.loc['Fx', 'min'] == pytest.approx(4.0)

    # Same result when explicit local components are given. At an intermediate
    # step, use the intensity at that load factor, not the full case intensity.
    local = uniform_member_actions(
        actions.iloc[-1],
        beam,
        uniform_load=(2.0, -3.0),
        load_coordinates='local',
        stations=(0.0, 0.5, 1.0),
        member_has_only_uniform_loads=True,
    )
    assert np.allclose(local.samples, result.samples)
    half = uniform_member_actions(
        actions.iloc[0],
        beam,
        uniform_load=(1.0, -1.5),
        load_coordinates='local',
        stations=(0.0, 0.5, 1.0),
        member_has_only_uniform_loads=True,
    )
    assert np.allclose(half.samples, result.samples / 2)
    with pytest.raises(ValueError, match='uniform-member equilibrium'):
        uniform_member_actions(
            actions.iloc[0],
            beam,
            uniform_load=(2.0, -3.0),
            load_coordinates='local',
            stations=(0.0, 1.0),
            member_has_only_uniform_loads=True,
        )


def test_3d_cantilever_biaxial_uniform_load_axial_torsion(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    # L=4, native local x=global x, y=global z, z=-global y.
    # q_local=(2,-5,3), P_tip_local=(4,7,-2), M_tip_local=(3,-4,5).
    model, assembly, beam = _beam((4.0, 0.0, 0.0))
    global_udl = (2.0, -3.0, -5.0)
    case = StaticLoadCase(model=model)
    case.fixed_supports[beam.nodes[0].uid] = FixedSupport((True,) * 6)
    case.load_registry.component_udl[assembly.uid] = UDL(global_udl)
    case.load_registry.nodal_loads[beam.nodes[1].uid] = PointLoad(
        (4.0, 2.0, 7.0, 3.0, -5.0, -4.0)
    )
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    recorder = frame_local_force_recorder(model)
    analysis.recorders['native_actions'] = recorder
    analysis.run_static(case)
    actions = frame_end_actions(recorder).iloc[-1]
    assert np.allclose(actions[beam.uid, 'i'], [-12.0, 13.0, -10.0, -3.0, 20.0, 7.0])
    assert np.allclose(actions[beam.uid, 'j'], [4.0, 7.0, -2.0, 3.0, -4.0, 5.0])
    result = uniform_member_actions(
        actions,
        beam,
        uniform_load=global_udl,
        load_coordinates='global',
        stations=(0.0, 0.5, 1.0),
        member_has_only_uniform_loads=True,
    )
    assert result.local_uniform_load == pytest.approx((2.0, -5.0, 3.0))
    assert np.allclose(
        result.samples.loc[0.0], [12.0, -13.0, 10.0, 3.0, -20.0, -7.0]
    )
    assert np.allclose(result.samples.loc[0.5], [8.0, -3.0, 4.0, 3.0, -6.0, 9.0])
    assert np.allclose(result.samples.loc[1.0], [4.0, 7.0, -2.0, 3.0, -4.0, 5.0])
    assert result.extrema.loc['Mz', 'max_station'] == pytest.approx(0.65)
    assert result.extrema.loc['Mz', 'max'] == pytest.approx(9.9)
    assert result.extrema.loc['My', 'max_station'] == pytest.approx(5 / 6)
    assert result.extrema.loc['My', 'max'] == pytest.approx(-10 / 3)
    assert result.extrema.loc['Mx', 'min'] == pytest.approx(3.0)
    assert result.extrema.loc['Mx', 'max'] == pytest.approx(3.0)
    assert result.extrema.loc['Mx', 'max_station'] == 0.0
    with pytest.raises(ValueError, match='explicit confirmation'):
        uniform_member_actions(
            actions,
            beam,
            uniform_load=global_udl,
            load_coordinates='global',
            stations=(0.0, 1.0),
            member_has_only_uniform_loads=False,
        )
    with pytest.raises(ValueError, match='3 finite force intensities'):
        uniform_member_actions(
            actions,
            beam,
            uniform_load=(1.0, 2.0),
            load_coordinates='local',
            stations=(0.0, 1.0),
            member_has_only_uniform_loads=True,
        )
