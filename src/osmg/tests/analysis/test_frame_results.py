"""Native frame-action labels and analytical equilibrium regressions."""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from osmg.analysis.common import UDL, PointLoad
from osmg.analysis.frame_results import (
    frame_end_actions,
    frame_local_force_recorder,
    sample_unloaded_member_actions,
)
from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model
from osmg.core.osmg_collections import BeamColumnAssembly
from osmg.creators.component import BeamColumnCreator
from osmg.model_objects.element import DispBeamColumn, ElasticBeamColumn
from osmg.model_objects.node import Node
from osmg.model_objects.section import ElasticSection


def _build_cantilever(
    model: Model,
    *,
    length: float = 2.0,
    offset: float = 0.0,
    element_type: Literal['elastic', 'disp'] = 'elastic',
) -> tuple[BeamColumnAssembly, ElasticBeamColumn | DispBeamColumn]:
    ndm = int(model.dimensionality[0])
    coords = (
        (offset, 0.0) if ndm == 2 else (offset, 0.0, 0.0),
        (offset + length, 0.0) if ndm == 2 else (offset + length, 0.0, 0.0),
    )
    nodes = [Node(model.uid_generator, c) for c in coords]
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
    element = BeamColumnCreator(model, element_type).define_beamcolumn(
        *nodes, np.zeros(ndm), np.zeros(ndm), 'Linear', section
    )
    assembly = BeamColumnAssembly(model.uid_generator, tags={'beam'})
    assembly.elements.add(element)
    for node in nodes:
        model.nodes.add(node)
        assembly.external_nodes.add(node)
    return assembly, element


@pytest.mark.parametrize('dimensionality', ['2D Frame', '3D Frame'])
@pytest.mark.parametrize('element_type', ['elastic', 'disp'])
def test_native_local_end_actions_and_cuts(
    tmp_path: Path, dimensionality: str, element_type: Literal['elastic', 'disp']
) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model = Model('Cantilever', dimensionality)
    assembly, beam = _build_cantilever(model, element_type=element_type)
    model.components.add(assembly)
    case = StaticLoadCase(model=model)
    if dimensionality == '2D Frame':
        load = (4.0, -6.0, 7.0)
        expected_i = (-4.0, 6.0, 5.0)
        expected_j = (4.0, -6.0, 7.0)
        expected_mid = (4.0, -6.0, 1.0)
        components = ('Fx', 'Fy', 'Mz')
    else:
        # OSMG's horizontal 3D member has local y=global z, local z=-global y.
        load = (5.0, -7.0, 3.0, 2.0, -11.0, 13.0)
        expected_i = (-5.0, -3.0, -7.0, -2.0, 1.0, -17.0)
        expected_j = (5.0, 3.0, 7.0, 2.0, 13.0, 11.0)
        expected_mid = (5.0, 3.0, 7.0, 2.0, 6.0, 14.0)
        components = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
    case.fixed_supports[beam.nodes[0].uid] = FixedSupport((True,) * len(load))
    case.load_registry.nodal_loads[beam.nodes[1].uid] = PointLoad(load)
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    recorder = frame_local_force_recorder(model)
    analysis.recorders['frame_end_actions'] = recorder
    analysis.run_static(case, num_steps=4)
    actions = frame_end_actions(recorder)
    assert list(actions.columns) == [
        (beam.uid, end, c) for end in ('i', 'j') for c in components
    ]
    assert np.allclose(actions.index, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(actions.loc[1.0, beam.uid]['i'], expected_i)
    assert np.allclose(actions.loc[1.0, beam.uid]['j'], expected_j)
    assert np.allclose(actions.loc[0.5, beam.uid]['j'], np.array(expected_j) / 2)
    if isinstance(beam, ElasticBeamColumn):
        cut = sample_unloaded_member_actions(
            actions.iloc[-1],
            beam,
            stations=(0.0, 0.5, 1.0),
            member_has_no_member_loads=True,
        )
        assert np.allclose(cut.loc[0.0], -np.array(expected_i))
        assert np.allclose(cut.loc[0.5], expected_mid)
        assert np.allclose(cut.loc[1.0], expected_j)


def test_multiple_members_keep_explicit_order(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model = Model('Two cantilevers', '2D Frame')
    assembly1, beam1 = _build_cantilever(model)
    assembly2, beam2 = _build_cantilever(model, offset=5.0)
    # Deliberately reverse the insertion order to ensure native recorder
    # columns map to requested element tags, not dictionary/UID sorting.
    model.components.add(assembly2)
    model.components.add(assembly1)
    case = StaticLoadCase(model=model)
    for beam, load in ((beam1, 3.0), (beam2, 8.0)):
        case.fixed_supports[beam.nodes[0].uid] = FixedSupport((True, True, True))
        case.load_registry.nodal_loads[beam.nodes[1].uid] = PointLoad(
            (load, 0.0, 0.0)
        )
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    recorder = frame_local_force_recorder(model)
    analysis.recorders['actions'] = recorder
    analysis.run_static(case)
    data = frame_end_actions(recorder).iloc[-1]
    assert data.loc[beam1.uid, 'j', 'Fx'] == pytest.approx(3.0)
    assert data.loc[beam2.uid, 'j', 'Fx'] == pytest.approx(8.0)


def test_member_loads_are_not_unloaded_diagrams(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model = Model('Uniformly loaded cantilever', '2D Frame')
    assembly, beam = _build_cantilever(model)
    model.components.add(assembly)
    case = StaticLoadCase(model=model)
    case.fixed_supports[beam.nodes[0].uid] = FixedSupport((True, True, True))
    case.load_registry.component_udl[assembly.uid] = UDL((0.0, 3.0))
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    recorder = frame_local_force_recorder(model)
    analysis.recorders['actions'] = recorder
    analysis.run_static(case)
    data = frame_end_actions(recorder).iloc[-1]
    with pytest.raises(ValueError, match='explicit confirmation'):
        sample_unloaded_member_actions(
            data, beam, stations=(0.0, 1.0), member_has_no_member_loads=False
        )
    with pytest.raises(ValueError, match='violate unloaded-member equilibrium'):
        sample_unloaded_member_actions(
            data, beam, stations=(0.0, 1.0), member_has_no_member_loads=True
        )


def test_ineligible_members_and_schema_are_rejected() -> None:
    model = Model('Filtered frame', '2D Frame')
    assembly, beam = _build_cantilever(model)
    model.components.add(assembly)
    with pytest.raises(ValueError, match='distinct supported frame elements'):
        frame_local_force_recorder(model, ignore_by_tag={'beam'})
    recorder = frame_local_force_recorder(model)
    # A same-width but differently ordered native response is not a valid
    # declaration of the supported frame localForce convention.
    labels = recorder.response_components
    assert labels is not None
    labels[beam.uid] = tuple(reversed(labels[beam.uid]))
    with pytest.raises(ValueError, match='known frame end-action schema'):
        frame_end_actions(recorder)
