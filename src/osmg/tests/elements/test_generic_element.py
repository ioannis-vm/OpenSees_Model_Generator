"""Regression tests for declarative native elements and result schemas."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osmg.analysis.common import PointLoad
from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.recorders import ElementRecorder
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model
from osmg.core.osmg_collections import ComponentAssembly
from osmg.model_objects.element import GenericElement, NativeDependency
from osmg.model_objects.node import Node

BRICK_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)
BRICK_COORDS = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
    (0.0, 1.0, 1.0),
)


def brick_model() -> tuple[Model, GenericElement]:
    model = Model('Unit cube', '3D Truss')
    nodes = [Node(model.uid_generator, coords) for coords in BRICK_COORDS]
    component = ComponentAssembly(model.uid_generator, tags={'solid'})
    material = NativeDependency('nDMaterial', 'ElasticIsotropic', 1, (1000.0, 0.25))
    brick = GenericElement(
        model.uid_generator,
        nodes,
        'stdBrick',
        (1,),
        dependencies=(material,),
        render_faces=BRICK_FACES,
    )
    component.elements.add(brick)
    for node in nodes:
        model.nodes.add(node)
        component.external_nodes.add(node)
    model.components.add(component)
    return model, brick


def test_brick_static(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model, brick = brick_model()
    case = StaticLoadCase(model=model)
    for node in brick.nodes:
        fixed = bool(np.isclose(node.coordinates[0], 0.0))
        case.fixed_supports[node.uid] = FixedSupport((fixed, True, True))
        if not fixed:
            case.load_registry.nodal_loads[node.uid] = PointLoad((0.25, 0.0, 0.0))
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    stresses = tuple(
        f'gp{point}_{component}'
        for point in range(1, 9)
        for component in ('xx', 'yy', 'zz', 'xy', 'yz', 'xz')
    )
    recorder = ElementRecorder(
        uid_generator=model.uid_generator,
        file_name='stresses',
        recorder_type='Element',
        elements=(brick.uid,),
        element_arguments=('stresses',),
        number_of_significant_digits=12,
        output_time=True,
        response_components={brick.uid: stresses},
    )
    analysis.recorders['solid_stress'] = recorder
    analysis.run_static(case)
    displacement = analysis.recorders['default_node'].get_data().iloc[-1]
    reaction = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    fixed_nodes = [
        node.uid for node in brick.nodes if np.isclose(node.coordinates[0], 0.0)
    ]
    loaded_nodes = [
        node.uid for node in brick.nodes if np.isclose(node.coordinates[0], 1.0)
    ]
    # Constrained uniaxial strain modulus E*(1-nu)/[(1+nu)*(1-2nu)]=1200.
    # Unit force over unit cross-section and unit length: ux=1/1200.
    assert np.allclose([displacement[node, 1] for node in loaded_nodes], 1 / 1200)
    assert np.isclose(sum(reaction[node, 1] for node in fixed_nodes), -1.0)
    data = recorder.get_data()
    assert data.columns.names == ['element', 'response']
    assert data.shape == (1, 48)
    for gp in range(1, 9):
        assert np.allclose(
            data.loc[1.0, brick.uid][[f'gp{gp}_{c}' for c in ('xx', 'yy', 'zz')]],
            [1.0, 1 / 3, 1 / 3],
        )
    assert 'default_basic_force' not in analysis.recorders


def test_validation() -> None:
    model, brick = brick_model()
    with pytest.raises(ValueError, match='ndm=3 and ndf=3'):
        GenericElement(
            model.uid_generator, brick.nodes, 'stdBrick', (1,), required_ndf=6
        )
    with pytest.raises(ValueError, match='requires ndm=3, ndf=3'):
        brick.validate_domain(3, 6)
    with pytest.raises(ValueError, match='local node topology'):
        GenericElement(
            model.uid_generator,
            brick.nodes,
            'stdBrick',
            (1,),
            render_faces=((0, 1, 8),),
        )
    with pytest.raises(ValueError, match='Unsupported native definition'):
        NativeDependency('wipe', 'bad', 1)
    with pytest.raises(ValueError, match='Unsupported OpenSees scalar'):
        NativeDependency('nDMaterial', 'ElasticIsotropic', 1, (float('nan'),))


def test_heterogeneous_schema_and_independent_raw_view(tmp_path: Path) -> None:
    model, _ = brick_model()
    path = tmp_path / 'results'
    path.write_text('1 3 4 5\n')
    recorder = ElementRecorder(
        uid_generator=model.uid_generator,
        file_name=str(path),
        recorder_type='Element',
        elements=(3, 7),
        element_arguments=('force',),
        number_of_significant_digits=6,
        output_time=True,
        response_components={3: ('force',), 7: ('x', 'y')},
    )
    assert isinstance(recorder.get_data(update_index=False).columns, pd.RangeIndex)
    labeled = recorder.get_data()
    assert list(labeled.columns) == [(3, 'force'), (7, 'x'), (7, 'y')]
    assert labeled.loc[1.0, (7, 'y')] == 5
    recorder.response_components[7] = ('x',)
    with pytest.raises(ValueError, match='expects 2 response columns'):
        recorder.get_data()


def test_dependency_dedup_and_conflict(tmp_path: Path) -> None:
    """Two cubes share one material; conflicting definitions must error."""
    ops = pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model, brick = brick_model()
    nodes = [Node(model.uid_generator, (x + 2.0, y, z)) for x, y, z in BRICK_COORDS]
    component = ComponentAssembly(model.uid_generator, tags={'solid'})
    brick_2 = GenericElement(
        model.uid_generator,
        nodes,
        'stdBrick',
        brick.arguments,
        dependencies=brick.dependencies,
        render_faces=BRICK_FACES,
    )
    component.elements.add(brick_2)
    for node in nodes:
        model.nodes.add(node)
        component.external_nodes.add(node)
    model.components.add(component)
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    try:
        analysis.opensees_define_model()
        assert set(ops.getEleTags()) == {brick.uid, brick_2.uid}
        brick_2.dependencies = (
            NativeDependency('nDMaterial', 'ElasticIsotropic', 1, (2000.0, 0.25)),
        )
        with pytest.raises(ValueError, match='Conflicting native dependency'):
            analysis.opensees_define_model()
    finally:
        ops.wipe()


def test_collection_init_and_isolation() -> None:
    """Fresh dataclass-backed collections must be usable and independent."""
    first = Model('First', '3D Truss')
    second = Model('Second', '3D Truss')
    node = Node(first.uid_generator, (0.0, 0.0, 0.0))
    first.nodes.add(node)
    assert first.nodes[node.uid] is node
    assert not second.nodes
    assert not second.components
