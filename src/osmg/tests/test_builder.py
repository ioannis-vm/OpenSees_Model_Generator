"""Tests for the thin named structural model builder."""

from pathlib import Path

import pytest

from osmg.core.model import Model2D
from osmg.model_objects.element import GenericElement, NativeDependency
from osmg.preprocessing.builder import ModelBuilder


def test_named_model_and_cases() -> None:
    builder = ModelBuilder('Frame', '2D Frame', units='kN, m, s')
    base = builder.node('Base', 0.0, 0.0)
    top = builder.node('Top', 0.0, 3.0)
    assert isinstance(builder.model, Model2D)
    assert builder.nodes['Base'] is base
    assert builder.model.nodes.retrieve_by_name('Top') is top
    builder.elastic_section('S', e_mod=200e6, area=0.02, inertia=8e-5)
    assembly = builder.beam('Column', base, 'Top', 'S', subdivisions=2)
    assert builder.members['Column'] is assembly
    assert builder.model.components[assembly.uid] is assembly
    assert len(assembly.elements) == 2
    first = builder.static_case('First')
    builder.fix('Base')
    second = builder.static_case('Second')
    assert first.fixed_supports[base.uid] == (True, True, True)
    assert second.fixed_supports[base.uid] == (True, True, True)
    builder.fix(top, *(True, False, False))
    assert first.fixed_supports[top.uid] == (True, False, False)
    assert second.fixed_supports[top.uid] == (True, False, False)
    builder.nodal_load('First', 'Top', 1.0, -2.0, 0.0)
    builder.nodal_load('First', top, 0.0, -3.0, 5.0)
    assert first.load_registry.nodal_loads[top.uid] == (1.0, -5.0, 5.0)
    assert not second.load_registry.nodal_loads
    builder.member_udl('First', 'Column', 1.0, -2.0)
    assert builder.member_udl('First', assembly, 0.0, -3.0) == (1.0, -5.0)
    assert first.load_registry.component_udl[assembly.uid] == (1.0, -5.0)
    assert not second.load_registry.component_udl
    with pytest.raises(ValueError, match='2 global distributed'):
        builder.member_udl('First', 'Column', 1.0, 2.0, 3.0)
    with pytest.raises(ValueError, match='finite'):
        builder.member_udl('First', 'Column', 1.0, float('inf'))
    assert first.load_registry.component_udl[assembly.uid] == (1.0, -5.0)
    assert builder.load_cases.model is builder.model


def test_builder_validation_leaves_model_unchanged() -> None:
    with pytest.raises(ValueError, match='dimensionality'):
        ModelBuilder('Invalid', '2D', units='kN, m')  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='unit convention'):
        ModelBuilder('Invalid', '2D Frame', units='')
    builder = ModelBuilder('Frame', '2D Frame', units='kN, m')
    base = builder.node('Base', 0.0, 0.0)
    builder.node('Top', 0.0, 3.0)
    builder.node('Coincident', 0.0, 0.0)
    with pytest.raises(ValueError, match='Duplicate node'):
        builder.node('Base', 1.0, 1.0)
    with pytest.raises(ValueError, match='2 coordinates'):
        builder.node('Invalid', 0.0, 1.0, 2.0)
    with pytest.raises(ValueError, match='finite'):
        builder.node('Invalid', float('nan'), 0.0)
    assert len(builder.model.nodes) == 3

    with pytest.raises(ValueError, match='positive'):
        builder.elastic_section('Invalid', e_mod=-1, area=0.02, inertia=1)
    builder.elastic_section('S', e_mod=200e6, area=0.02, inertia=8e-5)
    with pytest.raises(ValueError, match='Member length'):
        builder.beam('Invalid', 'Base', 'Coincident', 'S')
    with pytest.raises(ValueError, match='subdivisions'):
        builder.beam('Invalid', 'Base', 'Top', 'S', subdivisions=0)
    with pytest.raises(KeyError):
        builder.beam('Invalid', 'Base', 'Unregistered', 'S')
    assert not builder.model.components
    builder.beam('Column', 'Base', 'Top', 'S')
    with pytest.raises(ValueError, match='already connects'):
        builder.beam('Duplicate', 'Top', 'Base', 'S')
    assert len(builder.members) == len(builder.model.components) == 1

    other = ModelBuilder('Other', '2D Frame', units='kN, m')
    foreign = other.node('Base', 0.0, 0.0)
    assert foreign.uid == base.uid
    with pytest.raises(ValueError, match='belong to this model'):
        builder.fix(foreign)
    with pytest.raises(ValueError, match='3 boolean'):
        builder.fix(base, *(True, False))
    with pytest.raises(KeyError, match='Unknown static load case'):
        builder.nodal_load('Misspelled', base, 1.0, 1.0, 0.0)
    assert not builder.load_cases.static
    case = builder.static_case('Gravity')
    with pytest.raises(ValueError, match='Duplicate load case'):
        builder.static_case('Gravity')
    with pytest.raises(ValueError, match='3 nodal load'):
        builder.nodal_load('Gravity', base, 0.0, 1.0)
    with pytest.raises(ValueError, match='finite'):
        builder.nodal_load('Gravity', base, 0.0, float('inf'), 0.0)
    assert not case.load_registry.nodal_loads


def test_generic_element_escape_hatch() -> None:
    builder = ModelBuilder('Generic', '2D Truss', units='kN, m')
    i = builder.node('I', 0.0, 0.0)
    j = builder.node('J', 1.0, 0.0)
    dependency = NativeDependency('uniaxialMaterial', 'Elastic', 1, (1000.0,))
    element = GenericElement(
        builder.model.uid_generator,
        [i, j],
        'Truss',
        (0.1, 1),
        dependencies=(dependency,),
        required_ndm=2,
        required_ndf=2,
    )
    assembly = builder.add_element('NativeBar', element)
    assert assembly.elements[element.uid] is element
    assert tuple(assembly.external_nodes.values()) == (i, j)

    with pytest.raises(ValueError, match='frame model'):
        builder.beam('Beam', 'I', 'J', 'S')


def test_elastic_cantilever_and_truss_solve(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    solver = pytest.importorskip('osmg.analysis.solver')

    # Beam: end displacement P L^3/(3EI), base reaction P, base moment P L.
    frame = ModelBuilder('Cantilever', '2D Frame', units='kN, m')
    base = frame.node('Base', 0.0, 0.0)
    tip = frame.node('Tip', 3.0, 0.0)
    frame.elastic_section('S', e_mod=200e6, area=0.02, inertia=8e-5)
    frame.beam('B', 'Base', 'Tip', 'S')
    frame.fix('Base')
    gravity = frame.static_case('Gravity')
    frame.nodal_load('Gravity', 'Tip', 0.0, -10.0, 0.0)
    frame_dir = tmp_path / 'frame'
    frame_dir.mkdir()
    analysis = solver.Analysis(
        frame.model, solver.AnalysisSettings(result_directory=str(frame_dir))
    )
    analysis.run_static(gravity)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    reaction = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    assert disp[tip.uid, 2] == pytest.approx(-10 * 3**3 / (3 * 200e6 * 8e-5))
    assert reaction[base.uid, 2] == pytest.approx(10.0)
    assert reaction[base.uid, 3] == pytest.approx(30.0)

    # Truss: P L/EA displacement with transverse motion restrained.
    bar = ModelBuilder('Truss', '2D Truss', units='kN, m')
    fixed = bar.node('Fixed', 0.0, 0.0)
    free = bar.node('Free', 3.0, 0.0)
    bar.elastic_material('Steel', e_mod=200e6)
    bar.truss('Rod', fixed, free, area=0.02, material='Steel')
    bar.fix(fixed)
    bar.fix(free, *(False, True))
    tensile = bar.static_case('Tension')
    bar.nodal_load('Tension', free, 10.0, 0.0)
    bar_dir = tmp_path / 'truss'
    bar_dir.mkdir()
    analysis = solver.Analysis(
        bar.model, solver.AnalysisSettings(result_directory=str(bar_dir))
    )
    analysis.run_static(tensile)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    reaction = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    assert disp[free.uid, 1] == pytest.approx(10 * 3 / (200e6 * 0.02))
    assert reaction[fixed.uid, 1] == pytest.approx(-10.0)


def test_3d_beam_and_explicit_section_properties(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    solver = pytest.importorskip('osmg.analysis.solver')
    frame = ModelBuilder('3D beam', '3D Frame', units='kN, m')
    base = frame.node('Base', 0.0, 0.0, 0.0)
    tip = frame.node('Tip', 3.0, 0.0, 0.0)
    with pytest.raises(ValueError, match='3D frame section requires'):
        frame.elastic_section('S', e_mod=200e6, area=0.02, inertia=8e-5)
    frame.elastic_section(
        'S',
        e_mod=200e6,
        area=0.02,
        inertia=8e-5,
        g_mod=80e6,
        i_y=8e-5,
        j_mod=4e-5,
    )
    frame.beam('B', base, tip, 'S')
    frame.fix(base)
    case = frame.static_case('Gravity')
    frame.nodal_load('Gravity', tip, 0.0, -10.0, 0.0, 0.0, 0.0, 0.0)
    analysis = solver.Analysis(
        frame.model, solver.AnalysisSettings(result_directory=str(tmp_path))
    )
    analysis.run_static(case)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    assert disp[tip.uid, 2] == pytest.approx(-10 * 3**3 / (3 * 200e6 * 8e-5))


def test_generic_element_named_builder_solve(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    solver = pytest.importorskip('osmg.analysis.solver')
    builder = ModelBuilder('3D native truss', '3D Truss', units='kN, m')
    fixed = builder.node('Fixed', 0.0, 0.0, 0.0)
    free = builder.node('Free', 3.0, 0.0, 0.0)
    builder.add_element(
        'NativeBar',
        GenericElement(
            builder.model.uid_generator,
            [fixed, free],
            'Truss',
            (0.02, 1),
            dependencies=(
                NativeDependency('uniaxialMaterial', 'Elastic', 1, (200e6,)),
            ),
            required_ndm=3,
            required_ndf=3,
        ),
    )
    builder.fix(fixed)
    builder.fix(free, *(False, True, True))
    case = builder.static_case('Tension')
    builder.nodal_load('Tension', free, 10.0, 0.0, 0.0)
    analysis = solver.Analysis(
        builder.model, solver.AnalysisSettings(result_directory=str(tmp_path))
    )
    analysis.run_static(case)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    reaction = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    assert disp[free.uid, 1] == pytest.approx(10 * 3 / (200e6 * 0.02))
    assert reaction[fixed.uid, 1] == pytest.approx(-10.0)
