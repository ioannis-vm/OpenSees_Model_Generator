"""Analytical checks of modal response-spectrum post-processing."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from osmg.analysis.common import PointMass
from osmg.analysis.load_case import ModalLoadCase
from osmg.analysis.response_spectrum import (
    calculate_response_spectrum,
    response_spectrum_from_modal_analysis,
)
from osmg.analysis.solver import ModalAnalysis, ModalAnalysisSettings
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model2D
from osmg.creators.component import BarCreator
from osmg.model_objects.node import Node
from osmg.model_objects.uniaxial_material import Elastic

if TYPE_CHECKING:
    from pathlib import Path


def test_analytical_two_dof_modal_response() -> None:
    """Verify normalization independence and correctly combined relative motion."""
    # Two equal masses connected by equal springs (fixed base, free top).
    # Modal eigenvalues/eigenvectors are known from eigendecomposition of K/m.
    k = 100.0
    m = 2.0
    eigenvalues, modes = np.linalg.eigh(k / m * np.array([[2, -1], [-1, 1]]))
    mode_labels = pd.Index([1, 2], name='mode')
    columns = pd.MultiIndex.from_tuples([(10, 1), (20, 1)], names=['node', 'dof'])
    periods = pd.Series(2.0 * np.pi / np.sqrt(eigenvalues), index=mode_labels)
    # Deliberately change normalization and sign in each mode.
    eigenvectors = pd.DataFrame(
        modes.T * np.array([[-3.0], [5.0]]), index=mode_labels, columns=columns
    )
    masses = pd.Series(m, index=columns)
    spectrum = pd.Series([4.0, 4.0], index=[0.0, 10.0])
    result = calculate_response_spectrum(
        eigenvectors.iloc[:, ::-1],
        periods.iloc[::-1],
        masses,
        spectrum,
        excitation_dof=1,
    )
    expected = (modes.T.sum(axis=1) * 4.0 / eigenvalues)[:, None] * modes.T
    np.testing.assert_allclose(
        result.modal_displacements.reindex(columns=columns), expected
    )
    np.testing.assert_allclose(
        result.srss_displacements().reindex(columns),
        np.linalg.norm(expected, axis=0),
    )
    assert result.srss_relative_displacement(10, 20, 1) == pytest.approx(
        np.linalg.norm(expected[:, 1] - expected[:, 0])
    )
    assert result.modal_properties.effective_mass.sum() == pytest.approx(2 * m)
    assert result.modal_properties.base_shear_magnitude.sum() == pytest.approx(
        2 * m * 4.0
    )


def test_native_opensees_modal_response(tmp_path: Path) -> None:
    """Compare an actual two-mass model's first mode to the closed-form solution."""
    model = Model2D(name='two masses', dimensionality='2D Truss')
    nodes = [
        Node(model.uid_generator, coordinates=(float(x), 0.0)) for x in range(3)
    ]
    for node in nodes:
        model.nodes.add(node)
    material = Elastic(model.uid_generator, name='elastic', e_mod=100.0)
    creator = BarCreator(model)
    for node_i, node_j in pairwise(nodes):
        creator.add(
            tags={'bar'},
            node_i=node_i,
            node_j=node_j,
            eo_i=np.zeros(2),
            eo_j=np.zeros(2),
            transf_type='Linear',
            area=1.0,
            material=material,
        )
    load_case = ModalLoadCase(model=model)
    load_case.fixed_supports[nodes[0].uid] = FixedSupport((True, True))
    for node in nodes[1:]:
        load_case.fixed_supports[node.uid] = FixedSupport((False, True))
        load_case.mass_registry[node.uid] = PointMass((2.0, 0.0))

    analysis = ModalAnalysis(
        model=model,
        load_case=load_case,
        settings=ModalAnalysisSettings(
            num_modes=1, retrieve_basic_forces=False, result_directory=str(tmp_path)
        ),
    )
    analysis.run_modal()
    result = response_spectrum_from_modal_analysis(
        analysis, pd.Series([4.0, 4.0], index=[0.0, 10.0]), excitation_dof=1
    )
    eigenvalues, modes = np.linalg.eigh(50.0 * np.array([[2, -1], [-1, 1]]))
    expected = modes[:, 0] * modes[:, 0].sum() * 4.0 / eigenvalues[0]
    assert result.modal_properties.period.iloc[0] == pytest.approx(
        2.0 * np.pi / np.sqrt(eigenvalues[0])
    )
    np.testing.assert_allclose(
        result.srss_displacements().loc[[(node.uid, 1) for node in nodes[1:]]],
        np.abs(expected),
    )
    assert result.srss_relative_displacement(
        nodes[1].uid, nodes[2].uid, 1
    ) == pytest.approx(abs(expected[1] - expected[0]))


@pytest.mark.parametrize(
    'failure',
    [
        'missing_mode',
        'missing_mass',
        'negative_mass',
        'zero_mass',
        'invalid_period',
        'outside_spectrum',
        'unsorted_spectrum',
        'nan_eigenvector',
        'invalid_dof',
    ],
)
def test_validation(failure: str) -> None:
    """Reject physically invalid and incomplete input instead of extrapolation."""
    index = pd.Index([1], name='mode')
    columns = pd.MultiIndex.from_tuples([(10, 1)], names=['node', 'dof'])
    eigenvectors = pd.DataFrame([[1.0]], index=index, columns=columns)
    periods = pd.Series([1.0], index=index)
    masses = pd.Series([2.0], index=columns)
    spectrum = pd.Series([4.0, 4.0], index=[0.0, 2.0])
    excitation = 1
    if failure == 'missing_mode':
        periods.index = pd.Index([2], name='mode')
    elif failure == 'missing_mass':
        masses.index = pd.MultiIndex.from_tuples([(20, 1)], names=['node', 'dof'])
    elif failure == 'negative_mass':
        masses.iloc[0] = -1.0
    elif failure == 'zero_mass':
        masses.iloc[0] = 0.0
    elif failure == 'invalid_period':
        periods.iloc[0] = -1.0
    elif failure == 'outside_spectrum':
        periods.iloc[0] = 3.0
    elif failure == 'unsorted_spectrum':
        spectrum = spectrum.iloc[::-1]
    elif failure == 'nan_eigenvector':
        eigenvectors.iloc[0, 0] = np.nan
    elif failure == 'invalid_dof':
        excitation = 3
    with pytest.raises(
        ValueError, match=r'labels|positive|finite|outside|Spectrum|DOF'
    ):
        calculate_response_spectrum(
            eigenvectors, periods, masses, spectrum, excitation_dof=excitation
        )
