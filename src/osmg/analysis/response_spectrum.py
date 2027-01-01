"""Linear response-spectrum post-processing for diagonal nodal mass models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from osmg.core.common import NDF, NDM

if TYPE_CHECKING:
    from osmg.analysis.solver import ModalAnalysis


@dataclass(frozen=True)
class ResponseSpectrumResult:
    """
    Modal responses to a single excitation direction.

    Modal responses retain their signs (relative to each mode's peak
    generalized coordinate). SRSS values are unsigned peak estimates, not
    a simultaneous displacement state. Do not use them as a signed
    deformed shape or subtract two independently combined peaks for drift.
    """

    modal_displacements: pd.DataFrame
    modal_properties: pd.DataFrame
    excitation_dof: int

    def srss_displacements(self) -> pd.Series:
        """Return the SRSS estimate for each labeled node and DOF."""
        return self.modal_displacements.pow(2).sum(axis=0).pow(0.5).rename('SRSS')

    def srss_relative_displacement(
        self, node_i: int, node_j: int, dof: int
    ) -> float:
        """
        Obtain an SRSS displacement difference between two nodes.

        Differences are formed within each mode, before modal combination.
        Dividing by the relevant story height gives a drift ratio for
        that pair of nodes, where appropriate.
        """
        relative = (
            self.modal_displacements[node_j, dof]
            - self.modal_displacements[node_i, dof]
        )
        return float(np.linalg.norm(relative.to_numpy()))


def _align_series(
    data: pd.Series, reference: pd.Index, description: str
) -> np.ndarray:
    """
    Convert to numeric values aligned by exact response labels.

    Raises:
        ValueError: If labels are inconsistent or values are non-finite.
    """
    if (
        not data.index.is_unique
        or len(data) != len(reference)
        or data.index.nlevels != reference.nlevels
        or list(data.index.names) != list(reference.names)
        or not reference.isin(data.index).all()
    ):
        msg = f'{description} labels must exactly match the eigenvector labels.'
        raise ValueError(msg)
    values = data.reindex(reference).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        msg = f'{description} must contain finite values.'
        raise ValueError(msg)
    return values


def calculate_response_spectrum(
    eigenvectors: pd.DataFrame,
    periods: pd.Series,
    nodal_masses: pd.Series,
    spectrum: pd.Series,
    *,
    excitation_dof: int,
) -> ResponseSpectrumResult:
    """
    Calculate modal nodal responses and properties for a linear system.

    Eigenvector rows are labeled with mode IDs; columns are a two-level
    MultiIndex named ('node', 'dof'), with one-based OpenSees DOF numbers.
    Periods are keyed by mode; the diagonal nodal mass terms are keyed by
    the same (node, dof) labels as the columns, explicitly including zeros.
    The spectrum is a Series of pseudo-spectral accelerations in model
    length/time² units, indexed by strictly increasing periods in model
    time units. Multiply a spectrum given in g by the model-unit value of
    gravitational acceleration before calling. Only interpolation within
    the supplied spectrum's period range is permitted.

    The excitation DOF must be a translational direction. The calculation
    assumes a classical linear system with diagonal nodal masses and
    uniform support excitation. SRSS is appropriate for well-separated
    modes; closely spaced modes may require CQC, which is not implemented.
    No missing-mass correction or modal force recovery is performed.

    Returns:
        Modal properties and signed modal nodal displacement contributions,
        which can be combined with the result object's SRSS methods.

    Raises:
        ValueError: If modal, mass or spectrum data is incomplete or invalid.
    """
    columns = eigenvectors.columns
    if (
        eigenvectors.empty
        or not eigenvectors.index.is_unique
        or not columns.is_unique
        or not isinstance(columns, pd.MultiIndex)
        or list(columns.names) != ['node', 'dof']
    ):
        msg = 'Eigenvectors require unique modes and (node, dof) column labels.'
        raise ValueError(msg)
    dofs = columns.get_level_values('dof')
    if excitation_dof not in {1, 2, 3} or excitation_dof not in dofs:
        msg = 'Excitation DOF must be a present, one-based translational DOF.'
        raise ValueError(msg)
    phi = eigenvectors.to_numpy(dtype=float)
    if not np.isfinite(phi).all():
        msg = 'Eigenvectors must contain finite values.'
        raise ValueError(msg)
    period_values = _align_series(periods, eigenvectors.index, 'Period')
    mass_values = _align_series(nodal_masses, columns, 'Mass')
    if (period_values <= 0.0).any() or (mass_values < 0.0).any():
        msg = 'Modal periods must be positive and nodal masses nonnegative.'
        raise ValueError(msg)
    spectrum_periods = spectrum.index.to_numpy(dtype=float)
    spectrum_sa = spectrum.to_numpy(dtype=float)
    min_ordinates = 2
    if (
        len(spectrum_periods) < min_ordinates
        or not np.isfinite(spectrum_periods).all()
        or (spectrum_periods < 0.0).any()
        or (np.diff(spectrum_periods) <= 0.0).any()
    ):
        msg = (
            'Spectrum must have at least two increasing finite nonnegative periods.'
        )
        raise ValueError(msg)
    if not np.isfinite(spectrum_sa).all() or (spectrum_sa < 0.0).any():
        msg = 'Spectrum acceleration ordinates must be finite and nonnegative.'
        raise ValueError(msg)
    if (period_values < spectrum_periods[0]).any() or (
        period_values > spectrum_periods[-1]
    ).any():
        msg = 'Modal periods lie outside the supplied response spectrum.'
        raise ValueError(msg)

    influence = np.asarray(dofs == excitation_dof, dtype=float)
    generalized_mass = (phi**2) @ mass_values
    if (generalized_mass <= 0.0).any() or not np.isfinite(generalized_mass).all():
        msg = 'Each mode must have finite positive generalized mass.'
        raise ValueError(msg)
    if (influence @ mass_values) <= 0.0:
        msg = 'No nodal mass is assigned to the excitation direction.'
        raise ValueError(msg)
    modal_excitation = phi @ (mass_values * influence)
    gamma = modal_excitation / generalized_mass
    effective_mass = modal_excitation**2 / generalized_mass
    sa = np.interp(period_values, spectrum_periods, spectrum_sa)
    modal_q = gamma * sa * (period_values / (2.0 * np.pi)) ** 2
    modal_properties = pd.DataFrame(
        {
            'period': period_values,
            'spectral_acceleration': sa,
            'generalized_mass': generalized_mass,
            'participation_factor': gamma,
            'effective_mass': effective_mass,
            'generalized_displacement': modal_q,
            'base_shear_magnitude': effective_mass * sa,
        },
        index=eigenvectors.index,
    )
    modal_displacements = eigenvectors.mul(
        modal_properties['generalized_displacement'], axis=0
    )
    return ResponseSpectrumResult(
        modal_displacements, modal_properties, excitation_dof
    )


def response_spectrum_from_modal_analysis(
    analysis: ModalAnalysis, spectrum: pd.Series, *, excitation_dof: int
) -> ResponseSpectrumResult:
    """
    Use an executed OSMG ModalAnalysis and its nodal mass registry.

    This convenience function is for models whose mass is assigned
    exclusively through the nodal mass registry. It cannot infer mass
    embedded in arbitrary OpenSees element commands. Known nonzero
    element mass or density is rejected; do not use this helper for
    models with element-based or non-diagonal mass.

    The spectrum must use the model's acceleration units, not fractions
    of g. See calculate_response_spectrum for all assumptions.

    Returns:
        Response-spectrum modal properties and nodal displacements.

    Raises:
        ValueError: If results are unavailable or the model is incompatible.
    """
    if not len(analysis.periods) or 'default_node' not in analysis.recorders:
        msg = 'Execute the modal analysis before calculating spectrum responses.'
        raise ValueError(msg)
    dimensionality = analysis.model.dimensionality
    if not 1 <= excitation_dof <= NDM[dimensionality]:
        msg = 'Excitation DOF must correspond to a translational model direction.'
        raise ValueError(msg)
    ndf = NDF[dimensionality]
    for component in analysis.model.components.values():
        if component.tags & analysis.settings.ignore_by_tag:
            continue
        for element in component.elements.values():
            if getattr(element, 'rho', 0.0) or getattr(element, 'mass', 0.0):
                msg = 'Response-spectrum helper requires exclusively nodal mass.'
                raise ValueError(msg)

    eigenvectors = analysis.recorders['default_node'].get_data()
    periods = pd.Series(
        analysis.periods,
        index=pd.Index(range(1, len(analysis.periods) + 1), name='mode'),
    )
    nodal_masses = analysis.load_case.mass_registry
    nodes = eigenvectors.columns.get_level_values('node').unique()
    if set(nodal_masses) - set(nodes):
        msg = 'Nodal mass registry contains a node absent from modal results.'
        raise ValueError(msg)
    for mass in nodal_masses.values():
        if len(mass) != ndf:
            msg = 'Nodal mass DOF count must match the model.'
            raise ValueError(msg)
    mass_values = [
        nodal_masses[node][dof - 1] if node in nodal_masses else 0.0
        for node, dof in eigenvectors.columns
    ]
    return calculate_response_spectrum(
        eigenvectors,
        periods,
        pd.Series(mass_values, index=eigenvectors.columns),
        spectrum,
        excitation_dof=excitation_dof,
    )
