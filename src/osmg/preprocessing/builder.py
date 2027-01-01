"""Named model construction using the existing OSMG objects and creators."""

from __future__ import annotations

import math
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from osmg.analysis.common import UDL, PointLoad
from osmg.analysis.load_case import LoadCaseRegistry
from osmg.analysis.supports import FixedSupport
from osmg.core.common import NDF, NDM, THREE_DIMENSIONAL, TWO_DIMENSIONAL
from osmg.core.model import Model2D, Model3D
from osmg.core.osmg_collections import BeamColumnAssembly, ComponentAssembly
from osmg.creators.component import BarCreator, BeamColumnCreator
from osmg.model_objects.element import BeamColumnElement, GenericElement
from osmg.model_objects.node import Node
from osmg.model_objects.section import ElasticSection
from osmg.model_objects.uniaxial_material import Elastic, UniaxialMaterial

if TYPE_CHECKING:
    from collections.abc import Mapping

    from osmg.analysis.load_case import StaticLoadCase
    from osmg.core.osmg_collections import BarAssembly
    from osmg.model_objects.element import Element

Dimensionality = Literal['2D Truss', '2D Frame', '3D Truss', '3D Frame']


def _check_name(name: str, existing: Mapping[str, object], kind: str) -> None:
    if not isinstance(name, str) or not name.strip():
        msg = f'{kind} name must be non-empty.'
        raise ValueError(msg)
    if name in existing:
        msg = f'Duplicate {kind.lower()} name: {name!r}.'
        raise ValueError(msg)


def _finite(value: float, description: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        msg = f'{description} must be a finite number.'
        raise ValueError(msg)
    return float(value)


def _positive(value: float, description: str) -> float:
    result = _finite(value, description)
    if result <= 0.0:
        msg = f'{description} must be positive.'
        raise ValueError(msg)
    return result


class ModelBuilder:
    """
    Build a named frame or truss without managing individual UIDs.

    All values must already use a consistent system of units. The required
    `units` string records the user's convention; it performs no conversion.
    This facade creates native `model` and `load_cases` objects, which remain
    available for advanced operations. Member names are local to the builder.

    Coordinate and degree-of-freedom order follows OpenSees:
    2D: x, y (and rotation about z for frames).
    3D: x, y, z (and rotations about x, y, z for frames).
    """

    def __init__(
        self,
        name: str,
        dimensionality: Dimensionality,
        *,
        units: str,
    ) -> None:
        """Create an empty model with a declared unit convention.

        Raises:
            ValueError: Invalid dimensionality or unit convention.
        """
        if not isinstance(units, str) or not units.strip():
            msg = 'Declare a consistent unit convention, e.g. "kN, m, s".'
            raise ValueError(msg)
        if dimensionality in {'2D Frame', '2D Truss'}:
            self.model: Model2D | Model3D = Model2D(name, dimensionality)
        elif dimensionality in {'3D Frame', '3D Truss'}:
            self.model = Model3D(name, dimensionality)
        else:
            msg = f'Unsupported builder dimensionality: {dimensionality!r}.'
            raise ValueError(msg)
        self.units = units
        self.load_cases = LoadCaseRegistry(self.model)
        self._materials: dict[str, Elastic] = {}
        self._sections: dict[str, ElasticSection] = {}
        self._members: dict[str, ComponentAssembly] = {}
        self._supports: dict[int, FixedSupport] = {}

    @property
    def nodes(self) -> Mapping[str, Node]:
        """Named primary nodes, reflecting the native named node collection."""
        return MappingProxyType(self.model.nodes.named_contents)

    @property
    def members(self) -> Mapping[str, ComponentAssembly]:
        """Named assemblies created by the builder."""
        return MappingProxyType(self._members)

    @property
    def sections(self) -> Mapping[str, ElasticSection]:
        """Named elastic sections."""
        return MappingProxyType(self._sections)

    @property
    def materials(self) -> Mapping[str, Elastic]:
        """Named elastic uniaxial materials."""
        return MappingProxyType(self._materials)

    def node(self, name: str, *coordinates: float) -> Node:
        """
        Create a named node; pass x, y for 2D or x, y, z for 3D.

        Coincident nodes are allowed (e.g., for zero-length springs).

        Raises:
            ValueError: Invalid name or coordinate count.
        """
        _check_name(name, self.nodes, 'Node')
        ndm = NDM[self.model.dimensionality]
        if len(coordinates) != ndm:
            msg = f'Expected {ndm} coordinates for node {name!r}.'
            raise ValueError(msg)
        obj = Node(
            self.model.uid_generator,
            tuple(_finite(x, 'Coordinate') for x in coordinates),
        )
        self.model.nodes.add(obj, name)
        return obj

    def elastic_material(self, name: str, *, e_mod: float) -> Elastic:
        """Create a named uniaxial elastic material (Young's modulus)."""
        _check_name(name, self.materials, 'Material')
        material = Elastic(
            self.model.uid_generator, name, _positive(e_mod, "Young's modulus")
        )
        self._materials[name] = material
        return material

    def elastic_section(
        self,
        name: str,
        *,
        e_mod: float,
        area: float,
        inertia: float,
        i_y: float | None = None,
        g_mod: float | None = None,
        j_mod: float | None = None,
        weight_per_length: float = 0.0,
    ) -> ElasticSection:
        """
        Create a named elastic beam-column section.

        For 2D, `inertia` is the in-plane bending moment of inertia
        (OSMG's `i_x`; the value supplied as Iz to OpenSees).
        For 3D frames, also specify the second bending inertia `i_y`,
        shear modulus `g_mod`, and torsional constant `j_mod`.
        The unused 2D section properties are set to zero when omitted.

        Raises:
            ValueError: Required section properties are missing or invalid.
        """
        _check_name(name, self.sections, 'Section')
        if self.model.dimensionality == '3D Frame' and (
            i_y is None or g_mod is None or j_mod is None
        ):
            msg = 'A 3D frame section requires i_y, g_mod and j_mod.'
            raise ValueError(msg)
        weight = _finite(weight_per_length, 'Weight per length')
        if weight < 0.0:
            msg = 'Weight per length must not be negative.'
            raise ValueError(msg)
        section = ElasticSection(
            uid_generator=self.model.uid_generator,
            name=name,
            e_mod=_positive(e_mod, "Young's modulus"),
            area=_positive(area, 'Area'),
            i_x=_positive(inertia, 'Inertia'),
            i_y=0.0 if i_y is None else _positive(i_y, 'Second inertia'),
            g_mod=0.0 if g_mod is None else _positive(g_mod, 'Shear modulus'),
            j_mod=0.0 if j_mod is None else _positive(j_mod, 'Torsional constant'),
            sec_w=weight,
        )
        self._sections[name] = section
        return section

    def _node(self, name: str | Node) -> Node:
        obj = self.nodes[name] if isinstance(name, str) else name
        if not isinstance(obj, Node) or self.model.nodes.get(obj.uid) is not obj:
            msg = 'Node must belong to this model.'
            raise ValueError(msg)
        return obj

    def _member_nodes(
        self, name: str, node_i: str | Node, node_j: str | Node
    ) -> tuple[Node, Node]:
        _check_name(name, self.members, 'Member')
        i, j = self._node(node_i), self._node(node_j)
        _positive(math.dist(i.coordinates, j.coordinates), 'Member length')
        self._check_connectivity([i, j])
        return i, j

    def _check_connectivity(self, nodes: list[Node]) -> None:
        if self.model.components.search_by_nodes(nodes) is not None:
            msg = 'A component already connects these nodes.'
            raise ValueError(msg)

    def beam(
        self,
        name: str,
        node_i: str | Node,
        node_j: str | Node,
        section: str | ElasticSection,
        *,
        transf_type: Literal['Linear', 'Corotational', 'PDelta'] = 'Linear',
        subdivisions: int = 1,
        angle: float = 0.0,
    ) -> BeamColumnAssembly:
        """
        Connect two nodes with elastic beam-column elements.

        `subdivisions` divides the member into equal segments. For 3D,
        `angle` is in radians about the member axis.

        Raises:
            ValueError: Invalid member parameters or incompatible domain.
        """
        if not self.model.dimensionality.endswith('Frame'):
            msg = 'A beam requires a frame model with rotational DOFs.'
            raise ValueError(msg)
        i, j = self._member_nodes(name, node_i, node_j)
        if (
            not isinstance(subdivisions, int)
            or isinstance(subdivisions, bool)
            or subdivisions < 1
        ):
            msg = 'The number of subdivisions must be a positive integer.'
            raise ValueError(msg)
        if transf_type not in {'Linear', 'Corotational', 'PDelta'}:
            msg = f'Invalid beam transformation: {transf_type!r}.'
            raise ValueError(msg)
        sec = self.sections[section] if isinstance(section, str) else section
        if (
            not isinstance(sec, ElasticSection)
            or sec.uid_generator is not self.model.uid_generator
        ):
            msg = 'Use an elastic section created for this model.'
            raise ValueError(msg)
        _positive(sec.e_mod, "Young's modulus")
        _positive(sec.area, 'Area')
        _positive(sec.i_x, 'Inertia')
        if NDM[self.model.dimensionality] == THREE_DIMENSIONAL:
            _positive(sec.i_y, 'Second inertia')
            _positive(sec.g_mod, 'Shear modulus')
            _positive(sec.j_mod, 'Torsional constant')
        rotation = _finite(angle, 'Member angle')
        if NDM[self.model.dimensionality] == TWO_DIMENSIONAL and rotation:
            msg = 'Member angle about the axis is only supported in 3D.'
            raise ValueError(msg)
        zero = np.zeros(NDM[self.model.dimensionality])
        assembly = BeamColumnCreator(
            self.model, 'elastic'
        ).generate_plain_component_assembly(
            tags={name},
            node_i=i,
            node_j=j,
            n_sub=subdivisions,
            eo_i=zero,
            eo_j=zero,
            section=sec,
            transf_type=transf_type,
            angle=rotation,
        )
        self._members[name] = assembly
        return assembly

    def truss(
        self,
        name: str,
        node_i: str | Node,
        node_j: str | Node,
        *,
        area: float,
        material: str | UniaxialMaterial,
        transf_type: Literal['Linear', 'Corotational'] = 'Linear',
    ) -> BarAssembly:
        """Connect two nodes with an axial bar; usable in frames and trusses.

        Raises:
            ValueError: Invalid material or transformation.
        """
        i, j = self._member_nodes(name, node_i, node_j)
        mat = self.materials[material] if isinstance(material, str) else material
        if (
            not isinstance(mat, UniaxialMaterial)
            or mat.uid_generator is not self.model.uid_generator
        ):
            msg = 'Use a uniaxial material created for this model.'
            raise ValueError(msg)
        if transf_type not in {'Linear', 'Corotational'}:
            msg = f'Invalid truss transformation: {transf_type!r}.'
            raise ValueError(msg)
        if isinstance(mat, Elastic):
            _positive(mat.e_mod, "Young's modulus")
        zero = np.zeros(NDM[self.model.dimensionality])
        assembly = BarCreator(self.model).add(
            tags={name},
            node_i=i,
            node_j=j,
            eo_i=zero,
            eo_j=zero,
            transf_type=transf_type,
            area=_positive(area, 'Area'),
            material=mat,
        )
        self._members[name] = assembly
        return assembly

    def add_element(self, name: str, element: Element) -> ComponentAssembly:
        """
        Wrap an existing native OSMG element in a named component assembly.

        Use this escape hatch for element types without a convenience method,
        including GenericElement. Construct the element using the builder's
        model UID generator and the named primary nodes.

        Raises:
            ValueError: Incompatible element ownership or connectivity.
        """
        _check_name(name, self.members, 'Member')
        if element.uid_generator is not self.model.uid_generator:
            msg = 'Use an element created for this model.'
            raise ValueError(msg)
        nodes = [self._node(node) for node in element.nodes]
        if not nodes or len({node.uid for node in nodes}) != len(nodes):
            msg = 'An element must connect one or more distinct nodes.'
            raise ValueError(msg)
        self._check_connectivity(nodes)
        if isinstance(element, GenericElement):
            element.validate_domain(
                NDM[self.model.dimensionality], NDF[self.model.dimensionality]
            )
        assembly = ComponentAssembly(self.model.uid_generator, tags={name})
        for node in nodes:
            assembly.external_nodes.add(node)
        assembly.elements.add(element)
        self.model.components.add(assembly)
        self._members[name] = assembly
        return assembly

    def fix(self, node: str | Node, *restrained: bool) -> FixedSupport:
        """
        Assign model-wide support to current and future builder static cases.

        Without flags, restrain all DOFs. Otherwise, provide one boolean per
        DOF in OpenSees order (True = restrained). Calling again replaces the
        previous support. Individual cases may be customized using the native
        case's fixed_supports dictionary.

        Raises:
            ValueError: Invalid restraint count or flag values.
        """
        obj = self._node(node)
        ndf = NDF[self.model.dimensionality]
        flags = restrained or (True,) * ndf
        if len(flags) != ndf or not all(isinstance(flag, bool) for flag in flags):
            msg = f'Expected {ndf} boolean restraint flags.'
            raise ValueError(msg)
        support = FixedSupport(flags)
        self._supports[obj.uid] = support
        for case in self.load_cases.static.values():
            case.fixed_supports[obj.uid] = support
        return support

    def static_case(self, name: str) -> StaticLoadCase:
        """Create an explicitly named static load case with model-wide supports."""
        _check_name(name, self.load_cases.get_load_cases(), 'Load case')
        case = self.load_cases.static[name]
        case.fixed_supports.update(self._supports)
        return case

    def nodal_load(
        self, case_name: str, node: str | Node, *values: float
    ) -> PointLoad:
        """
        Assign a point load to a named static case (loads add on repeat calls).

        Provide one signed force or moment per DOF in OpenSees order.

        Raises:
            ValueError: Invalid load vector.
            KeyError: Unknown load case.
        """
        if case_name not in self.load_cases.static:
            msg = f'Unknown static load case: {case_name!r}.'
            raise KeyError(msg)
        obj = self._node(node)
        ndf = NDF[self.model.dimensionality]
        if len(values) != ndf:
            msg = f'Expected {ndf} nodal load values.'
            raise ValueError(msg)
        loads = self.load_cases.static[case_name].load_registry.nodal_loads
        previous = loads.get(obj.uid, PointLoad((0.0,) * ndf))
        load = PointLoad(
            _finite(old + _finite(new, 'Load'), 'Total load')
            for old, new in zip(previous, values, strict=True)
        )
        loads[obj.uid] = load
        return load

    def member_udl(
        self, case_name: str, member: str | BeamColumnAssembly, *values: float
    ) -> UDL:
        """Add a uniform distributed beam load in GLOBAL model axes.

        Values are signed forces per unit of member length: (wx, wy) in
        2D and (wx, wy, wz) in 3D. OSMG rotates these into the element's
        local axes for the native beamUniform command. Local-axis values
        must be converted explicitly before using this method. Multiple
        calls on the same member and case add the global load vectors.
        Uniform member loads are currently supported for Linear geometric
        transformations only.

        Raises:
            ValueError: Incompatible member or load vector.
            KeyError: Unknown load case or member name.
        """
        if case_name not in self.load_cases.static:
            msg = f'Unknown static load case: {case_name!r}.'
            raise KeyError(msg)
        assembly = self.members[member] if isinstance(member, str) else member
        if (
            not isinstance(assembly, BeamColumnAssembly)
            or self.model.components.get(assembly.uid) is not assembly
        ):
            msg = 'Uniform distributed loads require a beam member of this model.'
            raise ValueError(msg)
        if any(
            isinstance(element, BeamColumnElement)
            and element.geomtransf.transf_type != 'Linear'
            for element in assembly.elements.values()
        ):
            msg = 'Uniform member loads require Linear transformation.'
            raise ValueError(msg)

        ndm = NDM[self.model.dimensionality]
        if len(values) != ndm:
            msg = f'Expected {ndm} global distributed load values (force/length).'
            raise ValueError(msg)
        loads = self.load_cases.static[case_name].load_registry.component_udl
        previous = loads.get(assembly.uid, UDL((0.0,) * ndm))
        load = UDL(
            _finite(old + _finite(new, 'Distributed load'), 'Total distributed load')
            for old, new in zip(previous, values, strict=True)
        )
        loads[assembly.uid] = load
        return load
