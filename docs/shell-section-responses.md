# ShellMITC4 section response convention

Studio's elastic shell element wraps OpenSees `ShellMITC4` with an
`ElasticMembranePlateSection`. Its native recorder names are
`stresses` and `strains`; these are **section resultants** and
**section deformations**, not a material stress/strain tensor at a
surface or through-thickness layer. Results remain unextrapolated Gauss
point values in the element's own local axes.

| Native vector position | Resultant | Units | Deformation | Units |
|---|---|---|---|---|
| 1 | N11 | force/length | eps11 | dimensionless |
| 2 | N22 | force/length | eps22 | dimensionless |
| 3 | N12 | force/length | gamma12 | dimensionless |
| 4 | M11 | moment/length | kappa11 | 1/length |
| 5 | M22 | moment/length | kappa22 | 1/length |
| 6 | M12 | moment/length | 2*kappa12 | 1/length |
| 7 | Q1 | force/length | gamma13 | dimensionless |
| 8 | Q2 | force/length | gamma23 | dimensionless |

The native names p11, p22, p12 are represented here by N11, N22, N12.
The sixth deformation is twice the twist curvature, as explicitly
documented in the native strain-displacement implementation. It is not
an out-of-plane normal strain or a drill rotation. The native response
metadata calls it theta33; the actual numerical response follows the
strain ordering documented in the implementation.

For ordered shell nodes 1, 2, 3, 4 with original position vectors
r1, r2, r3, r4:

- Local axis 1 is the normalized vector (r3 + r2 - r4 - r1).
- Local axis 2 begins with (r4 + r3 - r2 - r1), is orthogonalized
  against axis 1, and normalized.
- Local axis 3 is axis 1 cross axis 2. This is the normal, with
  sign dependent on the nodal ordering.

Point order in natural coordinates (s,t), where a = 1/sqrt(3):

| Native point | s | t |
|---|---:|---:|
| 1 | -a | -a |
| 2 | a | -a |
| 3 | a | a |
| 4 | -a | a |

For a homogeneous elastic section with thickness h, elastic modulus E,
Poisson ratio nu, shear modulus G=E/(2(1+nu)) and bending stiffness
D=Eh^3/(12(1-nu^2)), the native resultants obey:

- N11 = Eh/(1-nu^2) * (eps11 + nu*eps22), with the corresponding
  symmetric expression for N22.
- N12 = Gh*gamma12.
- M11 = -D*(kappa11 + nu*kappa22), with the corresponding symmetric
  expression for M22.
- M12 = -D*(1-nu)/2 * (2*kappa12).
- Q1 = (5/6)*Gh*gamma13; Q2 = (5/6)*Gh*gamma23.

These signs are the native elastic section convention, not a
translation to another program's shell design forces. Positive
membrane extension yields positive tensile resultants. The negative
bending constitutive sign is deliberate. Recorder response vectors
should be obtained after the element's resisting force has been
updated for the accepted state (the existing native `forces` recorder
refreshes it). A direct call to `eleResponse(..., 'stresses')` in a
linear analysis may otherwise return stale section values.

Primary source pinned to OpenSees v3.7.1 as used for the verification:

- [ShellMITC4 native Gauss points](https://github.com/OpenSees/OpenSees/blob/fe578a5b51333e5489097f327f89d16de0797f56/SRC/element/shell/ShellMITC4.cpp#L234-L242).
- [ShellMITC4 response identifiers and vector mapping](https://github.com/OpenSees/OpenSees/blob/fe578a5b51333e5489097f327f89d16de0797f56/SRC/element/shell/ShellMITC4.cpp#L628-L760).
- [Strain-displacement convention](https://github.com/OpenSees/OpenSees/blob/fe578a5b51333e5489097f327f89d16de0797f56/SRC/element/shell/ShellMITC4.cpp#L1330-L1350).
- [Local basis computation](https://github.com/OpenSees/OpenSees/blob/fe578a5b51333e5489097f327f89d16de0797f56/SRC/element/shell/ShellMITC4.cpp#L1749-L1828).
- [Elastic section constitutive law](https://github.com/OpenSees/OpenSees/blob/fe578a5b51333e5489097f327f89d16de0797f56/SRC/material/section/ElasticMembranePlateSection.cpp#L199-L236).
