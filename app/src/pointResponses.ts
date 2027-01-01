/** Native integration-point conventions; components are not nodal extrapolations. */
import type { Step } from "./model";

export const pointKinds = [
  "shell_resultants", "shell_deformations", "brick_stresses", "brick_strains",
] as const;
export type PointKind = typeof pointKinds[number];
type Component = { name: string; unit: string };
const components = (names: string[], units: string[]): Component[] =>
  names.map((name, i) => ({ name, unit: units[i] }));
export const pointComponents: Record<PointKind, Component[]> = {
  shell_resultants: components(
    ["N11","N22","N12","M11","M22","M12","Q13","Q23"],
    ["force/length","force/length","force/length","force","force","force","force/length","force/length"],
  ),
  shell_deformations: components(
    ["eps11","eps22","gamma12","kappa11","kappa22","2*kappa12","gamma13","gamma23"],
    ["unitless","unitless","unitless","1/length","1/length","1/length","unitless","unitless"],
  ),
  brick_stresses: components(
    ["Sxx","Syy","Szz","Sxy","Syz","Sxz"], Array(6).fill("force/length^2"),
  ),
  brick_strains: components(
    ["epsxx","epsyy","epszz","gammaxy","gammayz","gammaxz"], Array(6).fill("unitless"),
  ),
};
export const pointLabels: Record<PointKind, string> = {
  shell_resultants: "Shell section resultants",
  shell_deformations: "Shell section deformations",
  brick_stresses: "Brick stresses",
  brick_strains: "Brick strains",
};
export const pointConventions: Record<PointKind, string> = {
  shell_resultants: "Native shell local section resultants; bending resultants retain native signs (negative constitutive sign relative to curvature); not stress tensors or nodal values",
  shell_deformations: "Native shell local section strains, curvatures and engineering shear; not nodal values",
  brick_stresses: "Native brick global Cartesian stresses at integration points; not extrapolated or averaged nodal values",
  brick_strains: "Native brick global Cartesian strains at integration points; shear components are engineering strains; not nodal values",
};
export const isPointKind = (kind: string): kind is PointKind =>
  pointKinds.some(k => k === kind);
export const hasPointRows = (step: Step, kind: PointKind): boolean =>
  Object.keys(kind.startsWith("shell_") ? step.shell_point_responses ?? {} : step.brick_point_responses ?? {}).length > 0;
export type PointRow = {element: string; point: number; values: number[]};
export function pointRows(step: Step, kind: PointKind): PointRow[] {
  if (kind === "shell_resultants" || kind === "shell_deformations")
    return Object.entries(step.shell_point_responses ?? {}).flatMap(([element, points]) =>
      points.map(p => ({element, point: p.point, values: kind === "shell_resultants" ? p.resultants : p.deformations})));
  return Object.entries(step.brick_point_responses ?? {}).flatMap(([element, points]) =>
    points.map(p => ({element, point: p.point, values: kind === "brick_stresses" ? p.stresses : p.strains})));
}

/** Page display only. CSV always uses the complete unfiltered pointRows collection. */
export const POINT_PAGE_SIZE = 100;
export function pointPage(rows: PointRow[], requestedPage: number, element: string | null = null) {
  const filtered = element === null ? rows : rows.filter(row => row.element === element);
  const totalPages = Math.max(1, Math.ceil(filtered.length / POINT_PAGE_SIZE));
  const page = Math.max(0, Math.min(requestedPage, totalPages - 1));
  const start = page * POINT_PAGE_SIZE;
  return {
    rows: filtered.slice(start, start + POINT_PAGE_SIZE),
    page, totalPages, count: filtered.length, fullCount: rows.length,
    first: filtered.length ? start + 1 : 0,
    last: Math.min(start + POINT_PAGE_SIZE, filtered.length),
  };
}
