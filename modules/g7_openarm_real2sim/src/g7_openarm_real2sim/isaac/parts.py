"""Models of a round peg and its hole for Isaac Sim, as an example of parts that are no thread.

    python -m g7_openarm_real2sim.isaac.parts ~/g7_openarm_isaac/real2sim/assets/peg16

needs Isaac Sim's Python. Parts from a CAD program work just as well: a USD file with one rigid
body, metres, and SDF collision where surfaces are to fit into each other.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

STEEL = 7850.0  # kg/m^3


def lathe(
    profile: Sequence[tuple[float, float]], around: int = 96
) -> tuple[np.ndarray, np.ndarray]:
    """A closed outline of (radius, z) [mm], counterclockwise with the radius to the right, turned
    about z: vertices and triangles that face outwards."""
    ring = np.array(profile, dtype=np.float64)
    a = 2 * np.pi * np.arange(around) / around
    points = np.stack(
        [
            np.outer(ring[:, 0], np.cos(a)),
            np.outer(ring[:, 0], np.sin(a)),
            np.tile(ring[:, 1:], around),
        ],
        axis=-1,
    ).reshape(-1, 3)
    faces, n = [], len(ring)
    for i in range(n):
        j = (i + 1) % n
        for k in range(around):
            m = (k + 1) % around
            p, q, r, s = i * around + k, i * around + m, j * around + m, j * around + k
            if ring[i, 0] > 0:
                faces.append((p, q, r))
            if ring[j, 0] > 0:
                faces.append((p, r, s))
    # Points on the axis are the same for every angle.
    points, same = np.unique(points.round(9), axis=0, return_inverse=True)
    return points, same.reshape(-1)[np.array(faces)]


def volume(points: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (points[faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def peg(diameter: float, length: float, chamfer: float) -> list[tuple[float, float]]:
    """Its leading face at z = 0, the rest below."""
    r = diameter / 2
    return [(0, -length), (r, -length), (r, -chamfer), (r - chamfer, 0), (0, 0)]


def hole(diameter: float, depth: float, outer: float, chamfer: float) -> list[tuple[float, float]]:
    """Its face at z = 0; it goes down through the whole block."""
    r = diameter / 2
    return [(r, -depth), (outer / 2, -depth), (outer / 2, 0), (r + chamfer, 0), (r, -chamfer)]


def write(path: Path, points: np.ndarray, faces: np.ndarray, kinematic: bool, sdf: int) -> None:
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt

    path.unlink(missing_ok=True)
    stage: Any = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/part").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(kinematic)
    PhysxSchema.PhysxRigidBodyAPI.Apply(root)
    m = points * 1e-3
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(volume(m, faces) * STEEL)
    mesh = UsdGeom.Mesh.Define(stage, "/part/shape")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.6, 0.6, 0.65)])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    PhysxSchema.PhysxCollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
    field = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
    field.CreateSdfResolutionAttr(sdf)
    field.CreateSdfSubgridResolutionAttr(6)
    field.CreateSdfNarrowBandThicknessAttr(0.02)
    field.CreateSdfMarginAttr(0.01)
    stage.GetRootLayer().Save()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--diameter", type=float, default=16.0, help="mm, of the peg")
    p.add_argument("--play", type=float, default=0.1, help="mm the hole is wider")
    p.add_argument("--length", type=float, default=40.0, help="mm, of the peg")
    p.add_argument("--depth", type=float, default=25.0, help="mm, of the hole")
    p.add_argument("--chamfer", type=float, default=1.0, help="mm, of both")
    p.add_argument("--around", type=int, default=128)
    p.add_argument("--sdf", type=int, default=384)
    a = p.parse_args()
    from isaacsim import SimulationApp  # its extensions bring the PhysX schemas

    app = SimulationApp({"headless": True})
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    wide = a.diameter + a.play
    for name, outline, still in (
        ("peg", peg(a.diameter, a.length, a.chamfer), False),
        ("hole", hole(wide, a.depth, a.diameter * 2.5, a.chamfer), True),
    ):
        points, faces = lathe(outline, a.around)
        write(out / f"{name}.usd", points, faces, still, a.sdf)
        print(out / f"{name}.usd", f"{volume(points, faces) / 1e3:.2f} cm^3", flush=True)
    app.close()


if __name__ == "__main__":
    main()
