"""Convert a GLB model (poly.pizza etc.) into a MuJoCo-friendly OBJ.

usage: convert_glb_model.py <in.glb> <out.obj> --scale S --zmin Z [--tex-scale T]

Operations:
  * merge all scene geometries into world coordinates (trimesh)
  * remap axes: glTF (x width, y up, z length) -> MuJoCo (x forward = -z,
    y left = -x, z up = +y)
  * scale, centre horizontally, shift so the lowest point is at z = zmin
  * box-projected UVs (per-face-corner vt, T texture units per metre)

The OBJ has no material; assign a MuJoCo texture material in the scene XML.
"""
import argparse

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--zmin", type=float, default=0.0)
    ap.add_argument("--tex-scale", type=float, default=0.7)
    args = ap.parse_args()

    s = trimesh.load(args.src, force="scene")
    parts = []
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        g = s.geometry[gname].copy()
        g.apply_transform(T)
        parts.append(g)
    m = trimesh.util.concatenate(parts)

    V = np.array(m.vertices, float) * args.scale
    P = np.stack([-V[:, 2], -V[:, 0], V[:, 1]], axis=1)
    P[:, 0] -= 0.5 * (P[:, 0].min() + P[:, 0].max())
    P[:, 1] -= 0.5 * (P[:, 1].min() + P[:, 1].max())
    P[:, 2] -= P[:, 2].min() - args.zmin
    F = np.array(m.faces)
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ax = np.abs(n).argmax(axis=1)
    UV = np.zeros((len(F), 3, 2))
    ts = args.tex_scale
    for f in range(len(F)):
        a = ax[f]
        if a == 2:
            UV[f] = tri[f][:, [0, 1]] * ts
        elif a == 0:
            UV[f] = tri[f][:, [1, 2]] * ts
        else:
            UV[f] = tri[f][:, [0, 2]] * ts
    with open(args.dst, "w") as fh:
        for v in P:
            fh.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for u in UV.reshape(-1, 2):
            fh.write(f"vt {u[0]:.5f} {u[1]:.5f}\n")
        for i, tri_ in enumerate(F):
            a, b, c = tri_
            j = 3 * i
            fh.write(f"f {a + 1}/{j + 1} {b + 1}/{j + 2} {c + 1}/{j + 3}\n")
    print(args.dst, "verts", len(P), "faces", len(F),
          "bounds", P.min(0).round(2), P.max(0).round(2))


if __name__ == "__main__":
    main()
