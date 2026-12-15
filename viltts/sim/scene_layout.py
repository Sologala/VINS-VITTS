"""Scene layout shared by the synthetic pipeline (baseline S) and the MuJoCo
renderer (frontend): textured pillars providing vertical structure.

Each pillar: (x, y) ground position, (hx, hy, hz) half extents; the pillar body
is centered at (x, y, hz), resting on the ground plane z = 0.
"""
from __future__ import annotations

import numpy as np

PILLARS = [
    dict(pos=(-8.0, -4.0), half=(0.4, 0.4, 1.2)),
    dict(pos=(-6.0, 6.0), half=(0.4, 0.4, 1.0)),
    dict(pos=(0.0, -9.0), half=(0.4, 0.4, 0.9)),
    dict(pos=(8.0, 4.0), half=(0.4, 0.4, 1.2)),
    dict(pos=(4.0, 9.0), half=(0.4, 0.4, 0.8)),
]

GROUND_SPACING = 3.0  # synthetic static feature grid spacing (m)
GROUND_SPREAD = 15.0  # +/- extent of the ground grid (m)


def pillar_centers():
    """Nx3 array of pillar box centers (x, y, hz)."""
    return np.array([[p["pos"][0], p["pos"][1], p["half"][2]] for p in PILLARS])


def ground_grid_points():
    """Static feature positions on the ground plane (z = 0)."""
    xs = np.arange(-GROUND_SPREAD, GROUND_SPREAD + 1e-9, GROUND_SPACING)
    pts = [(x, y, 0.0) for x in xs for y in xs]
    return np.array(pts)


def pillar_face_points(seed=0):
    """Static feature positions on the pillar side faces (4 faces x grid)."""
    rng = np.random.default_rng(seed)
    pts = []
    for p in PILLARS:
        x, y = p["pos"]
        hx, hy, hz = p["half"]
        for z in (0.3 * hz, 1.7 * hz):  # two height levels
            for t in (-0.55, 0.55):  # two positions along the face
                pts.append((x + hx, y + t * hy, z))  # +x face
                pts.append((x - hx, y + t * hy, z))  # -x face
                pts.append((x + t * hx, y + hy, z))  # +y face
                pts.append((x + t * hx, y - hy, z))  # -y face
    return np.array(pts)


def pillar_boxes():
    """List of (center, identity-quaternion, half-extent) for occlusion tests."""
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    return [(pillar_centers()[i], q_id, np.array(PILLARS[i]["half"])) for i in range(len(PILLARS))]
