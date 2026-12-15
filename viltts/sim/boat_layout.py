"""Boat scenario layout: a 4 m boat on water tracked from >20 m away.

Geometry (target-center frame {B}: x forward/bow, y starboard, z up; waterline z=0):
    hull  : center (0, 0, 0.30), half (2.0, 0.75, 0.50)   -> z in [-0.20, 0.80]
    cabin : center (-0.30, 0, 1.05), half (0.70, 0.50, 0.35) -> z in [0.70, 1.40]

The tracking camera platform orbits at R = 24 m, height ~8 m, looking at the
boat on a circle of radius 3 m -> camera-target range is 22-28 m (> 20 m).

Static features: water-surface grid + buoy spheres + islet boxes (the same
layout is used by the synthetic pipeline and the MuJoCo renderer).
"""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot
from viltts.sim.features import _ray_box_slab

# ---- target geometry -------------------------------------------------------
BOAT_PARTS = [
    dict(name="hull", center=np.array([0.0, 0.0, 0.30]), half=np.array([2.0, 0.75, 0.50])),
    dict(name="cabin", center=np.array([-0.30, 0.0, 1.05]), half=np.array([0.70, 0.50, 0.35])),
]
# representative point: bow-starboard deck corner of the hull box
REP_OFFSET = np.array([2.0, 0.75, 0.80])

# ---- static landmarks ------------------------------------------------------
# buoys (x, y, radius): floating spheres, center at z = 0.15
BUOYS = [
    (-10.0, 6.0, 0.45), (-4.0, -11.0, 0.45), (7.0, 9.0, 0.45), (12.0, -7.0, 0.45),
    (-14.0, -6.0, 0.45), (2.0, 13.0, 0.45), (-9.0, -13.0, 0.45), (15.0, 4.0, 0.45),
]
# islets (boxes resting on the water)
ISLETS = [
    dict(pos=(-10.0, 3.0), half=(1.2, 0.9, 0.8)),
    dict(pos=(9.0, -6.0), half=(1.0, 1.4, 0.7)),
    dict(pos=(1.0, 12.0), half=(1.3, 1.0, 0.9)),
    dict(pos=(-12.0, 11.0), half=(1.5, 1.2, 1.0)),
]

WATER_SPACING = 3.0
WATER_SPREAD = 15.0


def water_grid_points():
    xs = np.arange(-WATER_SPREAD, WATER_SPREAD + 1e-9, WATER_SPACING)
    return np.array([(x, y, 0.0) for x in xs for y in xs])


def buoy_surface_points():
    pts = []
    for (x, y, r) in BUOYS:
        cz = 0.15
        for k in range(6):
            az = 2.0 * np.pi * k / 6.0
            el = np.deg2rad(20.0)
            pts.append((x + r * np.cos(el) * np.cos(az),
                        y + r * np.cos(el) * np.sin(az),
                        cz + r * np.sin(el)))
        pts.append((x, y, cz + r))
    return np.array(pts)


def islet_face_points():
    pts = []
    for isl in ISLETS:
        x, y = isl["pos"]
        hx, hy, hz = isl["half"]
        for z in (0.3 * hz, 1.7 * hz):
            for t in (-0.55, 0.55):
                pts.append((x + hx, y + t * hy, z))
                pts.append((x - hx, y + t * hy, z))
                pts.append((x + t * hx, y + hy, z))
                pts.append((x + t * hx, y - hy, z))
    return np.array(pts)


def islet_boxes():
    """List of (center, identity-quaternion, half-extent) for occlusion tests."""
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    return [(np.array([isl["pos"][0], isl["pos"][1], isl["half"][2]]), q_id,
             np.asarray(isl["half"], float)) for isl in ISLETS]


def static_features_boat(cfg, rng: np.random.Generator) -> np.ndarray:
    """Static feature positions for the boat scene (water grid + buoys + islets)."""
    water = water_grid_points()
    buoys = buoy_surface_points()
    islets = islet_face_points()
    n = cfg.feat.n_static
    total = len(water) + len(buoys) + len(islets)
    if total <= n:
        return np.vstack([water, buoys, islets])
    n_w = int(n * 0.6)
    n_b = int(n * 0.2)
    n_i = n - n_w - n_b
    iw = rng.choice(len(water), min(n_w, len(water)), replace=False)
    ib = rng.choice(len(buoys), min(n_b, len(buoys)), replace=False)
    ii = rng.choice(len(islets), min(n_i, len(islets)), replace=False)
    return np.vstack([water[iw], buoys[ib], islets[ii]])


def target_features_boat(cfg, rng: np.random.Generator) -> np.ndarray:
    """Target features on the hull and cabin box faces, in the target-center frame."""
    pts = []
    n_hull = cfg.feat.features_per_face
    n_cabin = max(2, cfg.feat.features_per_face - 1)
    for part, nf, skip_bottom in [(BOAT_PARTS[0], n_hull, True), (BOAT_PARTS[1], n_cabin, True)]:
        c = part["center"]
        h = part["half"]
        for _ in range(nf):
            pts.append([c[0] + h[0], c[1] + rng.uniform(-h[1], h[1]), c[2] + rng.uniform(-h[2], h[2])])
            pts.append([c[0] - h[0], c[1] + rng.uniform(-h[1], h[1]), c[2] + rng.uniform(-h[2], h[2])])
            pts.append([c[0] + rng.uniform(-h[0], h[0]), c[1] + h[1], c[2] + rng.uniform(-h[2], h[2])])
            pts.append([c[0] + rng.uniform(-h[0], h[0]), c[1] - h[1], c[2] + rng.uniform(-h[2], h[2])])
            pts.append([c[0] + rng.uniform(-h[0], h[0]), c[1] + rng.uniform(-h[1], h[1]), c[2] + h[2]])
    return np.array(pts)


def _parts_world(center_G, q_TG):
    R_GT = quat_2_Rot(q_TG).T  # target -> world
    out = []
    for part in BOAT_PARTS:
        out.append((np.asarray(center_G, float) + R_GT @ part["center"], part["half"]))
    return out


def boat_occluded(origin_G, X_G, center_G, q_TG, eps=1e-4):
    """True if the segment origin->X enters the boat (hull or cabin) before X."""
    d = np.asarray(X_G, float) - np.asarray(origin_G, float)
    for c, half in _parts_world(center_G, q_TG):
        t = _ray_box_slab(origin_G, d, c, q_TG, half)
        if t is not None and t < 1.0 - eps:
            return True
    return False


def boat_ray_entry(origin_G, d, center_G, q_TG):
    """First entry of the ray origin + t*d (t>0) into the boat parts, or None."""
    ts = []
    for c, half in _parts_world(center_G, q_TG):
        t = _ray_box_slab(origin_G, d, c, q_TG, half)
        if t is not None and t > 0:
            ts.append(t)
    return min(ts) if ts else None
