"""Car scenario layout: a 4.4 m car (body + cabin box model) driving a large
S-shaped curve on the ground, with the camera platform following behind.

Box model in the target-center frame {B}: x forward, y left, z up; the target
center is at z = target_planar_height = 0.75 m (car resting on the ground z=0):
    body  : center (0, 0, -0.20),   half (2.2, 0.9, 0.35)  -> world z 0.20..0.90
    cabin : center (-0.35, 0, 0.40), half (1.0, 0.78, 0.30) -> world z 0.85..1.45
(wheels are visual-only: 4 cylinders r=0.33 at z = -0.42 in the body frame).

The S path spans x in [-18, 18] m and |y| <= 5.5 m, so the roadside pillars
live at |y| >= 9.5 m (clear of the car footprint).
"""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot
from viltts.sim.features import _ray_box_slab

# ---- target geometry -------------------------------------------------------
CAR_PARTS = [
    dict(name="body", center=np.array([0.0, 0.0, -0.20]), half=np.array([2.2, 0.9, 0.35])),
    dict(name="cabin", center=np.array([-0.35, 0.0, 0.40]), half=np.array([1.0, 0.78, 0.30])),
]
# representative point: rear-left top corner of the body box (visible from the
# camera following behind the car)
REP_OFFSET = np.array([-2.2, 0.9, 0.15])

# ---- static landmarks (roadside pillars) -----------------------------------
CAR_PILLARS = [
    dict(pos=(-12.0, 10.0), half=(0.4, 0.4, 1.3)),
    dict(pos=(-4.0, -10.0), half=(0.4, 0.4, 1.1)),
    dict(pos=(4.0, 10.0), half=(0.4, 0.4, 1.4)),
    dict(pos=(12.0, -10.0), half=(0.4, 0.4, 1.2)),
    dict(pos=(-14.0, -10.0), half=(0.4, 0.4, 1.0)),
    dict(pos=(14.0, 10.0), half=(0.4, 0.4, 1.1)),
]

GROUND_SPACING = 3.0
GROUND_SPREAD = 15.0


def ground_grid_points():
    xs = np.arange(-GROUND_SPREAD, GROUND_SPREAD + 1e-9, GROUND_SPACING)
    return np.array([(x, y, 0.0) for x in xs for y in xs])


def pillar_centers():
    return np.array([[p["pos"][0], p["pos"][1], p["half"][2]] for p in CAR_PILLARS])


def pillar_face_points(seed=0):
    pts = []
    for p in CAR_PILLARS:
        x, y = p["pos"]
        hx, hy, hz = p["half"]
        for z in (0.3 * hz, 1.7 * hz):
            for t in (-0.55, 0.55):
                pts.append((x + hx, y + t * hy, z))
                pts.append((x - hx, y + t * hy, z))
                pts.append((x + t * hx, y + hy, z))
                pts.append((x + t * hx, y - hy, z))
    return np.array(pts)


def pillar_boxes():
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    return [(pillar_centers()[i], q_id, np.asarray(CAR_PILLARS[i]["half"], float))
            for i in range(len(CAR_PILLARS))]


def static_features_car(cfg, rng: np.random.Generator) -> np.ndarray:
    """Static features: ground grid + roadside pillar faces (like the land scene)."""
    ground = ground_grid_points()
    pillars = pillar_face_points(int(rng.integers(0, 2**31)))
    n = cfg.feat.n_static
    if len(ground) + len(pillars) > n:
        keep_g = int(n * 0.6)
        keep_p = n - keep_g
        idx_g = rng.choice(len(ground), keep_g, replace=False)
        idx_p = rng.choice(len(pillars), keep_p, replace=False)
        return np.vstack([ground[idx_g], pillars[idx_p]])
    return np.vstack([ground, pillars])


def target_features_car(cfg, rng: np.random.Generator) -> np.ndarray:
    """Target features on the body and cabin box faces, in the target-center frame."""
    pts = []
    n_body = cfg.feat.features_per_face
    n_cabin = max(2, cfg.feat.features_per_face - 1)
    for part, nf in [(CAR_PARTS[0], n_body), (CAR_PARTS[1], n_cabin)]:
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
    for part in CAR_PARTS:
        out.append((np.asarray(center_G, float) + R_GT @ part["center"], part["half"]))
    return out


def car_occluded(origin_G, X_G, center_G, q_TG, eps=1e-4):
    """True if the segment origin->X enters the car (body or cabin) before X."""
    d = np.asarray(X_G, float) - np.asarray(origin_G, float)
    for c, half in _parts_world(center_G, q_TG):
        t = _ray_box_slab(origin_G, d, c, q_TG, half)
        if t is not None and t < 1.0 - eps:
            return True
    return False


def car_ray_entry(origin_G, d, center_G, q_TG):
    """First entry of the ray origin + t*d (t>0) into the car parts, or None."""
    ts = []
    for c, half in _parts_world(center_G, q_TG):
        t = _ray_box_slab(origin_G, d, c, q_TG, half)
        if t is not None and t > 0:
            ts.append(t)
    return min(ts) if ts else None
