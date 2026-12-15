"""Feature placement, projection and occlusion.

Target features lie on the surface of the 1m box (in the box-center frame);
their body-frame coordinates (relative to the representative point) are obtained
by subtracting the representative-point offset.
"""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot
from viltts.config import Config


def target_features_box_frame(cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Target feature points on the 6 faces of the box, in box-center frame."""
    s = cfg.feat.box_size / 2.0  # half extent
    n = cfg.feat.features_per_face
    faces = []
    lo, hi = -s, s
    for _ in range(n):
        faces.append([s, rng.uniform(lo, hi), rng.uniform(lo, hi)])
        faces.append([-s, rng.uniform(lo, hi), rng.uniform(lo, hi)])
        faces.append([rng.uniform(lo, hi), s, rng.uniform(lo, hi)])
        faces.append([rng.uniform(lo, hi), -s, rng.uniform(lo, hi)])
        faces.append([rng.uniform(lo, hi), rng.uniform(lo, hi), s])
        faces.append([rng.uniform(lo, hi), rng.uniform(lo, hi), -s])
    return np.array(faces)


def static_features(cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Static features matching the rendered scene: ground grid + pillar faces."""
    from viltts.sim.scene_layout import ground_grid_points, pillar_face_points

    ground = ground_grid_points()
    pillars = pillar_face_points(seed=int(rng.integers(0, 2**31)))
    # keep the total count in the configured ballpark
    n = cfg.feat.n_static
    if len(ground) + len(pillars) > n:
        keep_g = int(n * 0.6)
        keep_p = n - keep_g
        idx_g = rng.choice(len(ground), keep_g, replace=False)
        idx_p = rng.choice(len(pillars), keep_p, replace=False)
        return np.vstack([ground[idx_g], pillars[idx_p]])
    return np.vstack([ground, pillars])


def project_point(X_G: np.ndarray, q_CG: np.ndarray, p_CG: np.ndarray, K: np.ndarray):
    """Project a world point to pixel coords. Returns (u, v, depth, ok)."""
    X_G = np.asarray(X_G, dtype=float)
    R_CG = quat_2_Rot(q_CG)
    X_C = R_CG @ (X_G - p_CG)
    depth = X_C[2]
    if depth <= 1e-3:
        return None, None, depth, False
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * X_C[0] / depth + cx
    v = fy * X_C[1] / depth + cy
    return u, v, depth, True


def ray_box_occluded(
    origin_G: np.ndarray,
    X_G: np.ndarray,
    box_center_G: np.ndarray,
    q_TG: np.ndarray,
    half_extent: float = 0.5,
    eps: float = 1e-4,
) -> bool:
    """True if the segment origin->X passes through the target box *before*
    reaching the feature, i.e. the feature is on the far side of the box.

    A feature lying exactly on the near surface only touches the box at the
    segment endpoint (t~1), giving a degenerate intersection -> not occluded.
    """
    origin_G = np.asarray(origin_G, dtype=float)
    X_G = np.asarray(X_G, dtype=float)
    t_entry = _ray_box_slab(origin_G, X_G - origin_G, box_center_G, q_TG, half_extent)
    if t_entry is None:
        return False
    # occluded if the box interior is entered substantially before the feature
    return t_entry < 1.0 - eps


def _ray_box_slab(origin_G, d, box_center_G, q_TG, half_extent):
    """Slab test: entry t of ray origin + t*d into the box, or None if no hit.

    d is NOT normalized (t is in units of |d|); the hit is the full ray
    (t in [0, inf)).
    """
    origin_G = np.asarray(origin_G, dtype=float)
    d = np.asarray(d, dtype=float)
    half = np.asarray(half_extent, dtype=float)
    if half.ndim == 0:
        half = np.full(3, float(half))
    R = quat_2_Rot(q_TG)
    o = R @ (origin_G - np.asarray(box_center_G, dtype=float))
    dT = R @ d
    tmin, tmax = 0.0, np.inf
    for k in range(3):
        if abs(dT[k]) < 1e-12:
            if o[k] < -half[k] or o[k] > half[k]:
                return None
        else:
            t1 = (-half[k] - o[k]) / dT[k]
            t2 = (half[k] - o[k]) / dT[k]
            tnear, tfar = min(t1, t2), max(t1, t2)
            tmin = max(tmin, tnear)
            tmax = min(tmax, tfar)
            if tmin > tmax:
                return None
    return tmin


def ray_box_entry(origin_G, d, box_center_G, q_TG, half_extent):
    """Entry t of a ray into the box (units of |d|), or None."""
    return _ray_box_slab(origin_G, d, box_center_G, q_TG, half_extent)


def ray_aabb_occluded(origin_G, X_G, center_G, half_extent, eps=1e-4):
    """True if the segment origin->X passes through an axis-aligned box."""
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    t_entry = _ray_box_slab(origin_G, np.asarray(X_G, dtype=float) - origin_G,
                            center_G, q_id, half_extent)
    return t_entry is not None and t_entry < 1.0 - eps
