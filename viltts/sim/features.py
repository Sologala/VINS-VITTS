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
    """Static features scattered on the ground plane (z=0) and slightly above."""
    s = cfg.feat.static_spread
    n = cfg.feat.n_static
    pts = np.empty((n, 3))
    for i in range(n):
        if i % 4 == 0:
            # a fraction elevated (on small poles) for vertical structure
            z = rng.uniform(0.0, 2.0)
        else:
            z = 0.0
        pts[i] = [rng.uniform(-s, s), rng.uniform(-s, s), z]
    return pts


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
    d = X_G - origin_G
    R_TG = quat_2_Rot(q_TG)  # maps G -> T
    o = R_TG @ (origin_G - box_center_G)
    dT = R_TG @ d
    tmin, tmax = -np.inf, np.inf
    for k in range(3):
        if abs(dT[k]) < 1e-12:
            if o[k] < -half_extent or o[k] > half_extent:
                return False
        else:
            t1 = (-half_extent - o[k]) / dT[k]
            t2 = (half_extent - o[k]) / dT[k]
            tnear, tfar = min(t1, t2), max(t1, t2)
            tmin = max(tmin, tnear)
            tmax = min(tmax, tfar)
            if tmin > tmax:
                return False
    tmin = max(tmin, 0.0)
    tmax = min(tmax, 1.0)
    return (tmax - tmin) > eps and tmin < 1.0 - eps
