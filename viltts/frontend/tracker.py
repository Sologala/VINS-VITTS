"""Vision frontend: FAST detection + KLT tracking + 8-point RANSAC.

Pipeline per frame (mirrors the paper's real-experiment frontend):
  * FAST features initialized in a uniform grid over the left image
  * KLT: left-left and right-right temporal tracks + left-right stereo match;
    a track is terminated if any of the three matches fails
  * 8-point RANSAC on the *static* feature set for outlier rejection
  * feature class (target / static) is decided once, at feature creation,
    by the segmentation mask of the left image

Feature IDs are stable across frames and shared by the left/right cameras.
"""
from __future__ import annotations

import cv2
import numpy as np

LK_PARAMS = dict(winSize=(11, 11), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class FeatureTracker:
    def __init__(self, W=640, H=480, max_features=200, grid=(10, 8),
                 fast_threshold=20, klt_err=40.0, ransac_err=1.5, ransac_conf=0.999,
                 fb_err=1.5, min_disp=4.0, max_disp=20.0, mono=False):
        self.W, self.H = W, H
        # mono=True: single left camera only (no KLT right/stereo matching and
        # no disparity gating; features are accepted by bounds + temporal FB)
        self.mono = mono
        self.max_features = max_features
        self.grid = grid
        self.fast = cv2.FastFeatureDetector_create(threshold=fast_threshold,
                                                   nonmaxSuppression=True)
        self.klt_err = klt_err
        self.ransac_err = ransac_err
        self.ransac_conf = ransac_conf
        self.fb_err = fb_err
        # stereo disparity acceptance (px): keeps features at 3-18 m where the
        # 0.1 m baseline gives reliable triangulation; far features have huge
        # depth uncertainty and poison the filter
        self.min_disp = min_disp
        self.max_disp = max_disp
        self.active = {}  # id -> {"L": (x,y), "R": (x,y), "cls": 0|1}
        self.next_id = 1
        self.prev_grayL = None
        self.prev_grayR = None
        self.stats = {"n_detected": 0, "n_active": 0, "n_killed_klt": 0,
                      "n_killed_ransac": 0, "n_killed_target_ransac": 0, "n_target": 0}

    # ---- helpers ----
    def _cell_of(self, x, y):
        cw, ch = self.W / self.grid[0], self.H / self.grid[1]
        return int(np.clip(x // cw, 0, self.grid[0] - 1)), int(np.clip(y // ch, 0, self.grid[1] - 1))

    def _in_bounds(self, p):
        x, y = p
        return 2 <= x < self.W - 2 and 2 <= y < self.H - 2

    def _klt(self, img0, img1, pts):
        if len(pts) == 0:
            return np.zeros((0, 1, 2)), np.zeros((0, 1), np.uint8), np.zeros((0, 1))
        npts, st, err = cv2.calcOpticalFlowPyrLK(img0, img1, pts, None, **LK_PARAMS)
        return npts, st, err

    def _fb_err(self, img0, img1, pts0, pts1):
        """Forward-backward error (px): track back and measure the distance."""
        if len(pts0) == 0:
            return np.zeros((0, 1))
        back, stb, _ = cv2.calcOpticalFlowPyrLK(img1, img0, pts1, None, **LK_PARAMS)
        out = np.full((len(pts0), 1), np.inf)
        ok = stb[:, 0] == 1
        out[ok, 0] = np.linalg.norm(back[ok, 0] - pts0[ok, 0], axis=1)
        return out

    def _detect(self, gray, occupied_cells):
        """FAST keypoints in free grid cells, up to `per_cell` strongest each."""
        kps = self.fast.detect(gray, None)
        cells = {}
        for kp in kps:
            c = self._cell_of(kp.pt[0], kp.pt[1])
            if c in occupied_cells:
                continue
            cells.setdefault(c, []).append(kp)
        per_cell = max(1, self.max_features // (self.grid[0] * self.grid[1]))
        picked = []
        for c, lst in cells.items():
            lst.sort(key=lambda kp: -kp.response)
            picked.extend(lst[:per_cell])
        self.stats["n_detected"] += len(picked)
        return np.array([[kp.pt[0], kp.pt[1]] for kp in picked], np.float32).reshape(-1, 1, 2)

    # ---- main step ----
    def step(self, grayL, grayR, maskL):
        """Advance one frame. Returns dict feat_id -> {"cls":, "L": (u,v), "R": (u,v)}."""
        if self.prev_grayL is None:
            self._init_frame(grayL, grayR, maskL)
        else:
            self._track_frame(grayL, grayR, maskL)
        self.prev_grayL = grayL
        self.prev_grayR = grayR
        self.stats["n_active"] = len(self.active)
        self.stats["n_target"] = sum(1 for a in self.active.values() if a["cls"] == 1)
        return {i: {"cls": a["cls"], "L": tuple(a["L"]), "R": tuple(a["R"])}
                for i, a in self.active.items()}

    def _init_frame(self, grayL, grayR, maskL):
        ptsL = self._detect(grayL, set())
        if len(ptsL) == 0:
            return
        if self.mono:
            for i in range(len(ptsL)):
                p = ptsL[i][0]
                if not self._in_bounds(p):
                    continue
                x, y = p
                cls = 1 if maskL[int(round(y)), int(round(x))] else 0
                self.active[self.next_id] = {"L": p.copy(), "R": p.copy(), "cls": cls}
                self.next_id += 1
            return
        ptsR, st, err = self._klt(grayL, grayR, ptsL)
        fb = self._fb_err(grayL, grayR, ptsL, ptsR)
        for i in range(len(ptsL)):
            if (st[i] and err[i] < self.klt_err and fb[i] < self.fb_err
                    and self._in_bounds(ptsR[i][0])):
                x, y = ptsL[i][0]
                disp = x - ptsR[i][0][0]
                if not (self.min_disp <= disp <= self.max_disp):
                    continue
                cls = 1 if maskL[int(round(y)), int(round(x))] else 0
                self.active[self.next_id] = {"L": ptsL[i][0].copy(), "R": ptsR[i][0].copy(), "cls": cls}
                self.next_id += 1

    def _track_frame(self, grayL, grayR, maskL):
        ids = list(self.active.keys())
        n = len(ids)
        if n == 0:
            self._init_frame(grayL, grayR, maskL)
            return
        ptsL = np.array([self.active[i]["L"] for i in ids], np.float32).reshape(-1, 1, 2)
        prev_pos = {i: self.active[i]["L"].copy() for i in ids}
        newL, stL, errL = self._klt(self.prev_grayL, grayL, ptsL)   # left-left
        fbL = self._fb_err(self.prev_grayL, grayL, ptsL, newL)

        if self.mono:
            survivors = []
            for j, i in enumerate(ids):
                if (stL[j] and errL[j] < self.klt_err and fbL[j] < self.fb_err
                        and self._in_bounds(newL[j][0])):
                    self.active[i]["L"] = newL[j][0].copy()
                    self.active[i]["R"] = newL[j][0].copy()
                    survivors.append(i)
                else:
                    del self.active[i]
            self.stats["n_killed_klt"] += n - len(survivors)
        else:
            ptsR = np.array([self.active[i]["R"] for i in ids], np.float32).reshape(-1, 1, 2)
            newR, stR, errR = self._klt(self.prev_grayR, grayR, ptsR)   # right-right
            newR2, stLR, errLR = self._klt(grayL, grayR, newL)          # left-right stereo
            fbR = self._fb_err(self.prev_grayR, grayR, ptsR, newR)
            fbLR = self._fb_err(grayL, grayR, newL, newR2)
            survivors = []
            for j, i in enumerate(ids):
                if (stL[j] and stR[j] and stLR[j]
                        and errL[j] < self.klt_err and errR[j] < self.klt_err and errLR[j] < self.klt_err
                        and fbL[j] < self.fb_err and fbR[j] < self.fb_err and fbLR[j] < self.fb_err
                        and self._in_bounds(newL[j][0]) and self._in_bounds(newR2[j][0])):
                    self.active[i]["L"] = newL[j][0].copy()
                    self.active[i]["R"] = newR2[j][0].copy()
                    survivors.append(i)
                else:
                    del self.active[i]
            self.stats["n_killed_klt"] += n - len(survivors)

        # ---- 8-point RANSAC on static features (temporal left-left) ----
        static_ids = [i for i in survivors if i in self.active and self.active[i]["cls"] == 0]
        if len(static_ids) >= 8:
            p0 = np.array([prev_pos[i] for i in static_ids], np.float32)
            p1 = np.array([self.active[i]["L"] for i in static_ids], np.float32)
            F, inl = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC,
                                            self.ransac_err, self.ransac_conf)
            if inl is not None:
                for k, i in enumerate(static_ids):
                    if inl[k] == 0:
                        del self.active[i]
                self.stats["n_killed_ransac"] += int((inl == 0).sum())

        # NOTE: no temporal RANSAC on target features — they cluster in a small
        # image region (ill-conditioned F); target outliers are rejected by the
        # estimator's iterative Mahalanobis gate instead.

        # ---- new features in free grid cells ----
        occupied = {self._cell_of(a["L"][0], a["L"][1]) for a in self.active.values()}
        new_pts = self._detect(grayL, occupied)
        if len(new_pts) and self.mono:
            for i in range(len(new_pts)):
                p = new_pts[i][0]
                if not self._in_bounds(p):
                    continue
                x, y = p
                cls = 1 if maskL[int(round(y)), int(round(x))] else 0
                self.active[self.next_id] = {"L": p.copy(), "R": p.copy(), "cls": cls}
                self.next_id += 1
        elif len(new_pts):
            newR, st, err = self._klt(grayL, grayR, new_pts)
            fb = self._fb_err(grayL, grayR, new_pts, newR)
            for i in range(len(new_pts)):
                if (st[i] and err[i] < self.klt_err and fb[i] < self.fb_err
                        and self._in_bounds(newR[i][0])):
                    x, y = new_pts[i][0]
                    disp = x - newR[i][0][0]
                    if not (self.min_disp <= disp <= self.max_disp):
                        continue
                    cls = 1 if maskL[int(round(y)), int(round(x))] else 0
                    self.active[self.next_id] = {"L": new_pts[i][0].copy(), "R": newR[i][0].copy(), "cls": cls}
                    self.next_id += 1
