"""Target segmentation masks: MuJoCo ground-truth segmentation (baseline F-seg)
or rembg/u2net salient-object segmentation (main F-rembg result)."""
from __future__ import annotations

import cv2
import numpy as np


class MujocoSegMasker:
    """Ground-truth masks from the MuJoCo segmentation rendering."""

    def __init__(self, scene, dilate=5):
        self.scene = scene
        self.n_calls = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))

    def mask(self, rgbL, rgbR):
        """Returns (maskL, maskR) bool arrays (dilated: KLT positions at the
        box silhouette can jitter outside the raw mask)."""
        self.n_calls += 1
        mL = cv2.dilate(self.scene.target_mask("camL").astype(np.uint8), self.kernel) > 0
        mR = cv2.dilate(self.scene.target_mask("camR").astype(np.uint8), self.kernel) > 0
        return mL, mR


class RembgMasker:
    """rembg (u2net) salient-object masks, computed at low resolution."""

    def __init__(self, low=(320, 240), post_process=False):
        from rembg import new_session, remove

        self._remove = remove
        self._sess = new_session("u2net")
        self.low = low
        self.post_process = post_process
        self.n_calls = 0
        self._warned = False
        self._dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def _mask_one(self, rgb):
        small = cv2.resize(rgb, self.low, interpolation=cv2.INTER_AREA)
        out = self._remove(small, session=self._sess, post_process_mask=self.post_process)
        alpha = out[:, :, 3]
        mask = (alpha > 128).astype(np.uint8)
        mask = cv2.dilate(mask, self._dilate_k)
        return cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    def mask(self, rgbL, rgbR):
        self.n_calls += 1
        return self._mask_one(rgbL), self._mask_one(rgbR)
