"""MuJoCo rendered scene for the vision frontend.

Renders the textured scene (checkerboard ground, textured target box, pillars)
through two mocap-mounted pinhole cameras whose intrinsics exactly match the
synthetic pipeline (K = [554.256, 0, 320; 0, 554.256, 240], no distortion).

Convention (verified numerically in tests/_mujoco_camera_check.py):
our camera frame C has +z along the optical axis; MuJoCo cameras look along
-z, so the mocap body quaternion is q_flip (x) q_CG with q_flip the JPL
quaternion of a 180-deg rotation about x, converted to [w,x,y,z].
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

from viltts.lie import quat_multiply
from viltts.config import Config
from viltts.sim.scene_layout import PILLARS

# flip: JPL quaternion of a 180-deg rotation about the camera x axis
Q_FLIP = np.array([1.0, 0.0, 0.0, 0.0])

W, H = 640, 480
FX = (W / 2.0) / np.tan(np.deg2rad(60.0) / 2.0)  # 554.256
FOVY = 2.0 * np.degrees(np.arctan((H / 2.0) / FX))


def mj_quat(q_jpl):
    """JPL q=[qx,qy,qz,qw] (world->body) -> MuJoCo [w,x,y,z]; xmat = C(q)^T."""
    q = np.asarray(q_jpl, float)
    out = np.array([q[3], q[0], q[1], q[2]])
    return out / np.linalg.norm(out)


def camera_body_quat(q_CG):
    """Mocap body quaternion [w,x,y,z] for a camera with JPL pose q_CG."""
    return mj_quat(quat_multiply(Q_FLIP, q_CG))


TEX_DIR = os.path.join("data", "_tex")


def _ensure_textures():
    """Generate aperiodic random-gradient-block textures: block edges are strong
    FAST corners, and each block's random gradient direction makes every local
    patch unique (no KLT ambiguity between adjacent blocks)."""
    os.makedirs(TEX_DIR, exist_ok=True)
    box_path = os.path.join(TEX_DIR, "box_tex.png")
    if not os.path.exists(box_path):
        from PIL import Image
        rng = np.random.default_rng(7)
        # 6x6 blocks of 42px, random grey with a random gradient direction
        n, cell = 6, 42
        img = np.zeros((n * cell, n * cell), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                g0, g1 = rng.uniform(0.1, 0.4), rng.uniform(0.6, 0.9)
                a = rng.uniform(0, 2 * np.pi)
                u = np.linspace(-1, 1, cell)
                xx, yy = np.meshgrid(u, u)
                grad = (xx * np.cos(a) + yy * np.sin(a)) / 2.0 + 0.5
                img[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = g0 + (g1 - g0) * grad
        img = (np.clip(img, 0, 1)[..., None] * np.ones((1, 1, 3)) * 255).astype(np.uint8)
        Image.fromarray(img).save(box_path)
    return box_path


def build_xml() -> str:
    box_tex = _ensure_textures()
    pillars = "\n".join(
        f'<body name="pillar_{i}" pos="{p["pos"][0]} {p["pos"][1]} {p["half"][2]}">\n'
        f'  <geom name="pillar_{i}_geom" type="box" size="{p["half"][0]} {p["half"][1]} {p["half"][2]}" '
        f'material="pillar_mat"/>\n</body>'
        for i, p in enumerate(PILLARS)
    )
    return f"""
<mujoco model="frontend_scene">
  <visual>
    <global offwidth="{W}" offheight="{H}" elevation="0" azimuth="0"/>
  </visual>
  <asset>
    <texture name="ground_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.72 0.72 0.72" rgb2="0.42 0.42 0.42"/>
    <material name="ground_mat" texture="ground_tex" texrepeat="15 15" reflectance="0.02"/>

    <texture name="box_tex" type="2d" file="{box_tex}"/>
    <material name="box_mat" texture="box_tex" texrepeat="1 1" reflectance="0.05"/>

    <texture name="pillar_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.60 0.60 0.88" rgb2="0.22 0.22 0.48"/>
    <material name="pillar_mat" texture="pillar_tex" texrepeat="2 3" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="0.3 0.2 -1" diffuse="0.85 0.85 0.85"/>
    <light directional="true" pos="-6 4 6" dir="0.5 -0.3 -1" diffuse="0.35 0.35 0.35"/>
    <geom name="floor" type="plane" size="30 30 0.1" material="ground_mat"/>

    {pillars}

    <body name="target" mocap="true" pos="0 0 0.5" quat="1 0 0 0">
      <geom name="target_box" type="box" size="0.5 0.5 0.5" material="box_mat"/>
    </body>

    <body name="cambody_L" mocap="true" pos="0 0 4" quat="1 0 0 0">
      <camera name="camL" fovy="{FOVY:.6f}" resolution="{W} {H}"/>
    </body>
    <body name="cambody_R" mocap="true" pos="0 0 4" quat="1 0 0 0">
      <camera name="camR" fovy="{FOVY:.6f}" resolution="{W} {H}"/>
    </body>
  </worldbody>
</mujoco>
"""


class MuJoCoScene:
    def __init__(self, cfg: Config):
        self.m = mujoco.MjModel.from_xml_string(build_xml())
        self.d = mujoco.MjData(self.m)
        self.renderer = mujoco.Renderer(self.m, H, W)
        self.tid = self.m.body("target").mocapid[0]
        self.clid = self.m.body("cambody_L").mocapid[0]
        self.crid = self.m.body("cambody_R").mocapid[0]
        self._target_geom_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "target_box")

    def set_poses(self, box_center, q_TG, p_CL, q_CL, p_CR, q_CR):
        d = self.d
        d.mocap_pos[self.tid] = box_center
        d.mocap_quat[self.tid] = mj_quat(q_TG)
        d.mocap_pos[self.clid] = p_CL
        d.mocap_quat[self.clid] = camera_body_quat(q_CL)
        d.mocap_pos[self.crid] = p_CR
        d.mocap_quat[self.crid] = camera_body_quat(q_CR)
        mujoco.mj_forward(self.m, d)

    def render_rgb(self, cam="camL"):
        self.renderer.update_scene(self.d, camera=cam)
        return self.renderer.render()  # (H, W, 3) uint8

    def render_seg(self, cam="camL"):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.d, camera=cam)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        return seg

    def target_mask(self, cam="camL"):
        """Binary mask (H, W) of the target box from the segmentation map."""
        seg = self.render_seg(cam)
        # mujoco >=3.15 returns a 2-channel segmap; channel 0 = geom ids
        geom_ids = seg[..., 0] if seg.ndim == 3 else seg
        return geom_ids == self._target_geom_id

    def close(self):
        try:
            self.renderer.close()
        except Exception:
            pass
