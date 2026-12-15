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


def _ensure_boat_assets():
    """Procedural hull mesh (convex, pointed bow) + water ripple texture."""
    os.makedirs(TEX_DIR, exist_ok=True)
    hull_path = os.path.join(TEX_DIR, "boat_hull.obj")
    if not os.path.exists(hull_path):
        from scipy.spatial import ConvexHull
        # top pentagon (deck, z=0.8) + inset bottom pentagon (z=-0.2)
        top = np.array([[-2.0, -0.75, 0.8], [-2.0, 0.75, 0.8], [-0.5, -0.75, 0.8],
                        [-0.5, 0.75, 0.8], [2.0, 0.0, 0.8]])
        bot = top.copy()
        bot[:, 2] = -0.2
        bot[:, :2] *= np.array([0.9, 0.73])
        V = np.vstack([top, bot])
        hull = ConvexHull(V)
        lines = [f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for v in V]
        lines += [f"vt {(v[0] + 2.0) / 4.0:.4f} {(v[1] + 0.75) / 1.5:.4f}" for v in V]
        for s in hull.simplices:
            lines.append(f"f {s[0] + 1}/{s[0] + 1} {s[1] + 1}/{s[1] + 1} {s[2] + 1}/{s[2] + 1}")
        with open(hull_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    boat_tex = os.path.join(TEX_DIR, "boat_tex.png")
    if not os.path.exists(boat_tex):
        from PIL import Image
        rng = np.random.default_rng(17)
        n, cell = 6, 42
        img = np.zeros((n * cell, n * cell), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                g0, g1 = rng.uniform(0.15, 0.4), rng.uniform(0.75, 1.0)
                a = rng.uniform(0, 2 * np.pi)
                u = np.linspace(-1, 1, cell)
                xx, yy = np.meshgrid(u, u)
                grad = (xx * np.cos(a) + yy * np.sin(a)) / 2.0 + 0.5
                img[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = g0 + (g1 - g0) * grad
        im = (np.clip(img, 0, 1)[..., None] * np.ones((1, 1, 3)) * 255).astype(np.uint8)
        Image.fromarray(im).save(boat_tex)
    water_path = os.path.join(TEX_DIR, "water_tex.png")
    if not os.path.exists(water_path):
        from PIL import Image
        rng = np.random.default_rng(11)
        n = 256
        u = np.linspace(0.0, 1.0, n, endpoint=False)
        xx, yy = np.meshgrid(u, u)
        # quasi-periodic ripples (integer wave numbers -> tileable) + smooth noise
        h = (0.55 * np.sin(2 * np.pi * (3 * xx + 0.35 * np.sin(2 * np.pi * 2 * yy)))
             + 0.45 * np.sin(2 * np.pi * (5 * yy + 0.4 * np.sin(2 * np.pi * 3 * xx))
                              + 2 * np.pi * xx))
        noise = rng.standard_normal((n, n))
        # cheap periodic low-pass: blur via FFT
        F = np.fft.fft2(noise)
        ky = np.fft.fftfreq(n)[:, None] * n
        kx = np.fft.fftfreq(n)[None, :] * n
        F = F * np.exp(-(kx ** 2 + ky ** 2) / (2 * 6.0 ** 2))
        noise = np.real(np.fft.ifft2(F))
        noise = noise / (noise.std() + 1e-9)
        v = 0.5 + 0.30 * h + 0.22 * noise
        img = np.zeros((n, n, 3), dtype=np.float32)
        img[..., 0] = 0.08 + 0.24 * v
        img[..., 1] = 0.22 + 0.36 * v
        img[..., 2] = 0.36 + 0.42 * v
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(water_path)
    return hull_path, water_path, boat_tex


def build_boat_xml() -> str:
    """Boat scene: water plane, buoys + islets as landmarks, a 4 m boat target."""
    box_tex = _ensure_textures()
    hull_path, water_path, boat_tex = _ensure_boat_assets()
    ship_path = os.path.join("assets", "models", "sail_ship.obj")
    from viltts.sim.boat_layout import BUOYS, ISLETS

    buoys = "\n".join(
        f'<body name="buoy_{i}" pos="{x:.2f} {y:.2f} 0.15">\n'
        f'  <geom name="buoy_{i}_geom" type="sphere" size="{r:.2f}" material="buoy_mat"/>\n</body>'
        for i, (x, y, r) in enumerate(BUOYS)
    )
    islets = "\n".join(
        f'<body name="islet_{i}" pos="{p["pos"][0]:.2f} {p["pos"][1]:.2f} {p["half"][2]:.2f}">\n'
        f'  <geom name="islet_{i}_geom" type="box" size="{p["half"][0]:.2f} {p["half"][1]:.2f} {p["half"][2]:.2f}" '
        f'material="islet_mat"/>\n</body>'
        for i, p in enumerate(ISLETS)
    )
    return f"""
<mujoco model="boat_scene">
  <visual>
    <global offwidth="{W}" offheight="{H}" elevation="0" azimuth="0"/>
  </visual>
  <asset>
    <texture name="water_tex" type="2d" file="{water_path}"/>
    <material name="water_mat" texture="water_tex" texrepeat="6 6" reflectance="0.08"/>

    <texture name="boat_tex" type="2d" file="{boat_tex}"/>
    <material name="boat_mat" texture="boat_tex" texrepeat="1 1" reflectance="0.05"/>

    <texture name="buoy_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.90 0.30 0.20" rgb2="0.95 0.95 0.95"/>
    <material name="buoy_mat" texture="buoy_tex" texrepeat="2 2" reflectance="0.05"/>

    <texture name="islet_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.50 0.44 0.32" rgb2="0.28 0.33 0.24"/>
    <material name="islet_mat" texture="islet_tex" texrepeat="2 2" reflectance="0.05"/>

    <mesh name="boat_hull_mesh" file="{ship_path}"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="0.3 0.2 -1" diffuse="0.85 0.85 0.85"/>
    <light directional="true" pos="-6 4 6" dir="0.5 -0.3 -1" diffuse="0.35 0.35 0.35"/>
    <geom name="water" type="plane" size="80 80 0.1" material="water_mat"/>

    {buoys}
    {islets}

    <body name="target" mocap="true" pos="0 0 0" quat="1 0 0 0">
      <!-- Quaternius "Sail Ship" (CC0, poly.pizza): 4.5 m long, waterline at z=0 -->
      <geom name="boat_hull" type="mesh" mesh="boat_hull_mesh" material="boat_mat"
            contype="0" conaffinity="0"/>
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


def build_car_xml() -> str:
    """Car scene: checker ground + roadside pillars + a 4.4 m car target
    (body + cabin boxes, 4 wheel cylinders); target center at z = 0.75."""
    box_tex = _ensure_textures()
    from viltts.sim.car_layout import CAR_PILLARS

    pillars = "\n".join(
        f'<body name="pillar_{i}" pos="{p["pos"][0]} {p["pos"][1]} {p["half"][2]}">\n'
        f'  <geom name="pillar_{i}_geom" type="box" size="{p["half"][0]} {p["half"][1]} {p["half"][2]}" '
        f'material="pillar_mat"/>\n</body>'
        for i, p in enumerate(CAR_PILLARS)
    )
    wheels = "\n".join(
        f'      <geom name="car_wheel_{i}" type="cylinder" pos="{wx:.2f} {wy:.2f} -0.42" '
        f'size="0.33 0.12" quat="0.70710678 0.70710678 0 0" material="wheel_mat" '
        f'contype="0" conaffinity="0"/>'
        for i, (wx, wy) in enumerate([(1.35, 0.84), (1.35, -0.84), (-1.35, 0.84), (-1.35, -0.84)])
    )
    return f"""
<mujoco model="car_scene">
  <visual>
    <global offwidth="{W}" offheight="{H}" elevation="0" azimuth="0"/>
  </visual>
  <asset>
    <texture name="ground_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.72 0.72 0.72" rgb2="0.42 0.42 0.42"/>
    <material name="ground_mat" texture="ground_tex" texrepeat="15 15" reflectance="0.02"/>

    <texture name="car_tex" type="2d" file="{box_tex}"/>
    <material name="car_mat" texture="car_tex" texrepeat="1 1" reflectance="0.05"/>

    <mesh name="car_mesh" file="assets/models/mazda_rx7.obj"/>

    <texture name="pillar_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.60 0.60 0.88" rgb2="0.22 0.22 0.48"/>
    <material name="pillar_mat" texture="pillar_tex" texrepeat="2 3" reflectance="0.05"/>

    <texture name="wheel_tex" type="2d" builtin="checker" width="64" height="64"
             rgb1="0.25 0.25 0.25" rgb2="0.08 0.08 0.08"/>
    <material name="wheel_mat" texture="wheel_tex" texrepeat="2 2" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="0.3 0.2 -1" diffuse="0.85 0.85 0.85"/>
    <light directional="true" pos="-6 4 6" dir="0.5 -0.3 -1" diffuse="0.35 0.35 0.35"/>
    <geom name="floor" type="plane" size="40 40 0.1" material="ground_mat"/>

    {pillars}

    <body name="target" mocap="true" pos="0 0 0.75" quat="1 0 0 0">
      <!-- IvOfficial "Mazda RX-7" (CC-BY, poly.pizza): 4.3 m long, wheels at z=0 -->
      <geom name="car_body" type="mesh" mesh="car_mesh" pos="0 0 -0.75" material="car_mat"
            contype="0" conaffinity="0"/>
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
    def __init__(self, cfg: Config, scene: str | None = None):
        scene = scene or getattr(cfg, "scene", "land")
        self.scene = scene
        if scene == "boat":
            xml = build_boat_xml()
        elif scene == "car":
            xml = build_car_xml()
        else:
            xml = build_xml()
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.renderer = mujoco.Renderer(self.m, H, W)
        self.tid = self.m.body("target").mocapid[0]
        self.clid = self.m.body("cambody_L").mocapid[0]
        self.crid = self.m.body("cambody_R").mocapid[0]
        if scene == "boat":
            names = ["boat_hull"]
        elif scene == "car":
            names = ["car_body"]
        else:
            names = ["target_box"]
        self._target_geom_ids = {
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names
        }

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
        """Binary mask (H, W) of the target from the segmentation map."""
        seg = self.render_seg(cam)
        # mujoco >=3.15 returns a 2-channel segmap; channel 0 = geom ids
        geom_ids = seg[..., 0] if seg.ndim == 3 else seg
        return np.isin(geom_ids, list(self._target_geom_ids))

    def close(self):
        try:
            self.renderer.close()
        except Exception:
            pass
