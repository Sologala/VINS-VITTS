"""Verify the MuJoCo camera (mocap-mounted) matches the synthetic pinhole pipeline.

Places bright marker spheres at known world points, renders through a mocap
camera set to our camera pose (q_CG, p_CG), and checks the markers project to
the same pixels as the analytic projection (K, R_CG, p_CG).
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

from viltts.lie import quat_2_Rot, quat_exp, quat_multiply, quat_norm
from viltts.sim.trajectories import _look_at_quat
from viltts.sim.sensors import camera_intrinsics
from viltts.config import Config


K = camera_intrinsics(Config())  # fx=fy=554.256, cx=320, cy=240
FOVY = 2.0 * np.degrees(np.arctan((240.0 / 2.0) / K[1, 1]))

XML = """
<mujoco>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture name="gt" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.8 0.8 0.8" rgb2="0.3 0.3 0.3"/>
    <material name="gm" texture="gt" texrepeat="8 8" reflectance="0.02"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="0.2 0.1 -1"/>
    <geom name="floor" type="plane" size="30 30 0.1" material="gm"/>
    <geom name="markerA" type="sphere" pos="1.0 2.0 3.0" size="0.08" rgba="1 0 0 1"/>
    <geom name="markerB" type="sphere" pos="-2.0 1.0 0.5" size="0.08" rgba="0 1 0 1"/>
    <geom name="markerC" type="sphere" pos="3.0 -1.0 2.0" size="0.08" rgba="0 0 1 1"/>
    <body name="cambody" mocap="true" pos="0 0 5" quat="1 0 0 0">
      <camera name="cam" fovy="FOVY_PLACEHOLDER" resolution="640 480"/>
    </body>
  </worldbody>
</mujoco>
""".replace("FOVY_PLACEHOLDER", f"{FOVY:.4f}")


def mj_quat(q_jpl):
    """JPL q=[qx,qy,qz,qw] (world->body) -> MuJoCo [w,x,y,z]; xmat = C(q)^T."""
    q = np.array([q_jpl[3], q_jpl[0], q_jpl[1], q_jpl[2]])
    return q / np.linalg.norm(q)


def project(X_G, q_CG, p_CG):
    R = quat_2_Rot(q_CG)
    xc = R @ (X_G - p_CG)
    return np.array([K[0, 0] * xc[0] / xc[2] + K[0, 2], K[1, 1] * xc[1] / xc[2] + K[1, 2]])


def main():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, 480, 640)
    cid = m.body("cambody").mocapid[0]

    # ---- orientation convention check (standard CV camera: x right, y down) ----
    # A look-at camera from (0,0,5) to the origin: world +z ("up") must map to
    # decreasing v (top of image), and a point offset along camera +x must map
    # to larger u. Regression guard against a 180-deg image-plane rotation.
    p_test = np.array([4.0, 3.0, 5.0])
    q_test = _look_at_quat(p_test, np.zeros(3))
    R_test = quat_2_Rot(q_test)
    assert np.allclose(R_test @ R_test.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R_test) - 1.0) < 1e-9
    assert R_test[1, 2] < -0.5, "camera +y must point downward in the world"
    assert np.linalg.norm(R_test[0, 2]) < 1e-9, "camera +x must be horizontal"
    c = np.zeros(3)
    u_c, v_c = project(c, q_test, p_test)
    u_up, v_up = project(c + np.array([0.0, 0.0, 1.0]), q_test, p_test)
    u_right, _ = project(c + R_test[0], q_test, p_test)
    assert v_up < v_c, "world-up must map to smaller v (upright image)"
    assert u_right > u_c, "camera +x must map to larger u (not mirrored)"
    print("camera convention check: upright, not mirrored -> OK")

    rng = np.random.default_rng(0)
    for trial in range(8):
        # camera poses that look roughly at the origin (markers stay in front)
        p_CG = rng.standard_normal(3) * 3.0 + np.array([0.0, 0.0, 5.0])
        q_CG = _look_at_quat(p_CG, np.zeros(3))
        q_CG = quat_norm(quat_multiply(quat_exp(rng.standard_normal(3) * 0.3), q_CG))
        # MuJoCo camera looks along -z: flip our +z-optical frame 180deg about x
        q_flip = np.array([1.0, 0.0, 0.0, 0.0])  # JPL quat for 180 deg about x
        q_mj = quat_multiply(q_flip, q_CG)
        d.mocap_pos[cid] = p_CG
        d.mocap_quat[cid] = mj_quat(q_mj)
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera="cam")
        img = renderer.render()

        for name, ch in [("markerA", 0), ("markerB", 1), ("markerC", 2)]:
            X_G = np.array(d.geom(name).xpos)
            xc = quat_2_Rot(q_CG) @ (X_G - p_CG)
            uv = project(X_G, q_CG, p_CG)
            u, v = int(round(uv[0])), int(round(uv[1]))
            if xc[2] <= 0:
                print(f"trial {trial} {name}: behind camera (depth {xc[2]:.1f})")
                continue
            if 0 <= u < 640 and 0 <= v < 480:
                window = img[max(0, v - 8):v + 9, max(0, u - 8):u + 9]
                dom = window[..., ch].max()
                print(f"trial {trial} {name}: proj=({uv[0]:6.1f},{uv[1]:6.1f}) render_max_ch{ch}={dom:.0f} -> {'OK' if dom > 120 else 'MISS'}")
            else:
                print(f"trial {trial} {name}: outside image ({uv[0]:.0f},{uv[1]:.0f})")

    # segmentation encoding check
    renderer.enable_segmentation_rendering()
    q_CG = quat_exp(np.array([0.2, -0.3, 0.1]))
    p_CG = np.array([0.0, 0.0, 6.0])
    q_mj = quat_multiply(np.array([1.0, 0.0, 0.0, 0.0]), q_CG)
    d.mocap_pos[cid] = p_CG
    d.mocap_quat[cid] = mj_quat(q_mj)
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera="cam")
    seg = renderer.render()
    gidA = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "markerA")
    gidB = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "markerB")
    gidF = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    print("seg dtype", seg.dtype, "geom ids A/B/floor:", gidA, gidB, gidF)
    vals, counts = np.unique(seg, return_counts=True)
    for v, c in list(zip(vals, counts))[:10]:
        print(f"  seg value {v}: geomid={v >> 8} objid={v & 0xFF} count={c}")


if __name__ == "__main__":
    main()
