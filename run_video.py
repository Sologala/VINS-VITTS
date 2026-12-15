"""Render the VILTT reproduction video with MuJoCo (offscreen EGL).

Left panel : MuJoCo 3D scene: ground plane, target box (blue = GT,
             translucent red = VILTT estimate), target feature markers,
             static features, tracking robot (GT solid sphere,
             estimate purple sphere).  Camera slowly orbits the scene.
Right panel: top-down trajectory comparison with the current positions.
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

from viltts.sim.dataset import Dataset
from viltts.lie import quat_2_Rot, Rot_2_quat, quat_2_Rot
from run_est import umeyama

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"


def kabsch(P, Q):
    """Rigid alignment (no scale): Q ~ R P + t."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    pm = P.mean(0); qm = Q.mean(0)
    X = P - pm; Y = Q - qm
    U, _, Vt = np.linalg.svd(X.T @ Y)
    d = np.ones(3)
    if np.linalg.det(U @ Vt) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    t = qm - R @ pm
    return R, t


def mj_quat(q_jpl):
    """JPL q=[qx,qy,qz,qw] (world->body) -> MuJoCo [w,x,y,z] (body->world).

    Verified: MuJoCo xmat equals C(q)^T (body->world) for [qw, qx, qy, qz].
    """
    q_jpl = np.asarray(q_jpl, float)
    q = np.array([q_jpl[3], q_jpl[0], q_jpl[1], q_jpl[2]])
    return q / np.linalg.norm(q)


def build_xml(ds):
    n_static = ds.static_pos.shape[0]
    tgt_feats = ds.target_pos_body
    model_half = float(ds.rep_point_offset[0])  # 0.5 -> box centred at -offset

    static_geoms = "\n".join(
        f'<geom type="sphere" pos="{p[0]:.3f} {p[1]:.3f} {max(p[2], 0.0) + 0.03:.3f}" '
        f'size="0.04" rgba="0.95 0.95 0.95 0.9" contype="0" conaffinity="0"/>'
        for p in ds.static_pos
    )
    feat_geoms = []
    for i, p in enumerate(tgt_feats):
        if i == 0:
            feat_geoms.append(
                f'<geom type="sphere" pos="{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" '
                f'size="0.045" rgba="1 0.9 0.1 1" contype="0" conaffinity="0"/>'
            )
        else:
            feat_geoms.append(
                f'<geom type="sphere" pos="{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" '
                f'size="0.025" rgba="0.1 0.9 0.9 1" contype="0" conaffinity="0"/>'
            )
    feat_geoms = "\n".join(feat_geoms)

    extra_assets = ""
    if ds.meta.get("scene", "land") == "car":
        # downloaded Mazda RX-7 mesh (assets/models/mazda_rx7.obj); the target
        # body frame is anchored at the representative point
        from viltts.frontend.scene import _ensure_textures
        _ensure_textures()
        rep = ds.rep_point_offset.astype(float)
        pos = -rep
        target_gt_geoms = (
            f'<geom type="mesh" mesh="car_mesh" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
            f'material="car_mat" contype="0" conaffinity="0"/>')
        target_est_geoms = (
            f'<geom type="mesh" mesh="car_mesh" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
            f'material="car_est_mat" contype="0" conaffinity="0"/>')
        extra_assets = (
            '<texture name="car_tex" type="2d" file="data/_tex/box_tex.png"/>'
            '<material name="car_mat" texture="car_tex" texrepeat="1 1" reflectance="0.05"/>'
            '<material name="car_est_mat" texture="car_tex" texrepeat="1 1" rgba="0.95 0.30 0.10 0.35"/>'
            '<mesh name="car_mesh" file="assets/models/mazda_rx7.obj"/>')
    else:
        target_gt_geoms = (
            f'<geom name="box_gt" type="box" pos="{-model_half:.3f} {-model_half:.3f} {-model_half:.3f}" '
            f'size="0.5 0.5 0.5" rgba="0.10 0.45 0.85 0.95" contype="0" conaffinity="0"/>')
        target_est_geoms = (
            f'<geom name="box_est" type="box" pos="{-model_half:.3f} {-model_half:.3f} {-model_half:.3f}" '
            f'size="0.55 0.55 0.55" rgba="0.90 0.25 0.10 0.28" contype="0" conaffinity="0"/>')

    xml = f"""
<mujoco model="viltts_scene">
  <compiler angle="degree"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <map znear="0.05"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.82 0.82 0.82" rgb2="0.67 0.67 0.67"/>
    <material name="gridmat" texture="grid" texrepeat="12 12" reflectance="0.05"/>
    {extra_assets}
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="0.3 0.2 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="30 30 0.1" material="gridmat" contype="0" conaffinity="0"/>
    {static_geoms}
    <body name="target" mocap="true" pos="0 0 1.5" quat="1 0 0 0">
      {target_gt_geoms}
      {feat_geoms}
    </body>
    <body name="target_est" mocap="true" pos="0 0 1.5" quat="1 0 0 0">
      {target_est_geoms}
    </body>
    <body name="robot" mocap="true" pos="0 0 4" quat="1 0 0 0">
      <geom name="robot_gt" type="sphere" size="0.16" rgba="0.0 0.62 0.45 1"
            contype="0" conaffinity="0"/>
      <camera name="robocam" pos="0 0 0" quat="0 1 0 0" fovy="60"/>
    </body>
    <body name="robot_est" mocap="true" pos="0 0 4" quat="1 0 0 0">
      <geom name="robot_est_geom" type="sphere" size="0.11" rgba="0.8 0.47 0.65 1"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
    return xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_S.npz")
    ap.add_argument("--est", default="results/est_seed0.npz")
    ap.add_argument("--out", default="results/video/viltts_sim.mp4")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=300)
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    ds = Dataset.load(args.data)
    e = np.load(args.est)
    t_frames = ds.frame_t.astype(float)
    gt_pI = ds.frame_p_I.astype(float)
    gt_pT = ds.frame_p_T.astype(float)
    gt_qT = ds.frame_q_TG.astype(float)
    gt_qI = ds.frame_q_IG.astype(float)
    gt_center = ds.frame_tgt_center.astype(float)
    est_pI = e["est_pI"].astype(float)
    est_pT = e["est_pT"].astype(float)
    est_qT = e["est_qT"].astype(float)
    rel_err = e["rel_err"] if "rel_err" in e else np.linalg.norm((est_pT - est_pI) - (gt_pT - gt_pI), axis=1)

    # visual alignment: rigid transform from estimator world -> GT world
    R, t = kabsch(est_pI, gt_pI)
    est_pI_a = (R @ est_pI.T).T + t
    est_pT_a = (R @ est_pT.T).T + t
    q_align = Rot_2_quat(R.T).copy()  # C(q_align) = R^T (gt world -> est world)
    # q_TG maps G->T; need C_new = C(q_est) R^T -> q_new = q_est (x) q_align
    from viltts.lie import quat_multiply
    est_qT_a = np.array([quat_multiply(q, q_align) for q in est_qT])

    m = mujoco.MjModel.from_xml_string(build_xml(ds))
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, 480, 640)

    tid = m.body("target").mocapid[0]
    teid = m.body("target_est").mocapid[0]
    rid = m.body("robot").mocapid[0]
    reid = m.body("robot_est").mocapid[0]

    n_frames = min(len(t_frames), args.max_frames)
    frame_idx = np.linspace(0, len(t_frames) - 1, n_frames).round().astype(int)

    # --- matplotlib layout ---
    fig = plt.figure(figsize=(11.5, 4.8))
    ax_img = fig.add_axes([0.0, 0.02, 0.60, 0.94])
    ax_img.axis("off")
    ax_top = fig.add_axes([0.65, 0.13, 0.33, 0.78])
    ax_top.plot(gt_pI[:, 0], gt_pI[:, 1], color=C_BLUE, lw=1.4, label="robot GT")
    ax_top.plot(est_pI_a[:, 0], est_pI_a[:, 1], color=C_SKY, lw=1.4, ls="--", label="robot est")
    ax_top.plot(gt_pT[:, 0], gt_pT[:, 1], color=C_GREEN, lw=1.4, label="target GT")
    ax_top.plot(est_pT_a[:, 0], est_pT_a[:, 1], color=C_VERM, lw=1.4, ls="--", label="target est")
    (mk_rg,) = ax_top.plot([], [], "o", color=C_BLUE, ms=7)
    (mk_re,) = ax_top.plot([], [], "o", color=C_SKY, ms=7, mec="k", mew=0.5)
    (mk_tg,) = ax_top.plot([], [], "s", color=C_GREEN, ms=8)
    (mk_te,) = ax_top.plot([], [], "s", color=C_VERM, ms=8, mec="k", mew=0.5)
    ax_top.set_aspect("equal")
    ax_top.set_xlabel("x [m]"); ax_top.set_ylabel("y [m]")
    ax_top.set_title("Top-down view")
    ax_top.legend(loc="upper right", fontsize=7)
    txt = ax_img.text(0.02, 0.02, "", transform=ax_img.transAxes, fontsize=10,
                      color="white", ha="left", va="bottom",
                      bbox=dict(facecolor="black", alpha=0.45, edgecolor="none"))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=3000)
    writer.setup(fig, args.out, dpi=100)

    for fi, k in enumerate(frame_idx):
        t = t_frames[k]
        # --- set mocap poses ---
        d.mocap_pos[tid] = gt_pT[k]
        d.mocap_quat[tid] = mj_quat(gt_qT[k])
        d.mocap_pos[teid] = est_pT_a[k]
        d.mocap_quat[teid] = mj_quat(est_qT_a[k])
        d.mocap_pos[rid] = gt_pI[k]
        d.mocap_quat[rid] = mj_quat(gt_qI[k])
        d.mocap_pos[reid] = est_pI_a[k]
        d.mocap_quat[reid] = mj_quat(gt_qI[k])
        mujoco.mj_forward(m, d)

        # --- orbiting camera ---
        look = 0.5 * (gt_center[k] + gt_pI[k] * 0.35 + gt_center[k] * 0.65)
        cam.lookat[:] = look
        cam.distance = 8.5
        cam.azimuth = 40.0 + 360.0 * (fi / max(n_frames, 1)) * 1.5
        cam.elevation = -22.0
        renderer.update_scene(d, camera=cam)
        img = renderer.render()
        ax_img.clear()
        ax_img.imshow(img)
        ax_img.axis("off")
        ax_img.set_title("MuJoCo scene", fontsize=10)
        ax_img.text(0.015, 0.02,
                    f"t = {t:5.2f} s   rel. pos. err = {rel_err[k]:.3f} m",
                    transform=ax_img.transAxes, fontsize=9.5, color="white",
                    bbox=dict(facecolor="black", alpha=0.45, edgecolor="none"))

        mk_rg.set_data([gt_pI[k, 0]], [gt_pI[k, 1]])
        mk_re.set_data([est_pI_a[k, 0]], [est_pI_a[k, 1]])
        mk_tg.set_data([gt_pT[k, 0]], [gt_pT[k, 1]])
        mk_te.set_data([est_pT_a[k, 0]], [est_pT_a[k, 1]])
        writer.grab_frame()

        if fi == n_frames // 3:
            renderer.update_scene(d, camera="robocam")
            from PIL import Image
            stem = os.path.splitext(os.path.basename(args.out))[0]
            sfx = "" if stem == "viltts_sim" else "_" + stem
            Image.fromarray(renderer.render()).save(f"results/figures/camera_view_mujoco{sfx}.png")
            # also save the full composed frame as a sample
            fig.savefig(f"results/figures/video_sample_frame{sfx}.png")

    writer.finish()
    renderer.close()
    plt.close(fig)
    print("saved", args.out)


if __name__ == "__main__":
    main()
