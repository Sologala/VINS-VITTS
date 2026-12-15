"""Run the VILTT estimator on a dataset and print RMSE metrics."""
import argparse
import numpy as np

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.est.vio import VILTT
from viltts.est.motion_models import Model2
from viltts.lie import quat_2_Rot, quat_multiply, quat_inv, quat_error, Rot_2_quat


def umeyama(P, Q):
    """SE(3) alignment: return R, t, s such that R s P + t ~ Q."""
    P = np.asarray(P, dtype=float).T
    Q = np.asarray(Q, dtype=float).T
    p_mean = P.mean(axis=1, keepdims=True)
    q_mean = Q.mean(axis=1, keepdims=True)
    X = P - p_mean
    Y = Q - q_mean
    S = X @ Y.T
    U, _, Vt = np.linalg.svd(S)
    d = np.ones(3)
    if np.linalg.det(U @ Vt) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    var_x = (X**2).sum()
    s = np.trace(np.diag(d) @ (U.T @ S @ Vt.T)) / var_x if var_x > 0 else 1.0
    t = (q_mean - s * R @ p_mean).reshape(3)
    return R, t, s


def compute_metrics(ds, rec):
    n = len(rec["t"])
    gt_pI = ds.frame_p_I.astype(float)
    gt_pT = ds.frame_p_T.astype(float)
    est_pI = rec["imu_p"]
    est_pT = rec["tgt_p"]

    # relative position (target - IMU)
    rel_gt = gt_pT - gt_pI
    rel_est = est_pT - est_pI
    rel_err = np.linalg.norm(rel_est - rel_gt, axis=1)
    rel_rmse = float(np.sqrt((rel_err**2).mean()))

    # absolute positions after SE(3) alignment (unobservable global pose/yaw)
    R, t, s = umeyama(est_pT, gt_pT)
    est_pT_a = (s * R @ est_pT.T + t[:, None]).T
    tgt_pos_err = np.linalg.norm(est_pT_a - gt_pT, axis=1)
    R2, t2, s2 = umeyama(est_pI, gt_pI)
    est_pI_a = (s2 * R2 @ est_pI.T + t2[:, None]).T
    imu_pos_err = np.linalg.norm(est_pI_a - gt_pI, axis=1)

    # orientation error (for Model 1/2 the initial target orientation is
    # unobservable -> compare relative orientation w.r.t. first frame)
    gt_qT = ds.frame_q_TG.astype(float)
    est_qT = rec["tgt_q"]
    gt_qI = ds.frame_q_IG.astype(float)
    est_qI = rec["imu_q"]

    def rel_orient_err(q_est, q_gt):
        out = np.zeros(n)
        for k in range(n):
            qe = quat_multiply(q_est[k], quat_inv(q_est[0]))
            qg = quat_multiply(q_gt[k], quat_inv(q_gt[0]))
            out[k] = np.degrees(np.linalg.norm(quat_error(qe, qg)))
        return out

    dth_tgt = rel_orient_err(est_qT, gt_qT)
    dth_imu = rel_orient_err(est_qI, gt_qI)

    return {
        "rel_err": rel_err,
        "tgt_pos_err": tgt_pos_err,
        "imu_pos_err": imu_pos_err,
        "rel_rmse": rel_rmse,
        "tgt_pos_rmse": float(np.sqrt((tgt_pos_err**2).mean())),
        "imu_pos_rmse": float(np.sqrt((imu_pos_err**2).mean())),
        "tgt_orient_curve": dth_tgt,
        "imu_orient_curve": dth_imu,
        "tgt_orient_rmse": float(np.sqrt((dth_tgt**2).mean())),
        "imu_orient_rmse": float(np.sqrt((dth_imu**2).mean())),
    }


def run_estimator(ds, seed=0, q_vel=None, q_omega=None, **kwargs):
    cfg = Config(seed=seed)
    if q_vel is None and q_omega is None:
        model = Model2()
    else:
        model = Model2(
            q_vel=0.01 if q_vel is None else q_vel,
            q_omega=0.001 if q_omega is None else q_omega,
        )
    est = VILTT(ds, cfg, model=model, seed=seed, **kwargs)
    return est.run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_S.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qvel", type=float, default=None)
    ap.add_argument("--qomega", type=float, default=None)
    ap.add_argument("--out", default=None,
                    help="npz path for error curves (default results/est_seed<seed>.npz)")
    args = ap.parse_args()

    ds = Dataset.load(args.data)
    rec = run_estimator(ds, seed=args.seed, q_vel=args.qvel, q_omega=args.qomega)
    m = compute_metrics(ds, rec)

    print(f"frames: {len(rec['t'])}, target features in state: {rec['n_target_feats']}")
    print(f"relative position RMSE:   {m['rel_rmse']:.4f} m")
    print(f"target position RMSE:     {m['tgt_pos_rmse']:.4f} m  (SE3-aligned)")
    print(f"IMU position RMSE:        {m['imu_pos_rmse']:.4f} m  (SE3-aligned)")
    print(f"target orientation RMSE:  {m['tgt_orient_rmse']:.3f} deg (relative)")
    print(f"IMU orientation RMSE:     {m['imu_orient_rmse']:.3f} deg (relative)")

    np.savez(
        args.out or "results/est_seed%d.npz" % args.seed,
        t=rec["t"], est_pI=rec["imu_p"], est_pT=rec["tgt_p"],
        est_qI=rec["imu_q"], est_qT=rec["tgt_q"],
        rel_err=m["rel_err"], tgt_pos_err=m["tgt_pos_err"],
        imu_pos_err=m["imu_pos_err"],
        tgt_orient_curve=m["tgt_orient_curve"],
        imu_orient_curve=m["imu_orient_curve"],
    )


if __name__ == "__main__":
    main()
