"""Scene presets: "land" (default, 1 m box on ground + 5 pillars) and "boat"
(4 m boat on water, camera platform at >20 m range)."""
from __future__ import annotations

from viltts.config import Config


def apply_scene(cfg: Config, scene: str) -> Config:
    cfg.scene = scene
    if scene == "land":
        return cfg
    if scene == "boat":
        from viltts.sim.boat_layout import REP_OFFSET

        t = cfg.traj
        t.target_mode = "planar"
        t.robot_orbit_radius = 25.5   # camera platform orbit radius (m)
        t.robot_orbit_rate = 0.12     # rad/s -> 2.9 m/s
        t.robot_height = 8.0
        t.robot_height_amp = 0.5
        t.robot_height_rate = 0.1
        t.target_circle_radius = 3.0  # boat circle radius (m)
        t.target_circle_rate = 0.4    # rad/s -> 1.2 m/s
        t.target_planar_height = 0.0  # target center = waterline
        t.target_yaw_rate = 0.3
        cfg.feat.rep_point_offset = REP_OFFSET.copy()
        return cfg
    if scene == "car":
        # car scenario: 4.4 m car driving a large S-shaped curve on the ground,
        # camera platform following 6 m behind along the heading
        from viltts.sim.car_layout import REP_OFFSET

        cfg.scene = "car"
        t = cfg.traj
        t.target_mode = "planar"
        t.target_path = "scurve"
        t.scurve_speed = 1.2
        t.scurve_amp = 5.5
        t.scurve_omega = 0.20943951   # one full S over 30 s
        t.target_planar_height = 0.75  # target center height (car on ground)
        t.robot_mode = "follow"
        t.follow_distance = 6.0
        t.follow_height = 3.0
        cfg.feat.rep_point_offset = REP_OFFSET.copy()
        return cfg
    if scene == "follow8":
        # land scene (box + pillars) with a figure-8 target path (Gerono
        # lemniscate, yaw follows the heading) and the camera platform (UAV)
        # following behind the target along its heading direction
        cfg.scene = "land"
        t = cfg.traj
        t.target_mode = "planar"
        t.target_path = "figure8"
        t.figure8_a = 6.0
        t.figure8_b = 5.0
        t.figure8_rate = 0.25
        t.target_planar_height = 0.5
        t.robot_mode = "follow"
        t.follow_distance = 6.0
        t.follow_height = 3.0
        return cfg
    raise ValueError(f"unknown scene {scene!r}")
