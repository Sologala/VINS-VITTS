"""Configuration for the VILTT simulation and estimator."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class IMUConfig:
    rate: float = 200.0  # Hz
    # ADIS16448-inspired discrete noise sigmas (per-sample, at `rate` Hz).
    # Datasheet noise densities: gyro ~8e-5 rad/s/sqrt(Hz), accel ~2e-3 m/s^2/sqrt(Hz);
    # discrete per-sample sigma at 200 Hz = density / sqrt(dt).
    gyro_noise: float = 1.13e-3  # rad/s
    accel_noise: float = 2.8e-2  # m/s^2
    gyro_bias: np.ndarray = field(default_factory=lambda: np.array([0.01, -0.008, 0.012]))
    accel_bias: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.03, -0.04]))
    gyro_rw: float = 1e-4  # rad/s / sqrt(s) bias random walk
    accel_rw: float = 1e-3  # m/s^2 / sqrt(s) bias random walk


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    hfov_deg: float = 60.0
    rate: float = 20.0  # Hz
    pixel_noise: float = 1.0  # px (sigma)
    baseline: float = 0.10  # m, stereo baseline


@dataclass
class TrajectoryConfig:
    duration: float = 30.0  # s
    # tracking robot (orbit)
    robot_orbit_radius: float = 7.0
    robot_orbit_rate: float = 0.25  # rad/s
    robot_height: float = 4.0
    robot_height_amp: float = 1.0
    robot_height_rate: float = 0.1
    # target (1m box), moves on a circle + rotation
    # target_mode: "3d" (UAV-like, 3D position + full attitude) or
    #              "planar" (Turtlebot-like, fixed height + yaw only)
    target_mode: str = "3d"
    target_circle_radius: float = 2.0
    target_circle_rate: float = 0.5
    target_height: float = 1.5
    target_height_amp: float = 0.5
    target_height_rate: float = 0.3
    target_yaw_rate: float = 0.4  # rad/s
    # box center height in planar mode (box rests on the ground)
    target_planar_height: float = 0.5
    # target path shape: "circle" (default orbit) or "figure8" (Gerono lemniscate:
    # x = a sin(w t), y = b sin(w t) cos(w t); planar yaw follows the heading)
    target_path: str = "circle"
    figure8_a: float = 6.0
    figure8_b: float = 5.0
    figure8_rate: float = 0.25  # rad/s (period 2*pi/rate = 25.1 s)
    # S-shaped path ("scurve"): x = v (t - T/2), y = A sin(w (t - T/2))
    scurve_speed: float = 1.2  # along-track speed (m/s)
    scurve_amp: float = 5.5  # lateral amplitude (m)
    scurve_omega: float = 0.20943951  # 2*pi/30 s -> one full S over 30 s
    # robot (UAV) motion: "orbit" (default) or "follow" (trails behind the
    # target along its heading, camera still looking at the target center)
    robot_mode: str = "orbit"
    follow_distance: float = 6.0  # m behind the target (horizontal)
    follow_height: float = 3.0  # UAV height above ground (m)


@dataclass
class FeatureConfig:
    n_static: int = 120
    # static features scattered on ground plane z=0 over [-s, s]^2
    static_spread: float = 15.0
    # target features on the 1m box surface (grid per face)
    box_size: float = 1.0
    features_per_face: int = 5  # -> 30 target features total
    # representative point: corner offset in the box-center frame
    rep_point_offset: np.ndarray = field(
        default_factory=lambda: np.array([0.5, 0.5, 0.5])
    )


@dataclass
class Config:
    imu: IMUConfig = field(default_factory=IMUConfig)
    cam: CameraConfig = field(default_factory=CameraConfig)
    traj: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    feat: FeatureConfig = field(default_factory=FeatureConfig)
    seed: int = 0
    scene: str = "land"

    @property
    def gravity(self) -> np.ndarray:
        # World frame is z-up; the estimator's "gravity" constant is -g_phys.
        return np.array([0.0, 0.0, 9.81])

    def asdict(self):
        return asdict(self)
