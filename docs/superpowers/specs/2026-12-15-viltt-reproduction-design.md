# VILTT 复现（MuJoCo 仿真 + Python 估计器）设计

日期：2026-12-15
目标：复现 Eckenhoff et al., *Tightly-Coupled Visual-Inertial Localization and 3-D Rigid-Body Target Tracking*, RA-L 2019。

## 已锁定的决策

1. **估计器**：Python 从零实现（MSCKF + VILTT 目标跟踪）。
2. **仿真器**：MuJoCo。
3. **数据**：合成特征投影（3D 特征点 → 立体相机 bearing + 1px 噪声 + 遮挡判断），不做真渲染/检测。
4. **范围**：最小闭环 —— Model 2（局部常速度）、单场景（3D 目标）、单次运行、立体相机、baseline MSCKF（无 OC-EKF）。

## 架构（数据集先行）

- `sim/`：MuJoCo 环境 → 生成自包含 npz 数据集（IMU + 立体特征观测 + 真值位姿）。
- `est/`：离线 VILTT 估计器，消费数据集，输出估计轨迹。
- `eval/`：RMSE（绝对/相对位置 + 位姿，朝向用相对/对齐处理）+ 轨迹图。
- `config/`：YAML 配置（传感器噪声、特征数、运动模型、种子）。

## 仿真环境（sim/）

- 跟踪平台：脚本化 3D 轨迹（模拟 Firefly 无人机）；IMU 由解析运动微分 + 偏置 + ADIS16448 噪声生成。
- 目标：1m 立方体刚体，脚本化 3D 运动；表面特征点 + 静态特征点散布工作区。
- 立体相机：标定内参 + 左右外参；特征投影 + 1px 噪声 + 遮挡（投影射线与目标盒相交判断）。
- 真值：从 MuJoCo 取机器人 IMU 位姿 + 目标 6DOF 位姿。

## 估计器（est/）

- 状态：IMU 状态（JPL 四元数 + v + p + 偏置）+ 滑动窗口克隆 + 目标代表点 6DOF + 目标局部 v/ω + ~14 目标特征点。
- 传播：IMU 误差状态 EKF 传播（论文 eq 3-4）。
- 静态特征 MSCKF 更新：逆深度参数化 + 三角化 + 零空间投影（左零空间 Q2）。
- 目标跟踪：代表点测量直接进 EKF；目标特征点几何约束初始化（eq 16-17）+ 局部 BA + MSCKF 边缘化（阶段二）。
- 运动模型：先 Model 2（局部常速度），Model 1/3 留接口。

## 评估（eval/）

- 指标：目标相对位置 RMSE + 目标 6DOF 位姿 RMSE + 机器人位姿 RMSE。
- 输出：轨迹叠图、误差曲线。

## Scope 裁剪

无蒙特卡洛（数据集带种子、结构预留）、无 OC-EKF、无真渲染、无目标特征 MSCKF 边缘化（阶段二）。

## 成功标准

估计器在 MuJoCo 数据集端到端跑通，输出轨迹叠图 + RMSE，展示代表点被遮挡时仍能跟踪目标。
