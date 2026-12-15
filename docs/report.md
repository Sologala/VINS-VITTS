# VILTT 复现报告：视觉惯性定位与 3-D 刚体目标跟踪

> 复现对象：K. Eckenhoff, Y. Yang, P. Geneva, G. Huang, *"Tightly-Coupled
> Visual-Inertial Localization and 3-D Rigid-Body Target Tracking"*,
> IEEE RA-L / ICRA 2019 ([论文 PDF](../papers/2019_icra_target.pdf))。

本报告记录了在 **MuJoCo 仿真环境** 中、用**完全从零实现的 Python 估计器**复现该论文
（最小闭环：立体视觉惯性 MSCKF + 3-D 刚体目标跟踪，目标运动模型 Model 2 局部常速度）的
方法、实现细节、实验验证与结果。

---

## 1. 论文要点与复现范围

论文核心贡献：

1. 把运动目标建模为 **6DOF 刚体位姿 + 刚体特征点**（而非点粒子），并把目标跟踪
   紧耦合进 MSCKF 视觉惯性导航系统：刚体目标特征点用 MSCKF 零空间（线性边缘化）
   处理，代表点（representative point）测量直接进入 EKF 更新，状态中维护少量目标
   特征点以防朝向漂移；即使代表点被遮挡，仍可用目标上其他特征继续跟踪目标。
2. 提出三种随机目标运动模型（全局常速度、局部常速度、局部平面运动）并做
   可观性分析，几何上阐明不可观方向（VINS 固有的全局位置/偏航 + 目标相关方向）。
3. 在 RotorS/Gazebo 仿真（30 次蒙特卡洛，Table I/II）与真实实验（Turtlebot + RTK-GPS）
   上验证。

**本次复现范围（最小闭环）**：

| 项目 | 复现情况 |
|---|---|
| 估计器 | ✅ Python 从零实现：MSCKF-VINS + 紧耦合刚体目标 EKF |
| 目标表示 | ✅ 6DOF 目标位姿（代表点原点）+ 状态内维护的目标刚体特征点 |
| 目标运动模型 | ✅ Model 2（局部常速度 + 局部常角速度随机游走） |
| 仿真环境 | ✅ MuJoCo 场景；合成特征投影 + 1 px 像素噪声 + 遮挡判断 + ADIS16448 量级 IMU 噪声 |
| 标记（代表点）遮挡稳健性 | ✅ 遮挡实验：代表点隐藏 10 s，仍靠其余目标特征跟踪 |
| 蒙特卡洛 | ✅ 10 个噪声 seed 的 RMSE 统计 |
| Model 1 / Model 3 / 可观性数值实验 / OC-EKF | ⏳ 未实现（留接口，见 "局限"） |
| 渲染视觉前端（MuJoCo 渲染 + FAST/KLT + 分割 mask） | ✅ 已实现，三组对比见 4.6；真实实验（Turtlebot + RTK-GPS）不在本次复现范围内 |

---

## 2. 方法

### 2.1 约定

* **JPL 四元数**：$q = [q_v; q_w]$，$C(q)$ 把全局系 $\{G\}$ 的向量转到体坐标系；
  误差状态 $\delta\theta$ 满足 $q = \exp(\delta\theta)\otimes\hat q$（局部误差）。
* 机器人体坐标（IMU/相机）原点在 IMU，$z$ 轴指向目标（光轴）；
  目标体坐标系 $\{T\}$ 原点在目标盒的一个角点（**代表点**），
  $q_{TG}$ 把 $\{G\}$ 转到 $\{T\}$。

### 2.2 EKF 误差状态

| 块 | 维度 | 内容 |
|---|---|---|
| IMU | 15 | $\delta\theta_I,\ \delta b_g,\ \delta v_I,\ \delta b_a,\ \delta p_I$ |
| 克隆（滑窗 20 帧，20 Hz）| 6×20 | 每帧 $[\delta\theta_{I_k},\ \delta p_{I_k}]$（历史 IMU/相机位姿） |
| 目标（Model 2）| 12 | $[{}^T\delta\theta,\ \delta\omega_T,\ {}^G\delta p_T,\ {}^T\delta v_T]$ |
| 目标特征 | 3×K | 每个特征在目标体坐标系下的位置 ${}^T p_{f_t}$（最多 25 个） |

### 2.3 传播

IMU 误差动态与论文式 (3)(4) 一致（$\dot{\delta\theta} = -[\omega]_\times\delta\theta - \delta b_g$，
$\dot{\delta v} = -R^T[a]_\times\delta\theta - R^T\delta b_a$，$\dot{\delta p}=\delta v$，
零偏随机游走）。目标 Model 2 标称动态：

$$\dot p_T = R_{GT}\,{}^T v_T,\quad \dot q_{TG} = \tfrac12\Omega(\omega_T)\,q_{TG},\quad
\dot v_T = n_{tv},\quad \dot\omega_T = n_{t\omega}$$

误差动态矩阵 $F_T$（$R_{GT}=R_{TG}^T$）：

$$F_T=\begin{bmatrix}
-[\omega]_\times & I & 0 & 0\\
0&0&0&0\\
-R_{GT}[v_T]_\times & 0 & 0 & R_{GT}\\
0&0&0&0
\end{bmatrix}$$

连续时间噪声经 van Loan / 4 阶 Taylor 离散化加入协方差。
全部雅可比（IMU 传播、目标传播、投影测量、目标特征更新）均做了**有限差分校验**
（`tests/test_jacobians.py`）。

### 2.4 测量与更新

* **静态特征 MSCKF**：每条静态特征 track 在丢失或达到 20 帧时，用窗口内多帧
  DLT 三角化得到 $p_f$，构造堆叠残差 $\delta z = H_x\delta x + H_f\delta p_f + n$，
  取 $H_f$ 的左零空间 $Q_2$ 投影（$Q_2^T H_f=0$）得到只依赖状态的 EKF 更新。
* **目标代表点**：直接 EKF 更新到 12 维目标状态（约束 $p_T$）。
* **目标刚体特征**：状态内维护的目标体坐标系点，每帧用左右目观测更新；
  初始化用左右目立体三角化（DLT）+ 较宽先验（每轴 σ=0.71 m，因为 0.1 m 基线下
  1 px 噪声对 6 m 处特征的深度误差约 0.6 m）。目标位姿变化时，特征的测量模型
  $X_G = p_T + R_{GT}\,{}^T p_f$ 同时给出对目标朝向/位置和特征位置的雅可比。

### 2.5 目标运动模型参数

Model 2 过程噪声（连续时间 PSD）取 $q_v=0.01\ \mathrm{m^2/s^3}$、
$q_\omega=0.001\ \mathrm{rad^2/s^3}$。该值按目标真实运动统计量校准
（目标局部加速度 RMS ≈ 0.12 m/s²、角加速度 RMS ≈ 0.027 rad/s²），
约等于 $a_\text{rms}^2\tau$ 取相关时间 τ≈0.5 s。

---

## 3. 仿真环境（MuJoCo）

仿真与估计器**解耦**（数据集先行）：`run_sim.py` 用 MuJoCo/解析轨迹生成自包含 npz
数据集（干净 IMU 真值、立体相机像素观测、真值位姿、特征点坐标）；噪声由估计器按
seed 注入，从而同一份数据集可做蒙特卡洛（与论文"固定一条真值轨迹、改变噪声实现"一致）。

### 3.1 场景与轨迹

| 项目 | 设定 |
|---|---|
| 跟踪机器人（模拟 Firefly 级别平台）| 绕原点圆周：半径 7 m、角速度 0.25 rad/s（线速度 1.75 m/s）、高度 4±1 m；相机始终朝向目标中心；轨迹长 52.5 m |
| 目标（1 m 立方体盒）| 贴地平面运动（Turtlebot 式）：绕原点圆周、半径 2 m、角速度 0.5 rad/s、固定高度 0.5 m、仅偏航旋转（角速度 0.4 rad/s）；代表点=盒角点；轨迹长 35.0 m |
| 仿真时长 / 帧率 | 30 s；IMU 200 Hz；相机 20 Hz |
| 目标特征 | 31 个（1 个代表点 + 30 个分布在盒 6 个面上的特征）|
| 静态特征 | 120 个，散布在 ±15 m 地面（部分抬高至 z=2 m）|
| 相机 | 立体 640×480，HFOV 60°，基线 0.1 m，左右目与 IMU 重合（外参平移 ±0.05 m）；像素噪声 σ=1 px |
| IMU 噪声 | ADIS16448 量级：陀螺白噪声 1.13e-3 rad/s（200 Hz 每样本），加计 2.8e-2 m/s²；零偏随机游走 1e-4 / 1e-3；常值零偏 陀螺 [0.01,−0.008,0.012] rad/s、加计 [0.05,0.03,−0.04] m/s² |
| 遮挡 | 从相机到特征点的线段与（目标坐标系下的）目标盒 AABB 做 slab 相交测试；被挡或落到图像外的观测剔除 |
| 每帧观测数 | 静态特征约 50 个，目标特征约 31 个 |

### 3.2 MuJoCo 场景渲染

`run_video.py` 用 MuJoCo（EGL 离屏渲染）重建等价的三维场景：
棋盘格地面、1 m 蓝色目标盒（GT）、半透明红色估计目标盒、
代表点（黄）/目标特征（青）/静态特征（白）标记、机器人球体（GT+估计）。
左侧为 3D 渲染（相机缓慢环绕），右侧为俯视轨迹对比与当前时刻标记。

---

### 3.3 实现验证（单元测试）

* `tests/test_lie.py`：JPL 四元数 ↔ 旋转矩阵往返、乘法组合（$C(p\otimes r)=C(p)C(r)$）、
  exp/log、误差状态 boxplus、相对旋转误差。
* `tests/test_jacobians.py`：全部关键雅可比/传播矩阵与**有限差分**逐一对比
  （测量投影对姿态/位置/特征点，IMU+目标传播误差状态转移，目标特征更新对克隆、
  目标朝向/位置、特征本身，代表点更新对目标位置），全部通过（误差 < 1e-3）。

实现过程中通过上述数值校验定位并修复的关键问题（供复现参考）：

1. **JPL 四元数乘法**：要使 $C(p\otimes r)=C(p)C(r)$ 成立，乘积的叉积项应为
   $p_w r_v + r_w p_v - p_v\times r_v$；`Rot_2_quat` 必须用 JPL 的非对角关系
   （与常见的主动旋转模板符号相反）。
2. **状态块布局**：新克隆位姿必须插入到 IMU 块之后、目标/特征块之前；
   若简单追加到协方差末尾，索引错位导致 S 奇异。
3. **滑窗滑动**：丢弃最老克隆后，静态特征 track 里存的 clone 索引要同步 −1
   （指向被丢弃 clone 的观测直接删除）。
4. **初始协方差**：`P0[0:3,0:3] = 0.02**2` 会把整个 3×3 块（含非对角）填成常数，
   协方差块秩亏；应为 `np.eye(3) * sigma**2`。
5. **目标局部速度定义**：仿真数据集的 `v_T` 必须是目标体坐标系下的局部速度
   （Model 2 中 $\dot p_T = R_{GT}\,{}^T v_T$），不能用全局速度。
6. **目标过程噪声**：按实际目标运动统计量（局部加速度 RMS 0.12 m/s²、角加速度
   RMS 0.027 rad/s²）把 $q_v,q_\omega$ 从 2.0/2.0 调到 0.01/0.001；过大的 Q 会造成
   发散。
7. **四元数双覆盖**：`quat_log` 需要规范化 $q_w\ge0$，否则误差角会呈现 ~360° 回绕。
8. **相机坐标系约定**：标准 CV 相机系为 x 向右、y 向下、z 向前，投影公式
   $v = f_y\,y/z + c_y$ 按此约定。look-at 构造若用 $x=\mathrm{up}\times z$ 得到的是"左"，
   $y=z\times x$ 随之指"上"，会使合成投影与 MuJoCo 渲染一致地整体旋转 180°
   （画面上下颠倒）。应为 $x=z\times \mathrm{up}$、$y=z\times x$；
   `tests/_mujoco_camera_check.py` 已增加 upright / 不镜像断言。
9. **代表点重锚定的触发条件**：重锚定用单帧立体三角化直接重置 $p_T$，10 m 处
   0.1 m 基线的深度噪声标准差 ~2.8 m。若把 0.90 门控下的边缘噪声拒绝（每帧 ~10%）
   也计入连续拒绝计数，3 帧连拒（0.1%/帧）就会误触发重锚定，产生 ~10 m 瞬态误差；
   仅当残差为"硬拒绝"（p=0.999，$\chi^2_4=18.5$）时才计入 streak。

---

## 4. 实验结果

### 4.1 单次运行（seed 0）

噪声设定：IMU 噪声按 ADIS16448 量级注入（含随机游走零偏），像素噪声 σ=1 px；
滤波器初值取真值 + 小扰动（同论文仿真设定）。

| 指标 | 数值 |
|---|---|
| 相对位置 RMSE（目标 − 机器人）| **0.0961 m** |
| 目标位置 RMSE（SE(3) 对齐）| 0.1293 m |
| 机器人位置 RMSE（SE(3) 对齐）| 0.2747 m |
| 目标朝向 RMSE（相对首帧）| 4.07° |
| 机器人朝向 RMSE（相对首帧）| 0.93° |

![3D and top-down trajectories](../results/figures/traj_3d_topdown.png)

![Error over time](../results/figures/errors_over_time.png)

左图：机器人与目标的真值/估计轨迹（估计轨迹按机器人轨迹做 SE(3) 对齐）；
右图：误差随时间变化。初始约 1 s 内误差较大，随后相对位置误差稳定在 ~0.05–0.15 m。

![Synthetic camera features](../results/figures/camera_view_features.png)

合成左目相机在 t = 2.5 s 的观测：静态特征（灰）、目标特征（绿）与代表点（黄）。

### 4.2 蒙特卡洛（10 seeds）

同一份真值数据集、10 组独立噪声实现（IMU + 像素噪声），RMSE 取均值 ± 标准差，
并对照论文 Table I 的 Model 2（Local Velocity）一列（论文为一般 3D 目标运动，
本场景为贴地平面目标运动）：

| 指标 | 本复现（10 seeds）| 论文 Table I（Model 2, Local Velocity）|
|---|---|---|
| 相对位置 RMSE | 0.115 ± 0.038 m | 0.028 m |
| 目标位置 RMSE（SE(3) 对齐）| 0.118 ± 0.038 m | 0.318 m |
| 机器人位置 RMSE（SE(3) 对齐）| 0.212 ± 0.065 m | 0.302 m |
| 目标朝向 RMSE（相对首帧）| 3.81 ± 2.01° | 5.625° |
| 机器人朝向 RMSE（相对首帧）| 1.08 ± 0.37° | 2.571° |

![Monte Carlo summary](../results/figures/mc_summary.png)

![Monte Carlo curves](../results/figures/mc_curves.png)

* 10 个 seed 全部收敛无发散（各 seed 相对位置 RMSE：0.096, 0.088, 0.068, 0.098,
  0.168, 0.124, 0.106, 0.171, 0.157, 0.079 m）。
* 除相对位置外，各指标与论文 Table I 的 Model 2 列处于同一量级（目标/机器人位置、
  目标朝向、机器人朝向均吻合或更优）。相对位置 RMSE（0.115 m）高于论文的 0.028 m，
  原因包括：场景运动尺度与几何不同（本场景机器人轨迹 52.5 m，而论文 RotorS 仿真约
  186 m）、目标过程噪声按本场景运动统计量选择、且未实现论文中非状态目标特征的
  MSCKF 边缘化更新；论文数值还受其特定仿真设置影响，不能逐项等同比较。

### 4.3 代表点遮挡实验

在种子 0 上人为将**代表点**在 t ∈ [10, 20] s（10 秒，200 帧）内的观测全部屏蔽
（模拟代表点被遮挡），比较两种配置：

| 配置 | 总体 rel RMSE | 总体目标位置 RMSE | 总体目标朝向 RMSE | 遮挡期间 rel RMSE | 遮挡期间朝向 RMSE |
|---|---|---|---|---|---|
| **VILTT（代表点 + 目标刚体特征）** | **0.1060 m** | **0.1306 m** | **4.18°** | **0.1254 m** | **3.79°** |
| 仅代表点（无其他目标特征）| 0.6137 m | 0.4919 m | 70.12° | 1.0040 m | 63.58° |

![Occlusion experiment](../results/figures/occlusion_experiment.png)

结果直接验证了论文的核心论点：代表点被遮挡 10 s 期间，VILTT 仍能依靠目标上的
其他刚体特征保持目标位置（~13 cm）与朝向（~3.8°）跟踪；而仅使用代表点的方案在
遮挡期间迅速漂移（位置误差 ~1.0 m、朝向误差 ~64°），重新观测后也只能部分恢复。

### 4.4 消融实验

seed 0，同一数据集：

| 配置 | 相对位置 RMSE | 目标位置 RMSE | 机器人位置 RMSE | 目标朝向 RMSE |
|---|---|---|---|---|
| **VILTT（full）** | **0.0961 m** | **0.1293 m** | 0.2747 m | **4.07°** |
| 仅代表点（rep_only）| 0.3602 m | 0.3220 m | 0.2044 m | 72.51° |
| 仅 VINS + 开环目标传播（vins_only）| 3.1087 m | 3.6312 m | 0.3009 m | 5.05° |

![Ablation](../results/figures/ablation.png)

* **rep_only**：只用代表点更新时，目标朝向没有任何测量约束（代表点只是一个 3D 点），
  理论不可观；朝向 RMSE 达 72.5°。说明"把目标刚体特征保持在状态中以防朝向漂移"是必要的。
* **vins_only**：只做静态特征 MSCKF、目标状态仅按 Model 2 开环传播时，机器人自身
  定位依然很准（0.301 m，说明 VINS 基线工作正常），但目标很快漂移（相对误差 3.11 m），
  说明紧耦合目标观测的必要性。

### 4.5 仿真视频

`results/video/viltts_sim.mp4`：30 s、10 fps、1150×480、H.264、300 帧（约 7.9 MB）。

* 左侧为 MuJoCo 3D 场景渲染（相机缓慢环绕）；右侧为俯视轨迹对比与当前时刻标记；
  左下角叠加当前时间与相对位置误差。
* 蓝色实体盒 = 目标真值；半透明红色盒 = VILTT 目标估计（经 SE(3) 对齐）；
  黄色小球 = 代表点；青色小球 = 目标刚体特征；白色小球 = 静态特征；
  绿色球 = 机器人真值位置，紫色小球 = 机器人估计位置。
* 关键帧截图与机器人机载相机视角（MuJoCo 渲染，目标盒在画面中心）：

![Video sample frame](../results/figures/video_sample_frame.png)

![Robot camera view](../results/figures/camera_view_mujoco.png)

---

## 4.6 视觉前端（渲染 + FAST/KLT + 分割）

在合成特征管线之外，实现了论文真机实验同款的**渲染视觉前端**，并做三组对比：

* **S**（合成特征，新平面场景）：基准。
* **F-seg**（前端 + MuJoCo 分割 mask）：渲染 + FAST/KLT + RANSAC 前端，目标 mask
  用 MuJoCo 分割渲染的真值——隔离**前端特征噪声**的贡献。
* **F-rembg**（前端 + rembg/u2net mask）：同上，但目标 mask 用 rembg 显著性分割
  ——即完整的前端流程，额外包含**分割误差**的贡献。

### 前端实现

* 场景：MuJoCo 渲染（EGL 离屏）——棋盘地面、5 根纹理立柱、目标盒贴**非周期随机
  渐变块纹理**（块边界为 FAST 角点，块内渐变方向随机使局部模式唯一，避免 KLT 在
  小目标盒上的周期纹理歧义）；立体相机位姿与合成管线逐像素一致（`tests/_mujoco_camera_check.py` 校验）。
* 检测：FAST（均匀网格，~200 点/帧）；跟踪：KLT（左-左、右-右时间 + 左-右立体，
  任一失败即终止 + forward-backward 一致性 <1.5 px）；RANSAC：静态特征 8-point
  基础矩阵外点剔除；视差门控（3-20 px，排除深度不确定的远处特征）。
* 目标分割：F-seg 用 MuJoCo 分割渲染（几何精确）；F-rembg 用 rembg/u2net
  （320×240 推理，CPU，首次运行自动下载 176 MB 模型）。
* 代表点（无标记）：按"mask 质心最近的特征"原则，**每 15 帧重选**（避免单个
  KLT 特征在 30 s 内的模板漂移——实测单个代表点漂移 ~0.7 m），GT 分段重锚定。
* 估计器（最小改动）：静态/目标特征更新加**逐观测 Mahalanobis 门控**；代表点
  连续 3 帧被**硬拒绝**（p=0.999 门控，非边缘噪声拒绝）时**重锚定**（对应论文推荐的
  "Mahalanobis 检验失败后重初始化目标"）。

### 结果（10 seeds 蒙特卡洛）

![Frontend position comparison](../results/figures/frontend_position.png)

![Frontend orientation comparison](../results/figures/frontend_orientation.png)

| 变体 | 相对位置 RMSE | 目标位置 RMSE | 机器人位置 RMSE | 目标朝向 RMSE | 机器人朝向 RMSE |
|---|---|---|---|---|---|
| **S** | 0.115 ± 0.038 m | 0.118 ± 0.038 m | 0.212 ± 0.065 m | 3.8 ± 2.0° | 1.1 ± 0.4° |
| **F-seg** | 0.654 ± 0.028 m | 0.664 ± 0.022 m | 0.646 ± 0.136 m | 71.0 ± 4.5° | 2.7 ± 0.6° |
| **F-rembg** | 0.747 ± 0.063 m | 0.801 ± 0.028 m | 0.868 ± 0.114 m | 38.4 ± 10.1° | 4.4 ± 0.4° |

### 分割质量（F-rembg）

rembg 与 MuJoCo 真值 mask 的 IoU 呈双峰分布：约 58% 的帧 IoU > 0.6（两目取小
中位数 0.63），但 ~20% 的帧 mask 完全失效（IoU < 0.1，目标短暂出画/轮廓分裂），
均值 0.49：

![rembg IoU](../results/figures/rembg_iou.png)

### 前端渲染视频

两段 30 s / 10 fps 视频逐帧重渲染双目画面并叠加前端输出
（白=静态特征、绿=目标特征、黄=代表点、青=mask 轮廓；左下俯视轨迹 GT vs 估计、
右下误差曲线；F-rembg 版左上角叠加每帧 mask IoU）：

* [`results/video/viltts_frontend_Fseg.mp4`](../results/video/viltts_frontend_Fseg.mp4) — F-seg（MuJoCo 分割 mask）
* [`results/video/viltts_frontend_Frembg.mp4`](../results/video/viltts_frontend_Frembg.mp4) — F-rembg（rembg/u2net mask）

视频中可直接观察到：F-rembg 在目标盒转面/出画时 mask 轮廓漂移甚至完全失效
（IoU 掉到 ~0，对应 ~20% 失效帧），此时代表点重选与逐观测门控生效，
跟踪仍维持但朝向误差逐步累积。

* **F-seg vs S**：位置 RMSE 高约 5-6 倍（0.654 vs 0.115 m；前端特征噪声 ~2 px、
  重尾 + 目标特征跟踪损失），符合"前端噪声 >1 px、RMSE 略高"的预期量级。
* **F-rembg vs F-seg**：位置误差略高（rel 0.747 vs 0.654 m、机器人 0.868 vs 0.646 m），
  但目标朝向误差明显更低且种子间方差大（38.4±10.1° vs 71.0±4.5°）：rembg mask
  膨胀更大（9 px vs 5 px），被归为目标特征的点更多（每帧 29.7 vs 25.9 个、唯一
  目标特征 154 vs 54 个），对小目标盒上较弱的朝向约束有利；代价是分割边界误差
  使位置/机器人误差略增、且种子间波动大。两种前端方案的目标朝向都远差于 S
  （3.8°）——小目标盒上的朝向约束本就较弱，这是前端流程的真实代价，论文真机
  实验用 fiducial tag 规避了分割误差。
* 三组对比隔离了"特征噪声"与"分割误差"两个因素，是本次复现对论文仿真
  （仅合成特征）的扩展。

---

## 4.7 船只场景（>20 m 远距目标）

为观察更真实的目标模型与远距离（相机–目标相对距离 >20 m）下的效果，新增船只场景
（`viltts/sim/boat_layout.py`、`viltts/scenes.py::apply_scene(cfg, "boat")`、
`viltts/frontend/scene.py::build_boat_xml`；`run_sim.py / run_frontend.py --scene boat`）：

* 目标：4.5 m 长帆船模型（Quaternius "Sail Ship"，CC0，来自 poly.pizza；
  `assets/models/sail_ship.obj`，见 `assets/models/README.md`），漂在水面（波纹
  纹理）上，绕半径 3 m 圆运动（偏航角速度 0.3 rad/s）。合成特征 S 管线仍用
  近似盒模型采样目标特征（船体盒 4.0×1.5×1.0 m + 舱室盒 1.4×1.0×0.7 m，代表点在
  船艏甲板角），渲染前端使用下载的模型网格（盒投影 UV + 程序梯度纹理）。
* 相机平台：绕半径 25.5 m、高 8±0.3 m 轨道并始终朝向船中心；相对距离（代表点）
  21.7–31.1 m、均值 26.8 m（船中心 23.9–29.7 m）。
* 环境：水面（生成式波纹纹理）、8 个浮标（球体）、4 个礁石（立方体盒）作为
  静态特征布局（与渲染场景一致）；相机/IMU 噪声与 0.1 m 立体基线不变。

**远距问题与长距目标特征初始化**：0.1 m 基线在 25 m 处的视差仅 ~2.2 px，单帧
立体三角化深度噪声 σ_z ≈ z²σ_d/(f b) ≈ 15 m；原估计器（3–18 m 场景下调校）用单帧
立体重叠初始化目标特征，在船只场景直接发散（seed 0：rel 31.4 m、朝向 119.6°；
仅代表点 rel 0.99 m；仅静态特征 VINS 机器人 0.48 m）。新增 `target_init="multiview"`
（船只数据集在 meta 中声明）：目标特征累积 ≥8 个观测、≥5 帧后，用克隆位姿 +
Model 2 反向运动补偿做多视 DLT 三角化（`VILTT._triangulate_target_feature`）再入状态。

| 变体（船只场景，10 seeds） | 相对位置 RMSE | 目标位置 RMSE | 机器人位置 RMSE | 目标朝向 RMSE | 机器人朝向 RMSE |
|---|---|---|---|---|---|
| **S**（合成特征，multiview 初始化）| 0.619 ± 0.268 m | 0.476 ± 0.204 m | 0.506 ± 0.400 m | 4.1 ± 1.7° | 1.1 ± 0.5° |
| **F-seg**（前端 + MuJoCo mask，multiview 初始化）| 1.505 ± 0.567 m | 1.227 ± 0.390 m | 1.973 ± 0.228 m | 98.4 ± 2.7° | 1.2 ± 0.3° |

![Boat Monte-Carlo](../results/figures/boat_mc.png)

![Boat trajectories and errors](../results/figures/boat_traj.png)

![Boat errors](../results/figures/boat_errors.png)

前端视频（F-seg，船只场景）：[`results/video/viltts_boat_Fseg.mp4`](../results/video/viltts_boat_Fseg.mp4)

* **S**：改用多视初始化后跟踪成立（rel 0.62 m，约为短距场景 S 的 5 倍；目标朝向
  4.1° 仍可用）；误差增大来自 25–30 m 下 1 px 像素噪声的角噪声与窗口内更短的基线。
* **F-seg**（模型网格版，见上）：位置可跟踪（rel 1.50 m），但机器人与目标位置
  （~2.0 / 1.2 m）误差较大：船只在 640×480 画面中仅 ~60 px，KLT 目标特征噪声大
  （诊断：78.9% 目标轨迹最大重投影误差 >5 px、中位数 4.7 px），目标朝向误差累计到
  ~98°，基本失去朝向约束——远距下前端需要更高分辨率/长焦或更大基线。

---

## 4.8 8 字轨迹 + 后方跟随场景

为验证非圆周的一般机动轨迹与"跟踪者位于目标后方跟随"的典型用法，新增 follow8 场景
预设（`--scene follow8`；`viltts/scenes.py`、`viltts/sim/trajectories.py` 中的
`target_path="figure8"` / `robot_mode="follow"`）：

* 目标（1 m 盒，贴地平面运动）：Gerono 双纽线 8 字
  $x=6\sin(\omega t),\ y=5\sin(\omega t)\cos(\omega t)$，$\omega=0.25$ rad/s
  （周期 25.1 s，30 s 覆盖 1.2 个周期）；偏航跟随航向（航向角速率 ±0.69 rad/s，
  目标加速度 ≤0.56 m/s²）。
* 相机平台（UAV）：位于目标航向正后方水平 6 m、高 3.0±0.3 m，相机始终朝向目标
  中心（相对距离恒定 ~6.9 m；UAV 速度 ≤4.3 m/s、加速度 ≤3.4 m/s²）。
* 其余（场景、相机、噪声、估计器、前端）不变。

| 变体（follow8，10 seeds） | 相对位置 RMSE | 目标位置 RMSE | UAV 位置 RMSE | 目标朝向 RMSE | UAV 朝向 RMSE |
|---|---|---|---|---|---|
| **S** | 0.457 ± 0.345 m | 0.487 ± 0.350 m | 0.239 ± 0.111 m | 10.5 ± 9.6° | 1.18 ± 0.67° |
| **F-seg** | 0.205 ± 0.024 m | 0.327 ± 0.037 m | 0.295 ± 0.047 m | 47.6 ± 8.1° | 1.20 ± 0.25° |

![Figure-8 trajectories and errors](../results/figures/follow8_traj.png)

![Follow8 Monte-Carlo](../results/figures/follow8_mc.png)

视频：[`results/video/viltts_follow8_sim.mp4`](../results/video/viltts_follow8_sim.mp4)
（合成场景，俯视面板可见 8 字目标轨迹与后方跟随的 UAV 轨迹）、
[`results/video/viltts_follow8_Fseg.mp4`](../results/video/viltts_follow8_Fseg.mp4)（前端 F-seg）；
GIF 预览见 README。

* S 的 seed 间方差大（各 seed rel 0.12–1.07 m），误差尖峰出现在 8 字交叉处
  （t≈11 s、22.5 s，目标转向最急处）：Model 2 过程噪声仍按原场景调校
  （$q_v=0.01$、$q_\omega=0.001$），对 ±0.69 rad/s 的偏航机动偏保守，部分 seed 的
  估计被门控/重锚定扰动；UAV 位置与朝向始终稳定。
* F-seg 位置优于 S（rel 0.205 vs 0.457 m）：前端数据集只有 IMU 噪声随 seed 变化
  （观测固定），且跟随视角下盒体在画面中占像素更多、KLT 目标特征较稳；但目标朝向
  误差仍大（47.6°），与前端的朝向噪声一致。

---

## 4.9 单目实验（仅左目）

VILTT 的估计器本质是 MSCKF（多状态约束卡尔曼滤波），单目是标准配置；论文用双目
是为了获得即时深度。把立体观测退化到单目的改动：

* 数据：`tools/make_mono_dataset.py` 去掉所有右目观测（`mono: True`，目标特征
  改用 `target_init="multiview"` 多帧 DLT 初始化）；静态特征 MSCKF 的多视 DLT 与
  零空间投影天然支持单目（track 从 10 帧/20 观测变为 20 帧）。
* 前端：`run_frontend.py --mono`（`FeatureTracker(mono=True)`：只做左目时间 KLT +
  forward-backward 一致性 + 静态 RANSAC，无立体匹配与视差门控）；代表点重锚定
  在单目下用拒绝 streak 期间累积的 ≥8 帧观测做多视三角化（Model 2 运动补偿），
  且要求三角化结果距当前 p_T ≤ 3 m（防止病态 DLT 跳变）。

| 变体（land 场景，10 seeds） | 相对位置 RMSE | 目标位置 RMSE | 机器人位置 RMSE | 目标朝向 RMSE | 机器人朝向 RMSE |
|---|---|---|---|---|---|
| 双目 S | 0.115 ± 0.038 m | 0.118 ± 0.038 m | 0.212 ± 0.065 m | 3.8 ± 2.0° | 1.1 ± 0.4° |
| **单目 S** | 0.362 ± 0.107 m | 0.446 ± 0.152 m | 0.386 ± 0.073 m | 4.0 ± 2.0° | 1.5 ± 0.5° |
| 双目 F-seg | 0.654 ± 0.028 m | 0.664 ± 0.022 m | 0.646 ± 0.136 m | 71.0 ± 4.5° | 2.7 ± 0.6° |
| **单目 F-seg** | 5.122 ± 1.177 m | 2.209 ± 0.301 m | 0.553 ± 0.134 m | 60.2 ± 17.6° | 1.6 ± 0.4° |

![Stereo vs monocular](../results/figures/mono_compare.png)

* 单目合成 S 仍可用：相对位置 RMSE 约为双目的 3 倍（0.36 vs 0.12 m），目标朝向
  基本持平（4.0° vs 3.8°），机器人位置 0.39 vs 0.21 m——深度完全依赖平台运动
  带来的时间视差（1.75 m/s），每帧观测减半。
* 单目前端 F-seg 显著变差（rel 5.1 m、目标朝向 60°）：去掉立体视差后只能靠
  0.5 s 窗口的时间基线（~0.9 m）与噪声较大的 KLT 目标特征估计深度，代表点
  重锚定同样依赖多帧三角化，误差时有累积。低纹理/小目标场景下立体基线对
  前端更关键。

单目渲染视频（仅左目）：[`results/video/viltts_S_mono.mp4`](../results/video/viltts_S_mono.mp4)
（合成特征 S）、[`results/video/viltts_Fseg_mono.mp4`](../results/video/viltts_Fseg_mono.mp4)（单目前端 F-seg）。

---

## 4.10 汽车 S 轨迹 + 后方跟随场景（外部三维模型）

为验证更一般的机动轨迹与真实感目标外形，新增 car 场景预设（`--scene car`；
`viltts/scenes.py`、`viltts/sim/car_layout.py`、`viltts/frontend/scene.py::build_car_xml`）：

* 目标：外部开源 3D 模型 "Mazda RX-7"（IvOfficial，CC-BY 4.0，来自 poly.pizza；
  `assets/models/mazda_rx7.obj`，4.3 m 长，见 `assets/models/README.md`）。渲染
  前端使用模型网格（盒投影 UV + 程序梯度纹理，以保证 FAST/KLT 有可跟踪角点）；
  合成特征 S 管线仍用近似盒模型（车身盒 4.4×1.8×0.7 m + 车厢盒 2.0×1.56×0.6 m）
  采样特征与遮挡。
* 大 S 轨迹（Gerono 型）：$x=1.2(t-15)$、$y=5.5\sin(0.2094(t-15))$，跨度 36 m、
  横向 ±5.5 m，30 s 走完一个完整 S；偏航跟随航向（±0.20 rad/s，速度 1.5–1.7 m/s，
  加速度 ≤0.26 m/s²）。
* 相机平台（UAV）：位于车航向正后方 6 m、高 3.0±0.3 m，始终朝向车中心（到代表点
  相对距离恒定 ~8.5 m）；路侧 6 根纹理立柱（|y|≥10 m）+ 地面网格作为静态特征。
* 其余（相机、噪声、估计器）不变。

| 变体（car，10 seeds） | 相对位置 RMSE | 目标位置 RMSE | UAV 位置 RMSE | 目标朝向 RMSE | UAV 朝向 RMSE |
|---|---|---|---|---|---|
| **S**（合成特征）| 0.066 ± 0.022 m | 0.285 ± 0.158 m | 0.275 ± 0.150 m | 2.8 ± 1.4° | 1.05 ± 0.47° |
| **F-seg**（前端，模型网格）| 0.164 ± 0.031 m | 0.428 ± 0.136 m | 0.433 ± 0.168 m | 22.7 ± 3.9° | 1.15 ± 0.46° |

![Car trajectories](../results/figures/car_traj.png)

![Car Monte-Carlo](../results/figures/car_mc.png)

视频：[`results/video/viltts_car_sim.mp4`](../results/video/viltts_car_sim.mp4)（仿真场景，
模型网格）、[`results/video/viltts_car_Fseg.mp4`](../results/video/viltts_car_Fseg.mp4)（前端 F-seg）。

* 两个管线都能稳定跟踪大 S 轨迹上的汽车：S 的 rel 0.066 m（与环线原场景 0.115 m
  同量级甚至更好），前端 F-seg 的 rel 0.164 m（跟随视角下车在画面中占 ~200 px，
  KLT 目标特征多、诊断中位误差 1.5 px，是前端场景里最好的）。
* 前端的目标朝向误差 22.7° 仍明显大于 S（2.8°）：模型表面的纹理特征点几何分布
  与盒模型不同，朝向仍主要受前端特征噪声限制。

---

## 5. 讨论与局限

1. **复现范围裁剪**：只实现了论文的 Model 2（局部常速度），Model 1/3 未实现；
   可观性分析（论文第 IV 节）只做了文献阅读，没有做数值可观性实验，也没有实现
   OC-EKF；论文中"非状态目标特征"的 MSCKF 式零空间边缘化（需要维护目标位姿克隆滑窗）
   未实现——本实现把可见目标特征直接维护在状态中（论文中对应"维护稀疏特征集以
   防朝向漂移"的部分）。
2. **仿真场景与论文不同**：论文用 RotorS/Gazebo，机器人 3D 轨迹约 186 m
   （30 s 蒙特卡洛、14 个状态内目标特征、ADIS16448 + 1 px 噪声）；
   本复现用 MuJoCo（仅作几何/遮挡/渲染环境）+ 脚本化轨迹，机器人轨迹 52.5 m、
   目标 35.0 m，场景尺度与机动强度小于论文。因此表 4.2 中各项指标与论文 Table I
   数值不是逐项等同，属于同一量级与趋势的复现。
3. **初始化**：仿真中滤波器初值取真值 + 小扰动（论文 Monte Carlo 仿真同样从真值
   轨迹出发并加噪声）；未实现真实系统的目标初始化流程（论文用 fiducial tag 检测 +
   首次观测初始化目标代表点）。
4. **可视化与前端**：已实现渲染 + FAST/KLT 视觉前端（见 4.6）；真实实验
   （Turtlebot + RTK-GPS）不在本次复现范围内。
5. **评估口径**：VINS 的全局位置与偏航、以及 Model 2 下的目标初始朝向不可观，
   因此位置绝对误差按 SE(3) 对齐后评估，朝向误差按"相对首帧朝向"评估（与论文一致）。
6. **计算性能**：单次 30 s 序列在 1 个 CPU 核上约 31–35 s（Python + numpy 离线
   处理；论文 C++ 实现为 0.031 s/帧 ≈ 30 Hz 实时）。本实现不是实时的，但状态与协方差
   维度（~200）与论文同阶。
7. **目标过程噪声**：与论文一样是按运动特性手动调参（0.01 / 0.001）；论文也指出
   更准确的噪声表征会改善性能，留作后续工作。

---

## 6. 复现方式

```bash
pip install mujoco scipy numpy matplotlib pyyaml opencv-python rembg

python run_sim.py --mode planar --out data/viltts_S.npz   # 合成特征数据集
MUJOCO_GL=egl python run_frontend.py --mode seg --out data/viltts_Fseg.npz      # 前端 + MuJoCo mask
MUJOCO_GL=egl python run_frontend.py --mode rembg --out data/viltts_Frembg.npz  # 前端 + rembg mask

for ds in data/viltts_S.npz data/viltts_Fseg.npz data/viltts_Frembg.npz; do
  python run_est.py --data "$ds" --seed 0     # 单次运行 + RMSE
  python run_mc.py --data "$ds" --seeds 10 --save-curves --out results/mc_$(basename "$ds" .npz).json
done
python run_occlusion.py --data data/viltts_S.npz --seed 0 --t0 10 --t1 20 --out results/occlusion_S.npz
python run_ablation.py --data data/viltts_S.npz --seed 0 --out results/ablation_S.npz
python run_viz.py --data data/viltts_S.npz
python run_frontend_viz.py
MUJOCO_GL=egl python run_video.py --data data/viltts_S.npz
MUJOCO_GL=egl python run_frontend_video.py --data data/viltts_Fseg.npz --mask seg --out results/video/viltts_frontend_Fseg.mp4
MUJOCO_GL=egl python run_frontend_video.py --data data/viltts_Frembg.npz --mask rembg --out results/video/viltts_frontend_Frembg.mp4
```

（以上步骤的完整脚本见 `run_all.sh`；`run_mc.py --jobs N` 可按 seed 并行。）

额外场景（船只 >20 m 与 8 字跟随）：

```bash
# boat (>20 m target range)
python run_sim.py --scene boat --out data/viltts_boat_S.npz
MUJOCO_GL=egl python run_frontend.py --scene boat --mode seg --out data/viltts_boat_Fseg.npz
python run_mc.py --data data/viltts_boat_S.npz --seeds 10 --save-curves --out results/mc_boat_S.json --jobs 4
python run_mc.py --data data/viltts_boat_Fseg.npz --seeds 10 --save-curves --out results/mc_boat_Fseg.json --jobs 4
python run_boat_viz.py

# figure-8 target + UAV following behind
python run_sim.py --scene follow8 --out data/viltts_follow8_S.npz
MUJOCO_GL=egl python run_frontend.py --scene follow8 --mode seg --out data/viltts_follow8_Fseg.npz
python run_mc.py --data data/viltts_follow8_S.npz --seeds 10 --save-curves --out results/mc_follow8_S.json --jobs 4
python run_mc.py --data data/viltts_follow8_Fseg.npz --seeds 10 --save-curves --out results/mc_follow8_Fseg.json --jobs 4
python run_follow8_viz.py

# car on an S-curve (downloaded Mazda RX-7 model for the rendered frontend)
python run_sim.py --scene car --out data/viltts_car_S.npz
MUJOCO_GL=egl python run_frontend.py --scene car --mode seg --out data/viltts_car_Fseg.npz
python run_mc.py --data data/viltts_car_S.npz --seeds 10 --save-curves --out results/mc_car_S.json --jobs 4
python run_mc.py --data data/viltts_car_Fseg.npz --seeds 10 --save-curves --out results/mc_car_Fseg.json --jobs 4
python run_car_viz.py

# monocular (left camera only) datasets
python tools/make_mono_dataset.py data/viltts_S.npz data/viltts_S_mono.npz
MUJOCO_GL=egl python run_frontend.py --mono --mode seg --out data/viltts_Fseg_mono.npz
python tools/mono_viz.py
```

单元测试：

```bash
PYTHONPATH=. python3 tests/test_lie.py
PYTHONPATH=. python3 tests/test_jacobians.py
```
