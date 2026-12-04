# AMP_mjlab

## 本次整理版说明

GitHub 仓库：[P1terQ/AMP_mjlab](https://github.com/P1terQ/AMP_mjlab)

本次上传版只保留源码、训练动作和一个可用的 G1 AMP checkpoint：

```text
checkpoints/g1_amp_locomotion_model_43600.pt
```

该 checkpoint 用于 G1 locomotion/recovery 回放。训练日志和其他迭代 checkpoint 已移除。仓库中的具体环境配置、训练、回放和导出命令继续参考本 README；首次克隆后先执行 `git lfs install` 和 `git lfs pull`。

[English README](README.md)

部署集成代码位于 [ccrpRepo/wbc_fsm](https://github.com/ccrpRepo/wbc_fsm) 项目中的 `MJAmp State`。

基于 mjlab + rsl_rl 的 G1 AMP 运动控制项目。

本项目的核心特点是：

- 使用同一个 policy 同时学习 locomotion（走/跑）与 recovery（跌倒恢复）
- 通过 AMP 判别器约束动作风格与运动先验
- 在训练与导出链路中保持一致，支持直接导出 ONNX policy

## 核心思路

传统做法常把“走跑策略”和“恢复策略”分开训练并做切换；本项目将两类能力放入一个策略中统一学习。

实现要点：

- 运动数据分组：
	- Walk/Run 数据目录：`src/assets/motions/g1/amp/WalkandRun`
	- Recovery 数据目录：`src/assets/motions/g1/amp/Recovery`
- 延迟重置机制（Delayed Termination）：
	- 一部分环境在触发终止后不立即 reset，而是给定恢复窗口
	- 该子集环境优先从 Recovery 片段采样 reset 状态
- 统一 AMP 训练：
	- 单一 actor-critic + 单一 AMP discriminator
	- 在同一训练过程中学习速度跟踪、抗扰动与恢复能力

这样可以减少策略切换带来的状态不连续问题，得到更一致的行为。

## 环境要求

- Linux
- Python 3.11（建议）
- 已可用的 MuJoCo / GPU 驱动环境

仓库内包含训练所需的运动数据和机器人网格，完整检出会占用数百 MB。
如果公司 Git 服务支持 Git LFS，建议在首次 push 前启用：

```bash
git lfs install
git lfs track "*.npz" "*.stl" "*.STL"
git add .gitattributes
```

训练日志、checkpoint、ONNX 导出文件和本地缓存不应提交；这些目录和文件
已经在 `.gitignore` 中排除，应放到实验或制品存储系统中。

## 快速开始

### 1. 安装仓库

```bash
conda activate mjlab
cd AMP_mjlab
python -m pip install -e .
```

### 2. 应用 mjlab 补丁（可选）

如果不打这个补丁，则需要在代码中去掉 `history_ordering` 配置。

补丁作用说明：

- 增加了历史观测的展开方式选项，可选择按时间维(`time`)或按观测项(`term`)展开。
- mjlab 默认仅支持按 `term` 展开。

补丁文件：

- `mjlab_patch/mjlab/managers/observation_manager.py`

示例覆盖命令：

```bash
cp mjlab_patch/mjlab/managers/observation_manager.py \
	<path-to-your-python-env>/lib/python3.11/site-packages/mjlab/managers/observation_manager.py
```

### 3. 查看可用任务

```bash
python scripts/list_envs.py --keyword AMP
```

主要任务：

- `Unitree-G1-AMP-Rough`
- `Unitree-G1-AMP-Flat`
- `Unitree-G1-WBT-Flat`
- `Unitree-G1-WBT-Flat-Wo-State-Estimation`
- `Unitree-G1-WholeBody-Shadowing-Flat`
- `Unitree-G1-KungfuBot-Flat`

## 训练


```bash
python scripts/train.py Unitree-G1-AMP-Flat --env.scene.num-envs=4096
```


日志默认在：

- `logs/rsl_rl/g1_amp_locomotion/<time_stamp_run>/`

Whole-body tracking / BeyondMimic 风格训练默认使用仓库内置的 `walk1_subject2.npz`：

```bash
python scripts/train.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
	--env.scene.num-envs=4096
```

切换其他内置 WBT motion：

```bash
python scripts/train.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
	--motion-file src/assets/motions/g1/wbt/jumps1_subject1.npz \
	--env.scene.num-envs=4096
```

日志默认在：

- `logs/rsl_rl/g1_whole_body_tracking/<time_stamp_run>/`

InstinctMJ 风格 whole-body shadowing 任务保留 AMP_mjlab 的 WBT motion pipeline，
但把 actor observation 改成 10 帧未来 reference，并使用 8-expert MoE actor-critic。
actor 不使用 `base_lin_vel`。

使用默认内置 WBT motion 训练：

```bash
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
	--env.scene.num-envs=4096 \
	--agent.run-name wholebody_shadowing_walk1subject2
```

显式指定单条 motion 文件训练：

```bash
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
	--motion-file src/assets/motions/g1/wbt/walk1_subject2.npz \
	--env.scene.num-envs=4096 \
	--agent.run-name wholebody_shadowing_walk1subject2
```

也可以直接修改 `scripts/train_shadowing.py` 顶部常量，然后运行：

```bash
python scripts/train_shadowing.py
```

快速初始化检查：

```bash
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
	--motion-file src/assets/motions/g1/wbt/walk1_subject2.npz \
	--env.scene.num-envs=1 \
	--agent.max-iterations=0 \
	--gpu-ids None \
	--agent.run-name shadowing_smoke
```

日志默认在：

- `logs/rsl_rl/g1_whole_body_shadowing/<time_stamp_run>/`

重要实现细节：

- MuJoCo/XML 的 floating root 仍然由 XML 决定，通常是 `pelvis`。
- imitation/reference observation/reward 使用的 tracking anchor 是 `torso_link`。
- 该任务目前仍使用 AMP_mjlab 的单文件 `MotionCommand` loader，不是完整移植 InstinctMJ 的多 motion `MotionReferenceManager`。

PBHC/KungfuBot 风格 tracking 使用 AMP_mjlab 的 MJLab/MuJoCo 仿真，但比直接拿 WBT
换数据更接近旧 KungfuBot 训练路线：

- 使用 G1 23DoF XML，tracking anchor/root 设为 `pelvis`。
- Actor observation 是本体状态 + `ref_motion_phase` + 4 帧历史。
- Critic 和 reward 仍使用 reference motion 的 body/joint 目标。
- 默认 motion 是 `src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz`。

先把 PBHC BeyondMimic 格式的 KungfuBot motion 转成 MJLab tracking npz：

```bash
WARP_CACHE_PATH=/tmp/amp_mjlab_warp_cache \
python scripts/convert_pbhc_kungfu_npz.py \
	--input-dir <PBHC_REPO>/example/kungfu_motion_data_beyondmimic \
	--output-dir src/assets/motions/g1/kungfubot \
	--device cpu
```

训练 hooks-punch：

```bash
python scripts/train.py Unitree-G1-KungfuBot-Flat \
	--motion-file src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz \
	--env.scene.num-envs=4096 \
	--agent.run-name kungfubot_hooks_punch
```

也可以直接修改 `scripts/train_kungfubot.py` 顶部常量，然后运行：

```bash
python scripts/train_kungfubot.py
```

日志默认在：

- `logs/rsl_rl/g1_kungfubot_tracking/<time_stamp_run>/`

## 训练曲线说明（重要）

- 在约 `2w` 轮（约 20k iterations）附近，策略通常会突然学会“跌倒后恢复”行为。
- 对应地，`logs` 中多个指标会出现明显突变（阶跃式变化），这是正常现象，不一定是训练异常。

![训练日志突变示例](logs.png)

## 评估与可视化

使用已训练权重回放：

```bash
python scripts/play.py Unitree-G1-AMP-Rough \
	--checkpoint-file logs/rsl_rl/g1_amp_locomotion/<run_dir>/model_<iter>.pt 
```

回放 whole-body tracking checkpoint：

```bash
python scripts/play.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
	--checkpoint-file logs/rsl_rl/g1_whole_body_tracking/<run_dir>/model_<iter>.pt
```

回放 whole-body shadowing checkpoint：

```bash
python scripts/play.py Unitree-G1-WholeBody-Shadowing-Flat \
	--checkpoint-file logs/rsl_rl/g1_whole_body_shadowing/<run_dir>/model_<iter>.pt \
	--motion-file src/assets/motions/g1/wbt/walk1_subject2.npz
```

回放 KungfuBot checkpoint：

```bash
python scripts/play.py Unitree-G1-KungfuBot-Flat \
	--checkpoint-file logs/rsl_rl/g1_kungfubot_tracking/<run_dir>/model_<iter>.pt \
	--motion-file src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz
```

说明：训练与回放阶段都支持 ONNX 导出（默认开启）。

## 运动数据准备

仓库提供 CSV 到 NPZ 的转换脚本：

```bash
python scripts/csv_to_npz.py --help
```

推荐目录组织：

- 原始 CSV：`motion_data_csv/amp`
- 转换后 NPZ：`src/assets/motions/g1/amp/WalkandRun` 与 `src/assets/motions/g1/amp/Recovery`
- WBT reference motions：`src/assets/motions/g1/wbt`
- 转换后的 KungfuBot motions：`src/assets/motions/g1/kungfubot`

WBT 的 `.npz` 需要包含 `fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`。仓库已内置：

- `src/assets/motions/g1/wbt/walk1_subject2.npz`
- `src/assets/motions/g1/wbt/dance1_subject1.npz`
- `src/assets/motions/g1/wbt/jumps1_subject1.npz`

PBHC/KungfuBot 源 `.npz` 通常包含 `framerate`、`joint_names`、`joint_pos`、
`base_pos_w` 和 `base_quat_w`。使用 `scripts/convert_pbhc_kungfu_npz.py` 会选择
23DoF 关节、把 root quaternion 从 XYZW 转成 WXYZ、通过 MuJoCo replay FK，
再写出 MJLab tracking 需要的字段。如果 home cache 是只读的，设置
`WARP_CACHE_PATH=/tmp/amp_mjlab_warp_cache`。

## 目录说明

- `src/tasks/amp_loco`：AMP locomotion/recovery 任务实现
- `src/tasks/whole_body_tracking`：MJLab-native G1 whole-body tracking 任务接口
- `src/tasks/whole_body_shadowing`：基于 WBT 的 InstinctMJ 风格 whole-body shadowing 任务
- `src/tasks/kungfubot_tracking`：PBHC/KungfuBot 风格 23DoF tracking 任务
- `src/tasks/amp_loco/config/g1`：G1 任务注册、环境与 RL 配置
- `src/tasks/amp_loco/mdp`：奖励、观测、事件、终止逻辑
- `scripts/train.py`：训练入口
- `scripts/train_shadowing.py`：whole-body shadowing 单文件训练 launcher
- `scripts/train_kungfubot.py`：KungfuBot tracking 单文件训练 launcher
- `scripts/play.py`：回放入口
- `scripts/csv_to_npz.py`：动作数据转换工具
- `scripts/convert_pbhc_kungfu_npz.py`：PBHC KungfuBot motion 转换工具
- `mjlab_patch`：依赖的 mjlab 本地补丁

## 项目亮点总结

- 单一策略统一覆盖走跑与跌倒恢复
- AMP + 速度任务联合优化，兼顾风格与任务性能
- 延迟重置与 recovery 采样机制，显式强化恢复能力
- 训练到部署链路完整，支持 ONNX 导出

## 致谢

- 感谢 [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) 项目的开源工作与启发。
- 感谢 [Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab)，本项目在 rsl_rl 的 AMP 部分参考了该实现。

## mjlab Whole-Body Tracking / Motion Mimic

本仓库同时保留 mjlab 环境下的 motion mimic 权重，和 IsaacLab 版 `whole_body_tracking` 分开：

```text
checkpoints/motion_mimic/g1/
  jump_subject1.onnx
  hooks_punch.onnx

checkpoints/motion_mimic/h2/
  body_stretch.onnx
  wave.onnx
  dance_basic_chaines.onnx
  dance_hiphop.onnx
  high_jump.onnx
  throw_ball.onnx
```

这些是独立动作的导出 policy，不是同一个多动作 policy。对应训练 task 包括 `Unitree-G1-WBT-*`、`Unitree-G1-WholeBody-Shadowing-Flat` 和 `Unitree-H2-WBT-*`。
