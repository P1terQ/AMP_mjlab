# AMP_mjlab

这是基于 mjlab + rsl_rl 的 G1/H2 人形机器人运动控制仓库。中文详细说明见 [README_zh.md](README_zh.md)，H2 专项说明见 [README_H2.md](README_H2.md)。

## 当前任务

- G1 AMP locomotion 与 recovery
- G1/H2 mjlab whole-body tracking
- G1 whole-body shadowing
- G1/H2 motion mimic 导出与回放
- ONNX 导出和 RoboJuDo 部署适配

## 已整理权重

- G1 AMP：`checkpoints/g1_amp_locomotion_model_43600.pt`
- mjlab G1 mimic：`checkpoints/motion_mimic/g1/`
- mjlab H2 mimic：`checkpoints/motion_mimic/h2/`

权重使用 Git LFS 管理。克隆后执行 `git lfs install` 和 `git lfs pull`。不同 policy 的机器人型号、关节顺序、观测维度和动作缩放不同，不能混用。
