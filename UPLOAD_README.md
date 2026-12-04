# AMP_mjlab 上传说明

这是从本地工作区整理出的 GitHub 上传版。已移除 `logs/`、缓存、Python egg-info 和全部重复训练 checkpoint，只保留源码、配置、训练动作和一个代表性 G1 AMP checkpoint。

## 保留权重

```text
checkpoints/g1_amp_locomotion_model_43600.pt
```

来源是原始训练目录 `logs/rsl_rl/g1_amp_locomotion/2026-06-08_23-14-12/model_43600.pt`。

## 回放

```bash
python scripts/play.py Unitree-G1-AMP-Rough \
  --checkpoint-file checkpoints/g1_amp_locomotion_model_43600.pt
```

权重建议使用 Git LFS。该目录不包含完整训练日志和其他迭代的 checkpoint。

## mjlab motion mimic 权重

代表性 G1/H2 WBT 导出位于 `checkpoints/motion_mimic/`。这些权重来自本仓库的 mjlab 训练目录，按机器人和动作分组。G1/H2 的任务配置、motion 文件和导出接口以 `README_zh.md` 为准。
