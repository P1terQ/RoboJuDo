# RoboJuDo 上传说明

这是当前工作区 RoboJuDo 的整理版。已移除训练日志、评测 artifacts、缓存、开发环境和未使用的模型文件，保留控制框架、配置、必要机器人/动作资源和一个完整的 G1 深度 parkour 导出。

## 保留模型

```text
assets/models/g1/instinct_parkour/2026-11-20_11-25-52_11-20-noshoe-stair-contact-edge/
  actor.onnx
  0-depth_encoder.onnx
  policy_normalizer.npz
  metadata.json
```

四个文件必须配套使用，不能和其他 parkour run 的文件混合。完整模型信息见 `metadata.json`。

## 主要入口

```bash
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic
python scripts/run_pipeline.py -c h2_locomimic
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_no_shoe_terrain
```

实机配置启动前必须修改实际 `net_if`，并先完成 Unitree SDK、DDS、low-state 和急停检查。真实机器人任务不要直接从 GitHub checkout 后启动，先确认模型、机器人 XML 和配置版本一致。

权重建议使用 Git LFS。

## 接入外部 policy 的边界

RoboJuDo 保留三类接口：G1/H2 motion mimic/LocoMimic、locomotion/recovery，以及 G1 depth parkour sim2sim/实机部署。来自 `whole_body_tracking`、`AMP_mjlab`、`InstinctMJ` 或 `PhysHSI` 的 checkpoint 只有在关节顺序、观测维度、action scale、normalizer 和 pipeline 配置一致时才能接入，不能仅通过复制权重文件自动兼容。
