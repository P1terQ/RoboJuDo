# RoboJuDo

RoboJuDo 是 G1/H2 策略部署和仿真集成框架。中文详细说明见 [README_CN.md](README_CN.md)。

## 当前任务

- G1/H2 motion mimic 与 LocoMimic
- G1 locomotion/recovery 的 MuJoCo sim2sim 和 Unitree 实机部署
- G1 depth parkour 的 MuJoCo sim2sim 和实机部署

## 目录

- `robojudo/`：控制器、环境、策略和 pipeline
- `scripts/`：运行入口
- `assets/`：机器人模型、动作和部署模型
- `docs/`：实机配置和策略说明

## 重要说明

外部仓库的 checkpoint 不能直接复制后自动兼容。接入前需要核对机器人型号、关节顺序、观测维度、action scale、normalizer 和 pipeline 配置。
