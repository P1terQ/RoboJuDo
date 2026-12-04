# RoboJuDo

## 本次整理版说明

GitHub 仓库：[P1terQ/RoboJuDo](https://github.com/P1terQ/RoboJuDo)

本仓库是 G1/H2 的部署与策略集成入口，包含 MuJoCo sim2sim、Unitree 实机接口、LocoMimic 和 G1 depth parkour。上传整理版保留一个完整的 G1 parkour 模型包：

```text
assets/models/g1/instinct_parkour/2026-11-20_11-25-52_11-20-noshoe-stair-contact-edge/
  actor.onnx
  0-depth_encoder.onnx
  policy_normalizer.npz
  metadata.json
```

四个文件必须配套使用。首次克隆后先执行 `git lfs install` 和 `git lfs pull`，再按照本 README 进行仿真验证。实机部署前必须额外检查 Unitree SDK、DDS、网络接口、low-state 和急停配置。

RoboJuDo 是一个面向人形机器人的 Python 策略部署框架，将控制器、环境、策略和运行管线解耦，使策略可以先在 MuJoCo 中验证，再部署到 Unitree 实机。

当前公司仓库只维护以下任务族：

- Unitree G1 LocoMimic
- Unitree G1 AMP Parkour
- Unitree H2 LocoMimic

默认配置是 H2 仿真任务：

```bash
python scripts/run_pipeline.py
```

## 安装

要求 Python 3.11。

```bash
git clone --recurse-submodules <company-repository>
cd RoboJuDo
conda create -n robojudo python=3.11 -y
conda activate robojudo
pip install -e .
```

如果首次克隆时没有递归拉取子模块，执行：

```bash
git submodule update --init --recursive
```

仓库中的子模块包括：

- `packages/unitree_cpp`
- `packages/zed_proxy`
- `third_party/phc`
- `third_party/mujoco_viewer`

`submodule_install.py` 只安装已经拉取到本地的模块，不负责克隆 Git 子模块。

```bash
python submodule_install.py
python submodule_install.py unitree_cpp
```

运行 Unitree 实机任务前，先安装官方 `unitree_sdk2`/`unitree_sdk2py`，再按照 [docs/unitree_setup.md](docs/unitree_setup.md) 安装 `packages/unitree_cpp`。

## 支持的任务

### G1 LocoMimic

```bash
python scripts/run_pipeline.py -c g1_locomimic
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic
python scripts/run_pipeline.py -c g1_locomimic_asap
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic_real
python scripts/run_pipeline.py -c g1_locomimic_asap_real
python scripts/run_pipeline.py -c g1_locomimic_whole_body_tracking
python scripts/run_pipeline.py -c g1_locomimic_whole_body_tracking_real
```

LocoMimic 在 locomotion policy 和动作模仿 policy 之间切换。常用键位为：`[` 切换到模仿，`]` 切换到行走，`;` 切换下一个动作，`'` 切换上一个动作。

### G1 AMP Parkour

```bash
python scripts/run_pipeline.py -c g1_amp_parkour
python scripts/run_pipeline.py -c g1_amp_parkour_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_teacher_encoder_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_alignterrain_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_no_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_newteachers_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_blindscale_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_shoe_edge_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_shoe_native_scale_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_shoe_standstill_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_no_shoe_edge_curriculum_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_no_shoe_stair_contact_edge_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_stumblevolume_tuneslope
python scripts/run_pipeline.py -c g1_amp_parkour_stumblevolume_tuneslope_no_shoe
python scripts/run_pipeline.py -c g1_amp_parkour_real
```

### G1 Blind AMP Rough

MuJoCo 仿真可使用 `--domain-rand` 开启物理参数与关节观测随机化（默认关闭），
使用 `--domain-rand-seed 42` 固定采样序列。范围和用法见
[domain randomization 文档](docs/mujoco_domain_randomization.md)。

```bash
python scripts/run_pipeline.py -c g1_blind_amp_rough_no_shoe
python scripts/run_pipeline.py -c g1_blind_amp_rough_shoe
```

此任务加载 10 月 6 日 `model_42500.pt`，通过 `InstinctBlindAmpPolicy` 匹配
MuJoCo 原生关节顺序、pelvis IMU/重力方向、按帧排列的 4 帧观测历史，以及独立的
checkpoint normalizer。仿真使用无鞋模型和平地场景，启动及按 `I` 复位均恢复训练站姿。
`g1_blind_amp_rough_shoe` 复用同一权重和设置，在相同平地场景中换用穿鞋模型
（包含鞋底碰撞几何和摩擦设置），用于对比换鞋后的表现。
手柄左摇杆控制前后 `[-1.5, 3] m/s`、横移 `[-1, 1] m/s`，右摇杆控制转向
`[-1.571, 1.571] rad/s`，死区为 `[-0.1, 0.1]`。按住 WASD/QE 时键盘优先，
松开后恢复手柄控制。Logitech F310/F710 请使用 XInput/X 模式并在启动前连接。

仿真使用 MuJoCo Renderer 深度输入；`g1_amp_parkour_terrain` 包含深度随机化和楼梯、平台、gap、斜坡地形。没有在仿真中确认策略和深度输入一致前，不要直接运行实机配置。

`g1_amp_parkour_hybrid_teacher_encoder_terrain` 复用上述地形，加载
`2026-10-28_15-22-32_10-28-tunecurriculum` 的 `model_50000.pt` 导出资源。
actor、深度 encoder 和 checkpoint 自带的固定 observation normalizer 均位于
`assets/models/g1/instinct_parkour/`，运行时无需 InstinctMJ 或 teacher 权重。
`g1_amp_parkour_no_shoe_stair_contact_edge_terrain` 加载无鞋模型的
`2026-11-20_11-25-52_11-20-noshoe-stair-contact-edge/model_26000.pt` MoE
权重。该任务默认开启摩擦、质量与质心、PD 增益、动作延迟和关节观测噪声随机化；
可使用 `--no-domain-rand` 关闭，或使用 `--domain-rand-seed 43` 固定随机化序列。
`hybrid_newteachers` 任务使用 11 月 1 日的 `model_38000.pt`；`hybrid_blindscale`
任务使用同日的 `model_42000.pt`。两者分别匹配训练时的 action scale，均使用深度输入，
并继承同样的地形、手柄控制及手动复位设置。
`g1_amp_parkour_shoe_edge_terrain` 加载 11 月 4 日 shoe edge-curriculum 的
`model_28000.pt`，匹配 MoE actor、normalizer 和训练鞋底碰撞几何。
该任务手柄前进范围为 `[0, 1] m/s`、横向为零、转向为 `[-1, 1] rad/s`。
保留键盘调试指令，但后退和横移超出了这个 run 的训练指令范围。
训练楼梯进深为 27-33 cm，因此 28 cm 测试楼梯对该权重属于训练进深范围内。
`g1_amp_parkour_hybrid_native_amp_shoe_terrain` 加载
`2026-11-11_21-50-24_native-amp42500-depth28000/model_36000.pt`，使用穿鞋越障模型。
actor 输入为未缩放的 4 帧 pelvis AMP 观测及 CNN 深度特征，导出时从 checkpoint
normalizer 中提取对应输入的统计量。手柄范围匹配完成 curriculum 后的前后 `[-0.6, 1.8]`、
横移 `[-0.5, 0.5] m/s`、转向 `[-1.2, 1.2] rad/s`；支持手动复位、推搡、倾倒和 Renderer 深度。
`g1_amp_parkour_hybrid_native_amp_alignterrain_shoe_terrain` 加载
`2026-11-12_11-06-22_native-amp-alignterrain/model_28000.pt` 及其独立 normalizer。
`g1_amp_parkour_hybrid_native_amp_no_shoe_terrain` 加载 11 月 24 日
`2026-11-24_18-27-25_noshoe-blind42500-depth26000/model_28000.pt`，使用无鞋模型。
该任务默认按训练配置进行材质摩擦随机化，范围为 `0.3~1.6`；质量、质心、PD 增益、
动作延迟和关节观测噪声随机化均关闭。可使用 `--no-domain-rand` 使用名义模型，或使用
`--domain-rand-seed 43` 固定摩擦随机化结果。
两个任务都使用完成 curriculum 后的手柄范围：前后 `[-0.6, 1.8]`、横移 `[-0.5, 0.5] m/s`、
转向 `[-1.2, 1.2] rad/s`。两个任务的键盘 W 都保持 `0.8 m/s`。
`g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain` 加载
`2026-11-26_21-15-03_11-26-dorand/model_14000.pt`，使用无鞋模型和训练时的实机对齐随机化：
摩擦系数 `0.3~1.6`、躯干质心 X/Y `±0.025 m`、编码器偏置 `±0.015 rad`、基座角速度噪声
`±0.2`、投影重力噪声 `±0.05`、关节位置噪声 `±0.01 rad`、关节速度噪声 `±0.5 rad/s`，
动作延迟 `0~2` 个控制周期。质量和 PD 增益随机化关闭。可使用 `--no-domain-rand` 做名义模型
对照，或使用 `--domain-rand-seed 43` 固定随机化序列。
`g1_amp_parkour_aligned_blind_shoe_standstill_terrain` 加载
`2026-11-11_10-47-51_shoe-blind-standstill-resume25k/model_37500.pt` 及其配套
normalizer，沿用 11 月 9 日任务的穿鞋模型、native action scale 和控制设置。
`g1_amp_parkour_aligned_blind_shoe_native_scale_terrain` 加载 11 月 9 日
`2026-11-09_12-11-00_11-9-shoe-blind-native-scale/model_25000.pt`，匹配该 run 的
native action scale 和 observation normalizer，使用穿鞋模型且不需要深度输入。
继承手动复位、扰动及 11 月 4 日 blind 任务的手柄速度范围。
`g1_amp_parkour_aligned_blind_shoe_terrain` 加载 11 月 4 日 aligned blind shoe 的
`model_50000.pt`，使用带鞋模型，不需要深度渲染。手柄范围为前后 `[-1.5, 3]`、
横移 `[-1, 1] m/s`，转向 `[-1.571, 1.571] rad/s`。
该仿真任务支持 Logitech F310/F710 手柄（XInput/X 模式，启动前连接）：左摇杆上下控制
前后速度 `[-0.6, 1.8] m/s`，左右控制横向速度 `[-0.5, 0.5] m/s`，右摇杆左右控制
转向 `[-1.2, 1.2] rad/s`。摇杆死区为 `[-0.1, 0.1]`，死区外连续缩放。
范围对应当前 student run 在第 20000 轮完成 command curriculum 后的 rough 指令终值，
由 `params/agent.yaml` 中 `algorithm.command_curriculum_final_ranges` 设置，会覆盖 `env.yaml` 中的初始范围。
障碍训练的前进范围为 `0.45–0.8 m/s`，可用摇杆调节。
`A` 关闭仿真，`B` 手动复位，`X` 推搡，`Y` 随机倾倒。键盘仍可使用，移动键按住时优先于手柄，W 仍为 `0.8 m/s`。
重新导出兼容的 checkpoint 时，在 InstinctMJ Python 环境下运行：

```bash
python scripts/export_instinct_hybrid_parkour.py <run>/model_10000.pt --output-dir assets/models/g1/instinct_parkour/<policy_name>
```

### H2 LocoMimic

```bash
python scripts/run_pipeline.py -c h2_locomimic
python scripts/run_pipeline.py -c h2_amp_loco
python scripts/run_pipeline.py -c h2_locomimic_real
python scripts/run_pipeline.py -c h2_locomimic_real_upper_locked
```

H2 实机使用 `UnitreeCppEnv`。手柄按键为：`A` 急停/关闭，`Select` 进入 locomotion，`Start` 进入 mimic，`R1` 切换下一个动作，`L1` 切换上一个动作。运行前需要在 H2 实机配置中修改正确的 `net_if`。

## 配置和资源

每个任务由以下部分组成：

- 环境：仿真 `MujocoEnv` 或实机 `UnitreeCppEnv`
- 控制器：键盘、手柄或 Unitree 手柄
- 策略适配器和仓库内模型
- `RlPipeline` 或 `RlLocoMimicPipeline`

仓库内资源通过 `robojudo.config.global_path` 定位，不依赖个人电脑目录。外部训练仓库只在模型导出脚本中使用，并通过命令行参数传入。

## 开发和验证

```bash
pip install -e ".[dev]"
python -m unittest discover tests
pre-commit run --all-files
```

实机配置应先完成导入检查，再检查急停、DDS、low state、默认姿态和网络接口，确认安全后才能启动控制管线。

## 许可证

本项目使用 [CC BY 4.0](LICENSE) 许可证，完整条款请参阅许可证文件。

## 三类部署接口边界

RoboJuDo 当前整理版保留三类运行入口：

1. **Motion mimic / LocoMimic**：G1/H2 在 MuJoCo 中切换 locomotion policy 和 motion policy，并提供对应 Unitree 实机配置。
2. **Locomotion / recovery**：G1 AMP locomotion/recovery 的 sim2sim 和实机部署入口。
3. **Depth parkour**：G1 深度输入 parkour 的 MuJoCo sim2sim、深度 encoder、actor 和 normalizer，以及对应实机配置。

`whole_body_tracking` 的 IsaacLab policy、`AMP_mjlab` 的 mjlab WBT/AMP policy、`InstinctMJ` 的 `.pt` checkpoint 和 `PhysHSI` checkpoint 不会因为复制到资源目录就自动兼容 RoboJuDo。接入 RoboJuDo 前必须确认机器人关节顺序、观测维度、action scale、normalizer 和模型输入输出一致，并在对应 config/policy/pipeline 中注册。
