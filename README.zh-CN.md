# Matrix-Game 2.0 Local Toolkit

[English](README.md) | 简体中文

[![DOI（代码，全部版本）](https://zenodo.org/badge/DOI/10.5281/zenodo.25718214.svg)](https://doi.org/10.5281/zenodo.25718214)
[![DOI（报告）](https://zenodo.org/badge/DOI/10.5281/zenodo.25718385.svg)](https://doi.org/10.5281/zenodo.25718385)

Matrix-Game 2.0 本机交互、LoRA 微调与 GameWorldScore 评测工具集。

非官方工具集：与上游 Matrix-Game（SkyworkAI）无关联，也未获其背书。

![Interactive demo](assets/interactive-demo.gif)

## 能力

- 键鼠逐 block 交互：支持 `w/s/a/d` 移动、`i/k/j/l` 相机控制、动作组合与脚本化冒烟。
- LoRA 训练与合并：提供 40 步冒烟训练、零学习率对照、adapter 合并和键布局校验。
- GameWorldScore 评测：覆盖 6/7 个维度，归档逐视频 JSON、日志、代表视频与指标图。
- 可复现上游：固定 Matrix-Game commit `51913b2bfa78a6d54de912b8348b1d318f4d36e2`，并通过 `patches/` 应用环境与训练适配补丁。

## 实测结果

在 RTX 5090 Laptop 24 GB 上，base 与 40 步 LoRA 合并权重使用 7 张初始图、13 个动作的适配子集评测。两个 checkpoint 去重后共有 294 段唯一评测视频；6 个可用维度形成 7 个读数。

| 指标 | base | merged | merged−base |
|:--|--:|--:|--:|
| `temporal_consistency` | 0.9694 | 0.9698 | +0.0004 |
| `aesthetic_quality` | 0.5360 | 0.5362 | +0.0002 |
| `imaging_quality` | 0.6640 | 0.6642 | +0.0002 |
| `motion_smoothness` | 0.9782 | 0.9786 | +0.0004 |
| `scenario_consistency` | 0.8673 | 0.8695 | +0.0021 |
| `action_control` keyboard | 0.9876 | 0.9872 | -0.0004 |
| `action_control` camera | 0.9423 | 0.9443 | +0.0020 |

`scenario_consistency` 的精确差为 `0.002144135814`，按 4 位小数为 `+0.0021`。这些差值很小，且没有重复实验或显著性检验，不能解释为能力提升。`object_consistency` 因依赖兼容问题未测，不是低分。

![base 与 merged 的指标差](assets/metric-delta.svg)

逐视频结果、训练日志和完整性清单见 [公开证据目录](docs/assets/world-models-20261203/) 与 [manifest.json](docs/assets/world-models-20261203/manifest.json)；完整边界与复现说明见 [收尾报告](docs/closure-report.md)。

## A/B 代表片段

下图为同图、同 seed、同动作序列的 base 与 LoRA 合并权重对比，**仅展示前 2 秒代表片段**，用于确认合并路径和视觉变化，不代表完整 3.75 秒视频或总体评测结论。

![Base vs LoRA, 2-second excerpt](assets/lora-ab.gif)

完整 MP4：

- [base-0000.mp4](docs/assets/world-models-20261203/media/base-0000.mp4)
- [lora-0000.mp4](docs/assets/world-models-20261203/media/lora-0000.mp4)

## Quickstart

需要 NVIDIA GPU、约 24 GB 显存和 CUDA 13.0 运行时。实测推理环境为 Python 3.12.14，评测环境为 Python 3.10.22；两者需要分开安装，避免 GameWorldScore 的旧依赖与推理环境冲突。

### 1. 安装推理依赖并准备上游

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/inference.txt
make setup
make models
make test
```

`make setup` 克隆固定 commit 并应用补丁；`make models` 下载公开 Matrix-Game 2.0 权重；`make test` 运行 CPU 单元测试。

### 2. 训练、合并与交互

```bash
make train IMAGES="assets/lora-training/characters/*.png"
.venv/bin/python tools/merge_lora.py
.venv/bin/python tools/run_interactive.py --frames 12 --scripted "w l;w;a j;d i"
```

`IMAGES` 是空格分隔的图像文件列表，不是目录；这里使用本仓公开的 17 张角色训练图，也可以替换为其他实际文件路径。原始训练集共 18 张，另有 1 张未公开，详见 [assets/lora-training/](assets/lora-training/)。`make train` 默认运行 40 步 LoRA 冒烟，并记录显存；合并后的 checkpoint 可直接由交互入口加载。产物写入 `outputs/` 与 `models/Matrix-Game-2.0/lora_card_style/`。

### 3. 生成评测视频并评分

```bash
python3.10 -m venv .venv-bench
.venv-bench/bin/python -m pip install -r requirements/eval.txt
bash tools/run-bench-compare.sh
make eval
```

`tools/run-bench-compare.sh` 生成 base 与 merged 的 7×13 动作视频及 mirror 视频；`make eval` 对 `outputs/` 中这些视频运行 6 个可用维度，结果默认写入 `outputs/eval-compare/`。可通过 `WORK_DIR` 与 `EVAL_OUT` 更换输入和输出目录。`make eval` 只评分，不负责生成视频。生成脚本在独立暂存目录校验每个 arm 的完整预期文件名（数量由实际 PNG 输入动态计算），全部通过后才发布视频，任一 arm 失败或产物缺失时保留上次结果；评测脚本同样先暂存，仅在六个 arm 均产出新鲜、有限且指标完整的 JSON 后，通过同文件系统上的备份替换发布 `EVAL_OUT`，失败时保留上次成功结果。

## 目录结构

```text
.
├── README.md
├── README.zh-CN.md
├── Makefile
├── LICENSE
├── NOTICE
├── requirements/
│   ├── inference.txt
│   └── eval.txt
├── scripts/
│   ├── setup_upstream.sh
│   └── download_models.sh
├── tools/
│   ├── run_interactive.py
│   ├── run-lora-smoke.sh
│   ├── train_style_lora.py
│   ├── merge_lora.py
│   ├── run-bench-compare.sh
│   └── run-eval-compare.sh
├── patches/
├── assets/                         # README GIF 与静态图
│   └── lora-training/              # 公开的 17 张 LoRA 训练角色图与生成脚本
├── docs/
│   ├── closure-report.md
│   └── assets/world-models-20261203/ # 逐视频证据、日志、MP4 与清单
├── upstream/                       # make setup 生成
├── models/                         # make models 生成
└── outputs/                        # 交互、训练与评测产物
```

## 限制

- 训练仅为单 seed、40 步冒烟，不代表训练完成或风格迁移完成。
- 训练集实际 18 张；本仓公开其中 17 张角色图与生成脚本，`works-fox.png` 未公开（风格参考来源未记录），因此 LoRA 的 A/B 不能被第三方完全复现。
- README 的两个 GIF 的原合成命令未归档；`scripts/rebuild_readme_gifs.sh` 可从归档 MP4 重建到临时目录（尺寸、时长、帧数与现有 GIF 一致），现有 GIF 未被替换。
- 评测使用 7×13 适配子集，未运行官方 32×76 全协议。
- 仅 6/7 维度可用；`object_consistency` 未测。
- 无重复实验、统计区间或显著性检验，不能把微小分差写成提升。
- 热态生成约 9.6 fps，未达到 12 fps 实时播放门槛；冷启动和 VAE 编译成本另计。
- `action_control` 高分只说明当前动作条件被跟随，不代表长时程记忆、物体持久性或通用世界建模能力。

## License

本项目代码采用 MIT 许可证，见 `LICENSE`。上游 Matrix-Game 许可与第三方资产提示见 `NOTICE`。
