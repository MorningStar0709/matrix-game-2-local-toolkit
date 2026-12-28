# 从候选调研到可评测闭环：Matrix-Game 2.0 本机世界模型探索收尾报告

- **创建时间**：2026-12-03 23:30
- **最后更新**：2026-12-03 23:54
- **类型**：research
- **范围/领域**：RTX 5090 Laptop 24 GB 上的本地交互世界模型探索
- **数据来源**：历史调研记录、公开复现脚本、归档评测 JSON、训练日志、补丁、图表与媒体

> 本报告记录本项目探索的完成状态与证据边界，不是论文、产品宣传或成功战报。除特别标注为上游声明外，数字均来自本机运行与归档文件；归档清单见 [manifest.json](assets/world-models-20261203/manifest.json)。

## 一、摘要与结论

本轮探索把「哪些小型开源世界模型能在 24 GB 显存笔记本上跑」推进到了可重复检查的工程阶段。以 2026-11-20 的候选调研为起点，我们选择了 Matrix-Game 2.0，完成本机推理环境搭建、键鼠交互入口、LoRA 冒烟训练与权重合并，并把 base 和 merged checkpoint 的产物送入 GameWorldScore 的适配子集评测。最终归档了逐视频评测 JSON、训练日志、代表视频、数据图和 SHA-256 清单，使这条链路不再只依赖口头记录。

最稳妥的结论是「闭环成立」，而不是「能力已经提升」。在本机与当前配置下，Matrix-Game 2.0 可以接受逐块动作输入并持续生成视频；40 步 LoRA 确实改变了推理权重，在同一输入图、同一 seed、同一动作序列的 base 与 merged 对比中产生可见且随时间增大的差异（该输入为上游 `demo_images/universal/0000.png`，一幅油画质感的风景画，既不是 18 张训练图之一，也不是 GameWorldScore 的 Minecraft 场景）；base 与 merged 两组视频可以完成评测并保留逐段结果。这三件事分别证明可交互、可微调、可评测，但不自动证明世界建模质量、风格迁移完成或通用能力增长。

关键读数如下。checkpoint header 实测为 1,619,242,304 个参数，约 1.62B，历史调研期的 1.8B 与另一处 1.3B 表述均不替代本次实测。热态推理约 1.24 秒/block，每 block 12 真实帧，对应约 9.6 fps 生成速度，峰值显存约 16 GB。40 步训练峰值显存 5.79 GiB，前 10 步与后 10 步平均 loss 从 0.0593 降到 0.0378，而 `lr=0` 对照组从 0.0624 升到 0.0843。这些读数支持「学习发生与链路有效」，不支持「训练完成」。

| 核心读数 | 就近来源 |
|:--|:--|
| 1,619,242,304 参数 | checkpoint header 实测值（项目维护者转录） |
| 1.24 秒/block、约 9.6 fps、约 16 GB 推理显存 | 历史运行记录「性能画像实测（2026-11-21 00:07，MG_PROFILE=1）」与「第一条视频实测」 |
| LoRA loss、5.79 GiB 训练显存 | [训练日志](assets/world-models-20261203/logs/lora-smoke-train.json)、[对照日志](assets/world-models-20261203/logs/lora-control-train.json) |
| 294 段样本、6 个可用维度及分数 | [6 个 arm 的归档评测 JSON](assets/world-models-20261203/eval/) 与 [eval-rebuild.log](assets/world-models-20261203/logs/eval-rebuild.log)；逐项读数见第七章 |

评测部分，每个 checkpoint 有 91 段恒定动作视频和 56 段 mirror 视频，两组去重后共 294 段唯一评测视频。6 个可用维度形成 7 个读数；base 与 merged 的差异均很小，最大的一项是 `scenario_consistency` 的 +0.0021。动作控制分数位于 0.94–0.99，说明模型确实在跟随当前动作条件，但不能据此推断通用世界建模能力。`object_consistency` 因 vendored Eigen、旧 CUDA 扩展和 `torch_scatter` 兼容性问题未跑通，状态是「未测」，不是低分。

本轮没有完成的事情同样重要：官方全协议没有运行；当前协议是 7 张初始图、13 个动作的适配子集，而非官方 32 图 × 76 动作；训练只有单 seed、40 步冒烟剂量；评测没有重复实验和显著性检验；生成速度没有达到实时 12 fps 的交互播放门槛。因此，本报告对 LoRA 的结论严格限定为：在当前剂量、数据与 Minecraft 子集下，未观察到明显指标变化，不能推广为「LoRA 无效」。

如果只保留一条行动建议，应是先补评测可信度，再扩大训练规模。下一轮优先解决 `object_consistency` 环境、固定协议与随机种子并做重复运行；在获得可比较结果之后，再决定是否增加训练步数、数据量或调整 LoRA 超参数。当前闭环已经足以承接这些实验，不需要重新证明模型能加载、能生成或能评分。

## 二、问题与边界

### 2.1 研究问题

本研究要回答的不是「哪个世界模型最强」，而是一个更窄、更适合本机的问题：能否在 RTX 5090 Laptop 的 24 GB 显存约束下，找到一个许可与代码可获取、能接受键鼠动作、还能接入公开评测的交互世界模型，并建立从输入到可审计结果的完整通路？这一问题包含四层：选型是否可执行，推理是否可交互，微调是否真实作用到权重，评测是否能重复并解释失败。

世界模型在这里的具体含义由所选项目界定。上游 README 将 Matrix-Game 2.0 描述为基于自回归扩散的 image-to-world 模型，以键盘和鼠标条件生成长视频，并声称支持实时 25 fps。本报告仅将这些视为上游能力声明；本机验证的是蒸馏配置下的生成、动作响应、微调和评测，不验证上游全部能力，也不把视频流畅等同于物理规律正确。上游声明的 25 fps 与本机约 9.6 fps 属于不同环境与口径，不能互相替换。

选择本机探索还有明确的现实理由。24,463 MiB 显存足以容纳约 1.62B checkpoint 的 BF16 推理，但不足以无约束地尝试大规模模型或全分辨率训练。小模型、短片段、LoRA 与单卡评测的组合，使我们能在可承受的下载、编译和运行成本内积累第一手经验。这里的「本机」特指这台 Laptop GPU，不能直接外推到桌面 32 GB 或其他架构。

### 2.2 「跑通」的定义

本报告把跑通拆成五个可观察条件，避免把一次成功退出当成系统能力。第一，环境能够导入模型并加载 checkpoint；第二，动作输入能按 block 进入推理，输出视频的轨迹随动作改变；第三，热态性能与显存有实测记录，且冷启动成本被单独说明；第四，训练损失与合并后推理差异共同证明 LoRA 生效；第五，评测产物、逐视频分数与失败维度都能归档和复核。

按这一定义，本轮完成了前五项，但第五项只覆盖 6 个可用维度。换言之，闭环是带明确缺口的闭环，而不是官方协议全量通过。每个 checkpoint 内部去重后有 147 段唯一视频，即 91 段动作视频与 56 段 mirror 视频；两个 checkpoint 合计 294 段唯一评测视频，而不是 588 段互不重复的视频。磁盘 MP4 总数则因 mirror 目录重复包含动作视频而达到 476。计数口径必须随结论一起阅读。

### 2.3 范围、读者与证据规则

读者是项目维护者与准备复跑实验的人。因此正文优先交代可复核的路径、配置、结果和限制，而不是展示效果图本身。图片和视频用于帮助理解动作响应与视觉变化，不能替代逐视频 JSON；代表性片段也不能代表全部样本的质量。

事实来源分为三类。本机实测直接引用公开复现脚本、训练日志、归档评测 JSON 与评测重建日志；上游能力声明引用 vendored `upstream/Matrix-Game-2/README.md`；历史候选数据引用 2026-11-20 的历史调研并保留其时间戳。项目维护者提供的历史聚合表是转录产物，不是原始评测输出，本报告将其与 2026-12-03 重建结果对照，而不冒充新一次实验。

凡是当前证据不能支持的断言都不做补全。比如，本报告没有测量长时程记忆、跨游戏泛化、训练后的样本外质量，也没有证明 40 步足以完成画风迁移。需要实验才能回答的问题被放入第八章的后续计划，而不是用「预计」「应该」写成结论。

### 2.4 报告主线

全篇按实际执行顺序组织：第三章说明为什么从短名单中选择 Matrix-Game 2.0；第四章记录双环境与工程补丁；第五章给出交互和性能证据；第六章解释 LoRA 的收益与边界；第七章展示 GameWorldScore 子集结果；第八章汇总限制、复现命令和资产索引。各章中的失败均进入正文，尤其是首次评测沙箱失败与 `object_consistency` 阻塞，避免读者只看到最终成功路径。

## 三、候选筛选

### 3.1 历史筛选口径

候选清单来自 2026-11-20 的《小型开源世界模型本机可跑性调研》，创建于当日 22:12，最后更新于 22:18。该报告使用四道串联门禁：参数规模处于本机舒适区、代码与权重公开可得、仓库近期活跃、权重体积与热度可接受。任何硬伤都会出局并记录依据。它还明确区分能力转述与本机实测：当时没有运行任何模型，所有候选的官方显存需求也无出处，因此不能把第三方推测当作选型事实。

原调研的两轮 glean 共整理 500 条证据，并通过 `gh api` 与 Hugging Face API 逐仓库复核。仓库 stars、license、`pushed_at`、权重体积、下载量与门禁状态均为 2026-11-20 的时间切片。本报告引用这些数字是为了还原选择过程，不声称它们在 2026-12-03 仍然相同；如果今天重新选型，应重新查询。

### 3.2 短名单与出局项

| 候选 | 当时状态 | 本轮定位 |
|:--|:--|:--|
| Matrix-Game 2.0 | 约 20 GB 权重，MIT，无门禁，仓库活跃；短名单中唯一自带 GameWorldScore | 入选 P0 |
| Oasis 500M | 6.2 GB 权重，MIT，HF 自动门禁；官方仓库 404 | 保留 P1，未实施 |
| DIAMOND | 2.7 GB 权重，MIT，无门禁，2024 年后停更；无评测代码 | 收缩为 P2 读码样本 |
| Cosmos-Predict2.5 | 历史调研引用官方 issue：RTX 5090 32 GB 全模式 CUDA OOM | 直接出局 |
| MineWorld | HF 列表无可用权重，且依赖 Minecraft 运行环境 | 出局 |
| HY-WorldPlay | 176.3 GB 权重，NOASSERTION 许可，门禁成本高 | 许可与体量不匹配 |
| GameNGen、Genie 等 | 无公开权重或未找到公开仓库证据 | 出局 |
| DreamX-World、WorldFM | 许可友好、体积较小，但交互与评测条件未深验 | 第二梯队观察 |

Matrix-Game 2.0 的入选理由不是某一项参数最漂亮，而是四项工程条件同时成立：MIT 许可清晰、权重无门禁、仓库仍在维护、自带与模型解耦的评测框架。原调研还指出 Oasis 的产物也可以送评 GameWorldScore，这为后续对照留下了入口；但官方仓库缺失会显著增加逆向推理代码和恢复控制协议的成本，因此排在其后。

DIAMOND 的价值在机制学习而不是本轮首跑。它代表 diffusion 路线，且权重小、环境依赖相对简单，可作为前两个候选都受阻时的兜底。不过其默认演示依赖游戏资产，仓库停更也意味着新的硬件适配不会自然得到上游修复。把它列为 P2，是对探索顺序的约束，不是对其研究价值的否定。

### 3.3 benchmark 优先的复挑

2026-11-20 22:18 的补记增加了「优先有 benchmark、方便测试」标准，直接改变了排序：Matrix-Game 2.0 的 P0 理由升级为自带完整 benchmark；DIAMOND 因缺少评测代码失去首跑角色；MineWorld 的权重问题被记录得更明确；其余项目的配置文件则要区分 demo 生成配置与真正的评测协议。

原调研记录的 GameWorldScore 全协议为 32 张初始图 × 76 个动作，即 2,432 段动作视频，再加 32 × 8 共 256 段 mirror 视频。其建议先在 4–8 张图、约 20 个动作上验证闭环。本轮后来实际使用 7 张图与 13 个动作，符合「小子集先行」的策略，但没有完成全协议扩展。因此，本报告的结果不能与官方全量榜单直接等同。

### 3.4 从历史选型到本轮事实修正

调研期的 Matrix-Game 2.0 规模写作 1.8B，另一处历史记录为 1.3B；本轮通过 checkpoint header 实测得到 1,619,242,304 参数，约 1.62B。后续性能、显存和训练讨论统一采用实测值，历史记录保持原样。类似地，Oasis 的 20–22 fps 是论文或模型卡转述，不是本机读数，本轮也未重新验证，所以不把它写进本机能力表。

筛选阶段最大的不确定性是显存与训练成本。原调研没有官方 VRAM 数据，也没有训练算力估算；本轮通过推理峰值约 16 GB、训练峰值 5.79 GiB 填补了部分空白。但这只是当前分辨率、帧数和蒸馏配置下的结果，不能推导出任意长视频或全参训练的显存需求。选型提供起点，实测才划定可操作边界。

## 四、环境与工程适配

### 4.1 硬件与双环境

本机 GPU 为 NVIDIA GeForce RTX 5090 Laptop GPU，显存 24,463 MiB，驱动 615.71.09。它是 Blackwell consumer 架构，compute capability 为 sm_120；上游 FlashAttention 没有对应轮子，部分 CUDA 扩展的默认编译目标也只到 sm_90。这些差异决定了不能照搬上游 conda 安装步骤后直接开跑。

| 用途 | 解释器 | 关键版本 |
|:--|:--|:--|
| 推理与训练 | Python 3.12.14，uv 0.13.10 管理 | torch 2.14.1+cu130、torchvision 0.29.1+cu130、triton 3.8.0、transformers 5.23.0、diffusers 0.43.0 |
| GameWorldScore | 独立 Python 3.10.22 环境 | torch 2.14.1+cu130，评测依赖另行安装 |

选择 cu130 的依据是本机已有跑通记录：sm_120 需要较新的 CUDA 运行时，而 cu128 索引在当时停更于 torch 2.11.0。驱动版本能够兼容该运行时。评测环境单独建立，是为了避免旧评测栈的 `transformers` 等依赖与推理环境冲突；两个环境都使用相同 torch/CUDA 主版本，减少评分侧出现额外的数值实现差异。

base checkpoint 在磁盘上是 F32，merged checkpoint 在磁盘上是 BF16，但推理入口实际加载后两者均为 `torch.bfloat16`。因此这次 A/B 的差异来自 LoRA 权重，而不是一个跑 F32、另一个跑 BF16 的精度混淆。复现时应保留这一加载口径，不能仅凭文件扩展名或磁盘 dtype 判断运行精度。

### 4.2 SDPA 回退与编译路径

工程补丁归档为 [worldlab-deviations.patch](assets/world-models-20261203/logs/worldlab-deviations.patch)。它覆盖 6 个源文件：DROID-SLAM 的 `setup.py`、`action_module.py`、两个 attention 实现、`inference.py` 与 `inference_streaming.py`。DROID-SLAM 的 `setup.py` 同时调整 `droid_backends` 与 `lietorch_backends` 两个扩展，但只对应一个文件路径。

第一类改动是 SDPA 回退。`wan/modules/action_module.py` 顶部原本硬导入 `flash_attn_func`，补丁将其改为可选导入，并在不可用时调用 `torch.nn.functional.scaled_dot_product_attention`。`wan/modules/attention.py` 与 `wan/vae/wanx_vae_src/attention.py` 增加 FA2/FA3 均不可用时的回退，支持 dense batch 与等长 varlen。它针对本仓库 batch=1、等长调用场景，不承诺覆盖任意非等长 varlen 或所有 FlashAttention 优化。

第二类改动是 VAE compile 可配置。上游使用 `max-autotune-no-cudagraphs`，冷启动会多花约 4 分钟；补丁让 `inference.py` 与 `inference_streaming.py` 读取 `MG_VAE_COMPILE_MODE`，默认改为 `default`。后续计时仍区分冷启动和热态，避免把编译成本混进每 block 性能。

第三类改动直接服务于训练。`action_module.py` 的非 `kv_cache` 路径原本把 15 帧 clip 按 3 帧 block 展开，触发维度不匹配。补丁在该路径把局部分组改为 `N_feats`，只影响训练或非流式分支，推理路径不变。归档 diff 还包含 DROID-SLAM `setup.py` 的 sm_120 构建调整，因此「6 个文件」统计的是整个 diff 的文件路径，而不是 Matrix-Game-2 单侧目录；后者为 5 个文件。

### 4.3 训练路径的其他适配

训练器复刻推理条件构造：图像 resize/crop 到 640×352，静态 VAE 编码，动作条件长度按 latent 帧组织；flow matching 目标为 `v = noise - x0`。上游没有配套训练代码，这条路径的适配不是简单调用现成 trainer。实际踩坑包括 diffusers 的 gradient checkpointing 签名不兼容、`vae.encode` 返回 CPU latent、scheduler 的 sigma 表首次使用才搬到 device，以及 timestep 不能随意 flatten。

训练路径的 `flex_attention` 若未编译会走 math fallback，13,200 tokens 的分数矩阵约 8 GiB，前向即可能 OOM。训练器默认以 `max-autotune-no-cudagraphs` 编译该路径后解决。这与推理侧「flex_attention 不在交互热路径」并不矛盾：两处调用条件不同，不能把推理 profiling 结论直接套到训练。

### 4.4 权重加载与评测兼容

上游 VAE 与 CLIP 的旧 pickle 权重在 torch 2.6 之后默认 `weights_only=True` 下会报错，运行脚本通过 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` 兼容。该变量只应作用于可信的本项目权重，不应成为加载不可信 checkpoint 的通用习惯。评测侧则遇到两个上游问题：`GameWorld_full_info.json` 模板缺 `temporal_consistency` 与 `action_control`，导致视频列表为空；IDM 的 `lib.*` 需要额外 `PYTHONPATH`。修复方式是使用归档的 [bench_full_info.json](assets/world-models-20261203/logs/bench_full_info.json) 并调整包装脚本，不修改评测实现来迎合结果。

### 4.5 只读归档与第一次失败

2026-12-03 重建评测时，上游脚本会向工作仓库的 `outputs/` 复制 scenario 文件，与只读约束冲突。评测通过 Bubblewrap overlay 运行：工作仓库只读，写入进入临时层，结果与日志落到独立临时工作区。第一次尝试遗漏 `--dev-bind /dev /dev`，触发 `Unable to open /dev/urandom`；虽然脚本打印了 `EVAL_ALL_DONE`，结果 JSON 数却为 0。失败片段保存在 [eval-rebuild-attempt-1.log](assets/world-models-20261203/logs/eval-rebuild-attempt-1.log)。

根因是沙箱设备挂载，不是模型或评测代码。加入设备 bind 后，正式运行在 [eval-rebuild.log](assets/world-models-20261203/logs/eval-rebuild.log) 中以 `EVAL_ALL_DONE 22:56:00` 结束，6 个结果 JSON 全部生成，`Traceback` 行数为 0。宿主不可变性证据见 [host-immutability.txt](assets/world-models-20261203/logs/host-immutability.txt)：overlay 探针前后全树元数据与 `outputs/` 内容摘要一致，宿主标记文件不存在。该探针验证同一隔离机制，不声称回溯观测了早期运行本身。

## 五、交互跑通

### 5.1 从静态入口到逐块交互

本工具集提供两个推理入口：随机动作入口用于冒烟和计时，交互入口按 block 接收键盘与相机动作。交互协议每块一行，键盘使用 `w/s/a/d`，相机使用 `i/k/j/l`，`q/u` 表示不动；空行重复上一动作，`stop` 在本块后结束。组合动作可以改变键盘和相机两个条件，使同一初始图沿不同轨迹演化。

典型脚本化冒烟为 `--frames 12 --scripted "w l;w;a j;d i"`，共 4 块：前进并右转、前进、左移并左转、右移并抬头。该轮正常退出且没有 traceback。输出包含每块刷新的视频、整段视频与带键鼠图标的版本。终端预览使用 ANSI 半块字符画，不是完整渲染器；终端高度不足或非 TTY 环境下会自动关闭，因此「终端能玩」与「高质量实时显示」要分开理解。

![交互关键帧：初始状态与后续块对比](assets/world-models-20261203/media/frames-interact.png)

图 1 展示动作改变轨迹后的关键帧。三个面板均为油画/印象派笔触质感：雪地、顶部带木杆且覆雪的锥形干草垛、两侧光秃的树、远处蓝色山丘与偏淡的天空；这些元素在跨块生成中保持可辨识的连续性，同时视角与位置随动作变化。该图是定性证据，说明动作条件确实进入生成过程；它不衡量长时程一致性，也不能证明所有动作组合都同样稳定。

代表视频可直接打开 [demo-33f-smoke.mp4](assets/world-models-20261203/media/demo-33f-smoke.mp4)。归档的 21 帧 latent 冒烟为 81 帧 / 6.75 秒，33 帧 latent 冒烟为 129 帧 / 10.75 秒，两者均为 640×352、12 fps。这里「21 帧」与「33 帧」指 latent 帧数，真实输出帧数包含首帧并按 VAE 时间压缩展开，不能把二者混为同一计数。

### 5.2 动作响应与门禁

仅看到视频变化还不足以证明是动作起作用，随机采样、种子漂移或后处理也可能造成差异。本轮设置了动作门禁：在同一初始图、同一 seed 下，对 4 个动作两两比较输出视频，得到 mean|diff| 为 29.5–44.6，量纲为 0–255。不同动作产生了足够大的像素轨迹差异，降低了「同一视频改名」的风险。

这一门禁有明确边界。它证明当前输入动作会改变输出，不证明每个动作的语义都正确，也不证明模型对物理因果有显式表示。像素差异还可能包含风格、纹理和光照变化。因此，动作门禁适合作为生成链路的下限检查，应与动作控制评分和人工观看联合使用，不能单独作为世界模型能力评分。

### 5.3 冷启动、热态与显存

首轮运行 VAE decoder 使用上游 `max-autotune-no-cudagraphs`，7 个 block 的耗时从 265 秒逐步降到 17 秒，总计 6 分 11 秒，其中冷编译约 4 分钟。切换为 `default` 后仍有温热阶段：下一轮前几块约 26.8、22、12.4 秒，随后快速下降。热态复现的 block 耗时约为 3.31、3.26、2.33、1.90、1.66、1.52、1.44 秒；33 latent 帧轮次为 11 block 共 17 秒，稳态约 1.29–1.38 秒/block。

后续在 2026-11-21 的性能画像中，交互路径稳态约 1.24 秒/block，三轮复现一致。每 block 12 真实帧，对应每秒生成约 9.6 帧视频。这里的 fps 是生成吞吐，不是终端交互刷新率，也不包含冷启动。若以 12 fps 视频播放速度作为实时门槛，即每 block 1.0 秒的预算，当前 1.24 秒/block 超出约 24%；按吞吐口径，9.6 fps 对 12 fps 约差 1.25 倍，即吞吐低约 20%。两种口径同源、结论一致，所以本报告不写「实时 12 fps」。

热态 profiling 的块 3 墙钟约 1,239 ms，CUDA 占用与墙钟接近，说明该场景主要受 GPU 限制。VAE 解码约 434 ms，占 35%；DiT 四次前向约 800 ms，占 65%。推理峰值显存约 16 GB / 24 GB，为更长上下文或更高分辨率留下一定空间，但本轮没有实测这些扩展配置，不能据此承诺其一定可运行。

### 5.4 已排除的瓶颈与未做的优化

早期怀疑 `flex_attention` 编译可能改善交互速度，但 profiler 中只有 `aten::_flash_attention_forward`，没有 flex 调用。原因是非流式分支才走 flex，交互热路径使用 sink/eviction 滑窗缓存与常规 attention。这个否证结果避免了继续在无效方向投入时间。当前剩余杠杆包括半分辨率、cudagraphs 或源码编译 FlashAttention，但都可能改变画质、显存或维护成本，本轮未实施，也未给出收益估算。

综合看，交互部分完成的是「可操作、可观察、可计时」的验证。它适合继续作为微调与评测的生成入口，但还不是面向终端用户的完善产品：启动成本、速度、动作稳定性与异常恢复都仍有改进空间。

## 六、LoRA 微调

### 6.1 目的与实验设计

LoRA 冒烟的目的不是训练一个完成品，而是验证三件事：24 GB 显存能否承载该模型的低秩微调；训练损失是否真的下降；adapter 合并后能否回到推理入口并产生可观察变化。实验对象是交互入口同款蒸馏 checkpoint `base_distilled_model/base_distill.safetensors`，训练组使用 18 张卡牌插画、15 latent 帧、rank 8、alpha 16、学习率 1e-4、seed 42，共 40 步。

对照组只把学习率设为 0，其余配置保持一致。它用于排除优化器状态漂移或样本顺序造成的表面下降。由于两组使用相同 seed 和样本，初始 loss 相同；但这不是多 seed 统计实验，不能据此估计训练方差。40 步约 172 秒，约 4.3 秒/步，包含 backward；训练峰值显存为 5.79 GiB，表明当前短片段 LoRA 配置有明显余量，但不代表增加帧数、分辨率或 rank 后仍保持同样余量。

训练集实际为 18 张图像：17 张角色插画与 1 张 `works-fox.png`。本仓库公开其中 17 张角色图与生成脚本，见 [assets/lora-training/](../assets/lora-training/)；`works-fox.png` 未公开，原因是它的风格参考来源没有本地记录。因此第三方只能复现 18 张输入中的 17 张，LoRA 的 A/B 结果不能被完全复现。

### 6.2 Loss 与对照组

![训练组与 lr=0 对照组的逐步 loss](assets/world-models-20261203/figures/lora-loss.svg)

图 2 的 80 个标记来自 [lora-smoke-train.json](assets/world-models-20261203/logs/lora-smoke-train.json) 与 [lora-control-train.json](assets/world-models-20261203/logs/lora-control-train.json)。训练组前 10 步平均 loss 为 0.0593，后 10 步为 0.0378，约下降 36%；`lr=0` 对照组前 10 步为 0.0624，后 10 步为 0.0843，约上升 35%。逐步曲线存在尖峰，例如训练组第 38 步 loss 为 0.1467，不能把下降趋势描述成单调改善。

这组结果支持「在当前样本与优化设置下，参数更新导致了训练目标下降」。它不证明风格迁移完成，也不证明下游指标会提高。尤其训练集只有 18 张图，模型可能在小样本上快速拟合纹理或颜色，却损害原始动作条件、场景一致性或其他视觉质量。训练 loss 与评测指标在这里回答不同问题，必须分别报告。

### 6.3 合并与推理一致性

冒烟之后，adapter 被合并为普通 checkpoint，产物包含 1,114 个 tensor，key 布局与 base 逐键一致。合并语义为 `weight = base + (alpha/r) * (B @ A)`，推理侧无需加载 LoRA 专用接口。脚本内置 key 校验，不一致即非零退出；测试覆盖合并数学、adapter 存取往返和合并后无 LoRA 残留。这些检查降低「文件写出来了但没有正确生效」的风险。

base 与 merged 的磁盘 dtype 不同，但推理入口实际均加载为 `torch.bfloat16`。同图、同 seed、同动作序列 `w l;w;a j` 的 A/B 因此具有可比的运行精度。按 `tools/ab_compare.py` 的逐帧平均绝对差公式对归档的 `base-0000.mp4` 与 `lora-0000.mp4`（各 45 帧）重算：第 0 帧为 9.0，第 42 帧为 64.2，末帧（第 44 帧）为 66.3，45 帧均值为 37.6，均为 0–255 量纲。需要说明帧位口径：该脚本按 stride 3 打印采样点（`diffs[::3]`），最后一个打印点是第 42 帧的 64.2，而不是末帧；真实末帧是第 44 帧的 66.3。差值随步数放大，说明合并权重在自回归过程中持续影响后续帧，而不是仅改变输入图或首帧后处理。

![同图同动作的 base 与 LoRA 合并权重逐帧比较](assets/world-models-20261203/media/ab-compare.png)

图 3 可见局部对比与插画质地的变化方向，但这种描述是定性观察，不是受控风格评分。视频证据见 [base-0000.mp4](assets/world-models-20261203/media/base-0000.mp4) 与 [lora-0000.mp4](assets/world-models-20261203/media/lora-0000.mp4)，两段各 45 帧 / 3.75 秒。它们能帮助复跑者确认合并路径与动作序列，不能替代第七章的跨域评测。

### 6.4 结果边界

本章可以下的结论是：LoRA 训练链路、参数更新、合并与推理生效均得到验证，且在同一输入图、同一 seed、同一动作序列的短片段 A/B 中出现可见变化；该输入不属于 18 张卡牌训练图，也不属于 Minecraft 评测场景，因此训练域（卡牌插画）与评测域（Minecraft）不同。不能下的结论是：40 步已经完成画风迁移，或 LoRA 一定提升世界模型能力。第七章将显示，这些 A/B 变化没有转化为 Minecraft 子集 6 项指标上的明显改善。这不是两章之间的矛盾，而是训练目标、A/B 视觉观察与评测域指标之间的预期张力。

如果继续训练，应同时保留动作控制与场景一致性监控，并加入未参与训练的卡牌图像做定性检查。单纯延长步数可能加剧小样本过拟合；扩大数据、调整学习率和增加评估频率，应比「再跑一个更漂亮的 loss 数字」优先。

## 七、GameWorldScore 评测

### 7.1 协议子集与样本口径

GameWorldScore 位于上游 `Matrix-Game-1/GameWorldScore/`，不是 Matrix-Game-2 目录。本轮使用其 GameWorld 模式评测 6 个可用维度。每个 checkpoint 生成 91 段恒定动作视频，即 7×13 的适配子集（13 个 universal 动作 × 7 张初始图）；另生成 56 段 mirror 视频，即 8 个序列 × 7 张图。base 与 merged 两组跨目录去重后共 294 段唯一评测视频，每段 45 帧 / 3.75 秒，640×352、12 fps。

磁盘 MP4 总数为 476，因为 mirror 目录额外包含了动作视频的拷贝。计数时应区分「唯一视频」「每个 checkpoint 的视频数」和「磁盘文件数」，否则容易把重复拷贝当成新增样本。13 个动作来自 Matrix-Game 2.0 的 4 键与 2 轴输入能力，覆盖前进、左右、前左、前右、相机左右及键轴组合；官方协议中的 jump、attack、back 等动作没有对应输入通道，未纳入本轮可评动作集。

官方全协议是 32 图 × 76 动作，加 32 × 8 mirror，本轮没有运行。7 张图来自两个场景，`forest/00` 为 jpg，被脚本的 `.png` 过滤器跳过。因此当前结果属于适配子集：它能检验闭环和相对变化，不能代表官方全量成绩，也不能直接与不同协议下的 leaderboard 分数混排。

### 7.2 动作门与评测完整性

在正式评分前，同图同 seed 的 4 个动作两两比较得到 mean|diff| 29.5–44.6（0–255），确认恒定动作确实驱动不同轨迹。评分使用修补过的 [bench_full_info.json](assets/world-models-20261203/logs/bench_full_info.json)，避免官方模板缺少 `temporal_consistency` 与 `action_control` 导致空视频列表；IDM 依赖通过 `PYTHONPATH` 补齐。修补针对输入完整性，不修改评分公式。

2026-12-03 的归档重建读取 6 个 `*_eval_results.json`：4 个视觉/动作 arm 各 91 段，2 个 scenario arm 各 56 段。每个视频保留 `video_path` 与分数字段。重建值与 [historical-baseline.json](assets/world-models-20261203/logs/historical-baseline.json) 在 4 位小数下 7/7 一致；后者是项目维护者转录的历史聚合表，不是新的原始运行。正式重建日志为 [eval-rebuild.log](assets/world-models-20261203/logs/eval-rebuild.log)，终态为 `EVAL_ALL_DONE 22:56:00`。

### 7.3 六维度结果

| 指标 | base | merged | merged−base |
|:--|--:|--:|--:|
| `temporal_consistency` | 0.9694 | 0.9698 | +0.0004 |
| `aesthetic_quality` | 0.5360 | 0.5362 | +0.0002 |
| `imaging_quality` | 0.6640 | 0.6642 | +0.0002 |
| `motion_smoothness` | 0.9782 | 0.9786 | +0.0004 |
| `scenario_consistency` | 0.8673 | 0.8695 | +0.0021 |
| `action_control` keyboard | 0.9876 | 0.9872 | -0.0004 |
| `action_control` camera | 0.9423 | 0.9443 | +0.0020 |

`scenario_consistency` 的精确差为 0.002144135814，按 4 位小数为 +0.0021，不是 +0.0022。7 个读数中 6 个略微上升、keyboard 略微下降，但变化幅度很小。单 seed、单次子集、无重复实验、无显著性检验，意味着这些差异可能受到样本、种子和评测实现波动影响，不能解释为能力提升。

![base 与 merged 的指标差](assets/world-models-20261203/figures/metric-delta.svg)

图 4 将 7 个差值放在同一视图，便于检查方向与量级，而不是只看小数点后的表面增长。最大差值为 scenario 的 +0.0021，最小为多个指标的 +0.0002 或 keyboard 的 -0.0004。没有统计区间时，不宜把排序写成稳定的性能优势。

动作控制分数较高，说明模型确实在跟随键盘与相机条件。但该指标测试的是当前动作与生成轨迹之间的对应关系，不覆盖长时程记忆、物体持久性、组合泛化或物理合理性。将 0.94–0.99 解读为通用世界建模能力，会明显超出评测协议。

### 7.4 跨域 A/B 与未测维度

benchmark 的代表帧对比见下图。base 与 merged 使用相同评测动作和初始图，便于观察合并权重在 Minecraft 域上的变化。与第 6.3 节同一输入图、同一 seed、同一动作序列的 A/B 不同（该 A/B 的输入是上游 `demo_images/universal/0000.png`，一幅油画质感的风景画，既不是 18 张卡牌训练图之一，也不是 Minecraft 评测场景），这里的任务是检查微小改动是否跨域带来可测量影响；当前答案是没有观察到明显指标变化。

![benchmark 同动作 base 与 merged 代表帧](assets/world-models-20261203/media/bench-ab-frames.png)

视频证据包括 forward 动作的 [bench-base-forward.mp4](assets/world-models-20261203/media/bench-base-forward.mp4) 与 [bench-merged-forward.mp4](assets/world-models-20261203/media/bench-merged-forward.mp4)，以及 mirror 序列的 [bench-base-mirror.mp4](assets/world-models-20261203/media/bench-base-mirror.mp4) 与 [bench-merged-mirror.mp4](assets/world-models-20261203/media/bench-merged-mirror.mp4)。这些片段用于复核轨迹与视觉差异，不用于挑选「最好看」的样本替代总体分数。

`object_consistency` 未跑通，原因有三层。vendored Eigen 缺少 `Eigen/Core`，需要完整 Eigen；老 CUDA 扩展通过 `.type()` 取 dtype，torch 2.14 不再接受，报 `no suitable conversion function from const at::DeprecatedTypeProperties`；`torch_scatter` 没有 torch 2.14.1 对应轮子，cu130、cu128 与无 flavor 均不可得。这些已观察到的阻塞属于依赖与源代码兼容问题，不是单靠修改配置标志就能排除的；它们也不是模型得了低分，而是当前环境无法完成该维度，必须记为「未测」。

综合本章，40 步 LoRA 的阴性结果只能表述为：在当前剂量、数据与评测子集下，未观察到明显指标变化。它既不证明 LoRA 方法无效，也不证明更长训练一定有效；它说明下一步需要更严格的协议与重复实验来区分真实效应和噪声。

## 八、限制、复现与证据索引

### 8.1 限制清单

1. **协议限制**：只运行 7 图、13 动作的适配子集，未运行官方 32 图 × 76 动作全协议；6/7 维度可用，`object_consistency` 未测。
2. **统计限制**：单 seed、单次子集、无重复实验、无显著性检验；-0.0004–+0.0021 的差值不能作为提升证据。
3. **训练限制**：40 步冒烟、18 张图、15 latent 帧；loss 下降与视觉变化不证明风格迁移完成，也不代表更长训练一定有效。本仓只公开其中 17 张角色图与生成脚本，`works-fox.png` 未公开（风格参考来源未记录），因此 A/B 不能被第三方完全复现。
4. **泛化限制**：LoRA 训练域为卡牌插画，评测域为 Minecraft；没有跨游戏、跨场景或长时程泛化评估。
5. **性能限制**：热态约 9.6 fps 生成速度，未达到 12 fps 实时播放；冷启动与 VAE 编译成本另计。
6. **评测实现限制**：上游模板缺少两个维度，IDM 需要额外路径；当前结果依赖修补后的输入清单，不能声称未修改环境下的官方端到端复现。
7. **证据限制**：历史聚合基线是项目维护者转录，不是原始输出；宿主不可变性探针验证 overlay 机制，不回溯证明早期运行未写宿主。
8. **工程适配边界**：SDPA 回退针对当前 batch=1、等长调用；训练 compile 只解决已验证的非流式路径，不保证任意配置兼容。

### 8.2 后续优先级

| 优先级 | 建议 | 完成标准 |
|:--|:--|:--|
| P0 | 修复 `object_consistency`：补完整 Eigen、适配旧 CUDA 扩展、解决 `torch_scatter` | 同一测试视频得到可复现分数，保留失败日志与依赖版本 |
| P0 | 固定子集协议并做多 seed 重复 | 至少报告均值、标准差与逐视频配对差异，不靠单次小数差判断 |
| P1 | 扩大 LoRA 数据与训练剂量 | 留出同域验证图，同时监控动作控制、场景一致性与过拟合 |
| P1 | 扩大动作与初始图覆盖 | 优先覆盖模型实际支持的输入通道，再评估全协议成本 |
| P2 | 性能优化 | 分别测量半分辨率、cudagraphs 等方案的吞吐、画质与显存，不预设收益 |
| P2 | 探索 Oasis 500M 或 DIAMOND | 先复核仓库、权重与许可的当前状态，再决定是否投入 |

P0 的目标是提高结论可信度，而不是追求更高的单个分数。P1 只有在评测可重复后才值得扩大训练投入。P2 属于新的探索分支，不应阻塞当前闭环的归档与使用。

### 8.3 复现路径与命令

以下命令在原始实验工作目录执行，用于说明原始实验入口。本次公开整理未再生成数据、视频或图表；评测 JSON 与图表已于 2026-12-03 重建并归档。运行脚本会 `cd` 到 `upstream/Matrix-Game-2`，因此输入、checkpoint 与输出路径使用绝对路径；下面通过环境变量构造这些路径。

```bash
export WORLDLAB_ROOT="$PWD"
export WORLDLAB_UPSTREAM="$WORLDLAB_ROOT/upstream"
WORLDLAB_IMAGES=(
  "$WORLDLAB_ROOT/training-images/a.png"
  "$WORLDLAB_ROOT/training-images/b.png"
)
export WORLDLAB_BASE="$WORLDLAB_ROOT/models/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors"
export WORLDLAB_MERGED="$WORLDLAB_ROOT/models/Matrix-Game-2.0/lora_card_style/merged.safetensors"

# 环境与硬件核查
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -c 'import sys, torch, torchvision, triton, transformers, diffusers; print(sys.version); print(torch.__version__, torchvision.__version__, triton.__version__, transformers.__version__, diffusers.__version__)'
.venv-bench/bin/python -c 'import sys, torch; print(sys.version); print(torch.__version__)'

# 交互与速度复跑
bash tools/run-inference.sh 21 "$WORLDLAB_UPSTREAM/Matrix-Game-2/demo_images/universal/0000.png" "$WORLDLAB_BASE"
.venv/bin/python tools/run_interactive.py --image "$WORLDLAB_UPSTREAM/Matrix-Game-2/demo_images/universal/0000.png" --frames 12
.venv/bin/python tools/run_interactive.py --frames 12 --scripted "w l;w;a j;d i"

# LoRA 冒烟与零学习率对照
bash tools/run-lora-smoke.sh --steps 40 --images "${WORLDLAB_IMAGES[@]}"
bash tools/run-lora-smoke.sh --steps 40 --lr 0 --images "${WORLDLAB_IMAGES[@]}" --out outputs/lora-control
.venv/bin/python tools/merge_lora.py

# 合并权重的同图同动作 A/B
.venv/bin/python tools/run_interactive.py --checkpoint "$WORLDLAB_BASE" --tag base --scripted "w l;w;a j"
.venv/bin/python tools/run_interactive.py --checkpoint "$WORLDLAB_MERGED" --tag lora --scripted "w l;w;a j"
.venv/bin/python tools/ab_compare.py

# 生成 base/merged 评测子集与 mirror 视频
bash tools/run-bench-compare.sh

# 过滤 mirror 并运行 6 个可用维度
bash tools/run-eval-compare.sh
```

原始正式评测通过 Bubblewrap overlay 运行 `bash tools/run-eval-compare.sh`。以下命令在原始实验工作目录执行，外层仅增加只读沙箱；`WORLDLAB_TMP` 用于接收结果与日志：

```bash
export WORLDLAB_TMP="$(mktemp -d)"
export EVAL_OUT="$WORLDLAB_TMP/eval-compare"
export WORK_DIR="$WORLDLAB_ROOT/outputs"
bwrap \
  --ro-bind / / \
  --dev-bind /dev /dev \
  --overlay-src "$WORLDLAB_ROOT" \
  --tmp-overlay "$WORLDLAB_ROOT" \
  --bind "$WORLDLAB_TMP" "$WORLDLAB_TMP" \
  --chdir "$WORLDLAB_ROOT" \
  -- /bin/bash -c 'bash tools/run-eval-compare.sh' \
  > "$WORLDLAB_TMP/eval-rebuild.log" 2>&1
```

[host-immutability.txt](assets/world-models-20261203/logs/host-immutability.txt) 记录的是宿主不可变性探针命令与前后对照，不包含上面的完整评测命令。不要在未隔离的情况下直接运行会写 `outputs/` 的脚本，再声称宿主只读。首次失败日志也明确保留，供排查沙箱设备挂载问题。

### 8.4 资产与证据索引

| 类别 | 资产 | 用途 |
|:--|:--|:--|
| 交互 | [frames-interact.png](assets/world-models-20261203/media/frames-interact.png)、[demo-33f-smoke.mp4](assets/world-models-20261203/media/demo-33f-smoke.mp4) | 关键帧与代表视频 |
| 训练 | [lora-loss.svg](assets/world-models-20261203/figures/lora-loss.svg)、[lora-smoke-train.json](assets/world-models-20261203/logs/lora-smoke-train.json)、[lora-control-train.json](assets/world-models-20261203/logs/lora-control-train.json) | 训练曲线、逐步 loss、显存与参数 |
| 同图同动作 A/B | [ab-compare.png](assets/world-models-20261203/media/ab-compare.png)、[base-0000.mp4](assets/world-models-20261203/media/base-0000.mp4)、[lora-0000.mp4](assets/world-models-20261203/media/lora-0000.mp4) | 合并权重的定性变化 |
| 评测 | [metric-delta.svg](assets/world-models-20261203/figures/metric-delta.svg)、[bench-ab-frames.png](assets/world-models-20261203/media/bench-ab-frames.png) | 指标差与跨域关键帧 |
| 评测视频 | [forward base](assets/world-models-20261203/media/bench-base-forward.mp4)、[forward merged](assets/world-models-20261203/media/bench-merged-forward.mp4)、[mirror base](assets/world-models-20261203/media/bench-base-mirror.mp4)、[mirror merged](assets/world-models-20261203/media/bench-merged-mirror.mp4) | 跨域动作与镜像序列 |
| 评测日志 | [eval-rebuild.log](assets/world-models-20261203/logs/eval-rebuild.log)、[bench_full_info.json](assets/world-models-20261203/logs/bench_full_info.json)、[historical-baseline.json](assets/world-models-20261203/logs/historical-baseline.json) | 运行终态、输入清单与历史对照 |
| 工程证据 | [worldlab-deviations.patch](assets/world-models-20261203/logs/worldlab-deviations.patch)、[host-immutability.txt](assets/world-models-20261203/logs/host-immutability.txt) | 补丁内容与只读隔离探针 |
| 图表复现 | [generate_figures.py](assets/world-models-20261203/figures/generate_figures.py) | 两张 SVG 的生成与视觉/数值自检脚本 |
| 完整性 | [manifest.json](assets/world-models-20261203/manifest.json)、[manifest.sha256](assets/world-models-20261203/manifest.sha256) | 资产来源、字节数、SHA-256 与清单校验和 |

逐视频结果位于 `assets/world-models-20261203/eval/`，按 `base-visual`、`merged-visual`、`base-action`、`merged-action`、`base-scenario`、`merged-scenario` 六个 arm 归档，每个 arm 保留 `*_eval_results.json` 与 `*_full_info.json`。manifest 排除自身与外部校验和的自哈希循环，`manifest.json` 的 SHA-256 由 `manifest.sha256` 记录。复跑后如果新增资产，应重新生成清单，而不是手工改分数。

### 8.5 收尾判定

本轮完成了从候选调研到可交互、可微调、可评测闭环的搭建，并留下可检查的资产链。它没有完成官方全协议、第七维度、长时程能力验证或统计意义上的提升证明。后续工作应在当前闭环上增量推进，先把评测做完整、做可重复，再讨论更大规模训练与性能优化。这样既保留已经获得的工程收益，也避免把一次冒烟运行写成超出证据的结论。
