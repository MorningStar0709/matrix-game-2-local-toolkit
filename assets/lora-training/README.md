# LoRA 训练图（公开子集）

本目录公开 LoRA 冒烟训练实际使用的 18 张训练图中的 17 张角色插画，以及生成这 17 张图的脚本。

## 与原始训练集的关系

- 原始训练集共 18 张：17 张角色插画 + 1 张 `works-fox.png`（训练日志见 `docs/closure-report.md` 第六章）。
- 本仓库公开 17 张角色插画与生成脚本 `generate-assets.mjs`。
- `works-fox.png` **未公开**：它由图像模型生成，风格参考来源没有本地记录，公开它无法给出可核查的来源说明。
- 因此第三方只能复现 18 张输入中的 17 张，**LoRA 的 A/B 结果不能被完全复现**。

## 文件

| 路径 | 说明 |
|:--|:--|
| `characters/*.png` | 17 张 360×360 RGBA 角色插画 |
| `generate-assets.mjs` | 生成上述 17 张图的纯 JS 脚本（SDF + 光线步进，自带 PNG 编码），无第三方依赖 |
| `SHA256SUMS` | 17 张图与脚本的 SHA-256 清单 |

## 校验

```bash
cd assets/lora-training && sha256sum -c SHA256SUMS
```

## 重新生成

```bash
node assets/lora-training/generate-assets.mjs
```

脚本会在同级 `characters/` 下写出 17 张 PNG，并额外写出 `characters/rig-anchors.json`（原始卡牌站点的脸部锚点，LoRA 训练不使用）。运行会覆盖 `characters/` 中的同名 PNG。

已验证（node v24.24.0）：脚本输出与本目录公开的 17 张图**像素完全一致**（逐像素最大差为 0）。其中 5 张字节完全一致，其余 12 张仅 PNG `IDAT` 的 deflate 字节不同（解压后的扫描线完全一致），因此重新生成后 `SHA256SUMS` 中这 12 项会变化，图像内容不变。

## 脚本相对原始版本的偏离

公开前对脚本做了 3 处最小改动，均不改变渲染结果：

1. 输出目录由「脚本上级目录下的 `assets/characters`」改为脚本同级的 `characters/`，以匹配本目录布局。
2. 删除一处注释里的内部项目名。
3. 将另一处注释中引用的内部配置标识符替换为中性描述。

## 训练用法

```bash
make train IMAGES="assets/lora-training/characters/*.png"
```

## 已知边界

- 原始训练输入所在的私有站点目录已不存在，本次公开的字节取自现存副本，**无法证明与训练时读取的字节完全一致**；已验证的是公开字节与当前脚本输出像素一致。
- 训练集缺少 1 张未公开图像（见上），A/B 不可完全复现。
