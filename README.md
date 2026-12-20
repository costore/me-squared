# Me Squared

用照片在本地重建高清静态三维头像，生成可编辑的 Blender 模型、4K 贴图、GLB、转台视频和原照对比图。

## 快速使用指南

1. 把同一个人的照片放进项目根目录的 `assets/`。建议用一张清晰的正面照，再补充左、右斜侧照各一张。
2. 在项目根目录打开 **Codex**，复制并发送下面这句话。

```text
$me-squared 使用 assets 下的照片，构建高清数字人，持续 RSI 优化直到质量收敛。
```

Codex 会分析照片、重建头像，并将同机位渲染与原照对比，持续优化各个部位。默认不设固定总轮数。一个方向连续 5 轮无明显提升时，切换到下一方向并保留历史最优版。所有计划方向都达到这一条件后，进入最终验收。

首次重建会联网下载依赖、Blender 和公共模型权重，建议预留至少 **150 GiB** 磁盘空间。

## 查看结果

重建完成后，用浏览器打开本次重建工作区中的 `reports/index.html`，查看完整报告。

| 文件（相对于工作区根目录） | 用途 |
| --- | --- |
| `outputs/comparison.png` | 对照原照与渲染效果 |
| `outputs/videos/turntable.mp4` | 从不同角度查看头像 |
| `outputs/digital_human.blend` | 在 Blender 中打开和编辑 |
| `outputs/digital_human_sculpt.blend` | 检查高精度雕刻网格 |
| `textures/final/manifest.json` | 核对发布贴图及来源 |
| `outputs/digital_human.glb` | 导入支持 glTF 的查看器或应用 |

## 其他 Codex 指令

以下示例以 `runs/portrait` 为工作区。查询进度或续跑时，请换成实际的工作区路径。

```text
$me-squared 用 assets/ 中的照片新建 runs/portrait，先做照片分析，告诉我哪些视角可用。
$me-squared 只读查看 runs/portrait 的进度、入选版本和交付文件。
$me-squared 继续运行 runs/portrait 到 report，完成后列出生成的文件。
```

已有 `cross_scale` 基线时，可以直接在独立工作区优化。未指定方向时按基线实测区域制定计划，也可以指定顺序与总预算。

```text
$me-squared 以 runs/portrait 为基线，依次优化眼角反光、发际线、面颊肤色，总计最多 30 轮。若身份或局部细节退化，保留全局最优。
```

同机位候选、入选模型继承路径、独立棚拍和外层 RSI 分开计数。`mygirl` 的一次完整报告有 239 个同机位候选，其中 178 个在入选版的继承路径上，另有 58 组棚拍。每次重建的实际轮数取决于照片、实测增益和用户预算。

要查看已有实验的进展，可以在 Codex 中发送以下指令。

```text
$me-squared 只读查看 studies/portrait 中各优化方向的进展和全局最优版本。
```

实验历史与交付文件分开保存，假设和算法改动由当前 Codex 会话完成。具体步骤见[运行与复测手册](references/workflow.md)。

## 隐私与使用范围

`assets/`、`runs/` 和 `studies/` 可能包含个人照片、面部特征和模型，请勿公开上传。部分专项配置针对原始照片，换人后需要核对适用性。软件和模型来源见[第三方清单](pipeline/LICENSES.md)。
