# 从照片到可复核的数字人头像

在 `me-squared/` 运行下面的命令。命令行使用 Linux、Bash 和 Python 3.11 以上版本。要用 Codex，在本目录打开新会话，输入 `$me-squared 查看 ../mygirl 的进度和最优版本，只读`。只用命令行时无需登录 Codex。

## 查看已有结果

```bash
./me --help
./me status ../mygirl
./me rsi status studies/portrait
```

第三条适用于已经创建的实验。路径可用绝对路径。状态按 `checkpoints/stages.json` 中连续完成的阶段读取，遇到未完成阶段时忽略旧的下游记录。核对跨分辨率选择记录的摘要。状态查询不会重新渲染，也不会逐文件重新验收整个工程。`pending` 为空仅表示没有读到未完成记录，不能据此认定已完成全部阶段。最终还要核对 `last_completed`、`selected`、`delivered` 与 `artifacts`。

### 怎样统计迭代

`./me status RUN` 的 `iterations` 只列出已完成阶段能够证明的数字。最终报告使用已登记的 `reports/iterations.csv`，按 `accepted` 统计局部接受与淘汰，按 `selected` 统计入选版的继承路径。

| 字段 | mygirl 的一次运行 | 含义 |
|---|---:|---|
| `initial_feedback` | 9 | 初始同机位搜索，包含初版 |
| `same_view` | 239 | 同机位候选总数，含初始搜索和后续专项 |
| `accepted` / `rejected` | 181 / 58 | 候选局部判定 |
| `lineage` | 178 | 入选版沿 parent 路径继承的版本，可能包含未通过的中间输入 |
| `studio` | 58 | 独立棚拍设置，使用另一套评分 |

这次交付的是 `p234_canthus`。编号会跳号，分支也可能使用不同命名。外层实验轮数单独读 `./me rsi status STUDY --brief` 的 `rounds`，不把表中的数字相加或设成目标。

## 新建和续跑

把同一个人的照片放进当前工作目录的 `assets/`，然后在 Codex 中输入 `$me-squared 构建我的数字人`。在 `me-squared/` 内运行时读取 `me-squared/assets/`。也可以在原工程根目录执行 `./me-squared/me init me-squared/runs/portrait --reuse .`，直接读取原工程的 `assets/`。

```bash
./me init runs/portrait --reuse ../mygirl
./me run runs/portrait --list
./me run runs/portrait --offline --to photos
./me run runs/portrait --offline --to relief
./me status runs/portrait
```

- 默认递归扫描 `./assets/`。目录缺失或没有支持的图片时会提示路径并停止。用 `--input` 可以指定其他照片文件或目录。初始化把照片复制到私有工作区，续跑沿用这份副本。换照片要新建目录。
- `--reuse ../mygirl` 适用于当前已准备好的原工程。它通过符号链接共用 `.venv`、`.tools`、`models` 以及已有的 ICT、毛孔数据压缩包，并强制离线。链接指向可写资源，避免并发更新这些依赖。不要删除被复用的目录。
- 新机器用 `./me init runs/new --input /path/to/photos`，再用 `./me run runs/new --to photos`。首次准备依赖需要 Linux x86-64、uv、curl、tar、XZ、Blender 系统库及联网下载，项目用锁文件建立 Python 3.11 环境。参见[软件与权重清单](../pipeline/LICENSES.md)。离线缺少资源时先准备完整环境。完整流程建议预留至少 150 GiB，实验和归档额外占用空间。
- 阶段依次包含照片分析 `photos`、形状拟合 `fit`、轮廓 `contour`、几何细化 `relief`、初步反馈 `feedback`、两档复测 `cross_scale`、装配 `assembly` 与报告 `report`。省略 `--to` 会运行全流程。流水线自动核对缓存并续跑。进度日志位于 RUN 的 `reports/logs/`。
- `pipeline/` 是源码快照。个人照片、权重、私有标注目录和历史产物另存。原项目有针对特定照片的局部配置，换人时核对照片摘要和观察区域，跳过缺少适用依据的实验。完整复现旧版还需要原输入、私有标注及依赖。没有观测支持的侧面、后脑和遮挡区域只能推断。

## 让 Codex 做多方向 RSI

在 Codex 中明确要求构建和优化时，当前会话负责检查同机位差异、提出假设、实现改动、复测和归档。命令行管理证据和方向切换，不会在会话结束后自行调用模型。

### 选择方向与预算

内层 `scripts/feedback.py` 仍按 `configs/pipeline.json` 做初步搜索，默认最多 9 轮、180 分钟，耐心值 2，最小改善 0.003。后续专项分别验证几何、皮肤、毛发、眼唇和光照。完成 `cross_scale` 后才能建立外层实验基线。

```bash
./me run runs/portrait --to cross_scale
./me rsi start studies/portrait runs/portrait
./me rsi status studies/portrait --brief
```

默认先改善脸型与五官比例，再将基线 `metrics.json` 里有有效测量的部位按 ΔE76 从大到小排列。眼镜和胡须还要有已登记的配件或毛发证据。该顺序在建立基线时固定，色差只用于排序。用户指定方向时，改用下列启动命令。单个 `--focus` 仅优化一个方向，重复该选项可指定顺序。

```bash
./me rsi start studies/detail runs/portrait --focus "眼角反光" --focus "发际线密度" --focus "面颊肤色"
```

默认没有固定的总轮数。用户明确限制轮数时在启动命令加 `--budget N`，所有方向共用 N 轮，不含基线。旧实验沿用原始预算和方向。每轮归档可能占用数百 MiB，长任务应检查剩余空间。

### 验证一项改动

1. 先读 `next_focus` 和 `best_folder`，从全局最优源码与参数出发。已有独立实验 RUN 可复用有效缓存。要从归档恢复源码时，用 `./me init runs/trial --reuse ../mygirl --from-round studies/portrait/000000`，将最后的目录换成实际 `best_folder`。核对照片摘要。恢复不会复制旧人物数据，直接复现原工程还可能需要该人专用标注。
2. 根据差异图和指标提出一项可验证的假设。查 `scripts/pipeline.py`、对应专项模块、`scripts/native_pass.py` 和 `scripts/revision.py`。改动须包含在阶段签名内。保持机位、种子、评测程序、权重和阈值一致。先运行相关测试和局部复核。
3. 局部通过后执行 `./me run runs/trial --to cross_scale`。检查真实 Cycles 渲染与原照的同机位对比。将下面的方向和 VERSION 替换为实际值。局部淘汰也应明确指定本轮的候选，避免重复登记旧入选版。出现视觉退化时加 `--veto "具体原因"`。

```bash
./me rsi record studies/portrait runs/trial --focus "脸型与五官比例" --version VERSION --hypothesis "按斜侧轮廓残差调整下颌曲线，预期轮廓误差下降，复核正面脸宽" --brief
./me rsi status studies/portrait --brief
```

### 读取结果并继续

- `latest` 给出刚登记的方向、假设与判定。省略 `--brief` 可查看完整 `history`。每轮保留 `record.json`、登记时的源码和参数、模型、渲染、对比图及实测证据。旧工程登记时的源码可能晚于渲染。
- 局部通过的候选必须在 `capture_review` 和 `cross_scale` 两档复测。两档取共同编号的扰动样本，分别计算相对全局最优的损失改善中位数，再按配置加权。当前配置至少 11 组，容差 0.00073，晋级阈值 0.0011。回退超限、未通过入围条件或视觉否决均保留全局最优。原流水线选择器可在容差内选较新版。
- 只有 `improved` 更新 `best_round`、`best_folder` 和 `best`，并清零当前方向的 `stalled`。局部淘汰、持平、改善不足、退化和否决均计一次未提升。缺少证据、重复渲染、运行错误和方向不匹配不会消耗轮数。
- `directions` 记录各方向的轮数、晋级次数、停滞次数和状态。连续 5 轮无明显提升，该方向进入 `plateau`。还有方向时 `stop` 为空，`next_focus` 自动切换，新的 `stalled` 从 0 开始。下一轮仍用同一个 `best_folder`。登记命令中的 `--focus` 可校验当前方向。
- 顶层 `stop=plateau` 表示所有计划方向均已停滞，`stop=round_budget` 表示总预算耗尽。结束时 `next_focus` 为空。用户要求停止或证据无法可靠比较时暂停。恢复前先读状态，保留已有历史。

## 验证和交付

```bash
python3 -B -m unittest discover -s tests -v
./me run runs/portrait --to report
./me status runs/portrait
```

实验记录不会改写原流水线交付。交付前选择与全局最优一致的 RUN，核对复测入选版。第一条只测试封装和迭代逻辑，无需照片或权重。原算法测试在已准备好的 RUN 里用 `.venv/bin/python -m pytest -q tests` 执行，部分测试依赖原项目的本地标注和中间结果。交付时按实际存在的文件列出 `outputs/digital_human.blend`、`outputs/digital_human_sculpt.blend`、`textures/final/manifest.json`、`outputs/digital_human.glb`、`outputs/videos/turntable.mp4`、`outputs/comparison.png` 和 `reports/index.html`。当前重建主流程产出静态头像，实时口型与动作驱动需单独验收。
