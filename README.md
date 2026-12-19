# MyGirl · 本地三维人像重建

用一张清晰的单人正面照在本机拟合可编辑的 Blender 头部。也可以放入同一人的多个视角。项目面向 **Linux x86_64**，可用 CPU 运行。照片、标注、历史模型和渲染结果均由使用者在本地保存。

## 快速开始

在项目根目录运行。源码版首次启动需要联网下载 Python 环境、Blender 和公开模型，后续专项模块按需下载其他权重。请确保能访问 PyPI、GitHub、Blender、Google 模型存储和相关模型站点。

Ubuntu 24.04 / 26.04 上缺少系统依赖时，可执行以下命令。已安装的组件可以复用。

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl tar gzip xz-utils python3 python3-venv \
  libstdc++6 libgomp1 libatomic1 libgl1 libegl1 libgles2 libglib2.0-0t64 \
  libx11-6 libxext6 libxrender1 libxfixes3 libxi6 libxkbcommon0 libsm6 libice6 \
  fonts-dejavu-core fonts-noto-cjk-extra
```

Ubuntu 22.04 上将 `libglib2.0-0t64` 换成 `libglib2.0-0`。若需额外的 Khronos GLB 校验，可安装 Node.js 和 npm。基础建模无需系统安装 Blender 或显卡专用 Python 环境。

```bash
bash run_pipeline.sh --setup
cp "/path/to/new-photo.jpg" assets/
bash run_pipeline.sh --to relief
```

把上面的路径替换为你自己的照片路径。`--setup` 会创建输入目录并检查基础模型、Python 和 Cycles 试渲染。系统没有 uv 时，入口用 python3-venv 把 uv 安装在本项目的 `.tools/uv/` 下。后续按锁文件安装 Python 3.11 环境。下载中断时可重试原命令，已校验的资源会复用。日志位于 `reports/logs/`。

**先查看** `checkpoints/03_relief/clay.png`，再用 Blender 打开 `checkpoints/03_relief/head.blend`。这是可编辑的头部几何初稿。可用包内的 Blender 打开它。

```bash
.tools/blender checkpoints/03_relief/head.blend
```

## 继续建模

| 命令 | 作用 |
| --- | --- |
| `bash run_pipeline.sh --list` | 列出所有处理阶段，无需照片 |
| `bash run_pipeline.sh --to photos` | 只做运行环境和照片检查，阅读 `reports/photo_analysis.md` |
| `bash run_pipeline.sh --to relief` | 生成三轮几何拟合及对应的 Cycles 预览 |
| `bash run_pipeline.sh --to feedback` | 继续细分、烘焙、五官、毛发和初轮渲染对照，结果在 `checkpoints/feedback/round_*/` |
| `bash run_pipeline.sh` | 尝试完整优化与最终交付，通过各阶段验证后写入 `outputs/`、`textures/` 和 `reports/` |
| `PORTRAIT_DEVICE=CPU bash run_pipeline.sh --to relief` | 强制 Cycles 使用 CPU，适合无可用 HIP 设备的机器 |

- 建议先用一张对焦清楚、光线均匀、脸部无遮挡的原图。支持 JPG、PNG、HEIC、WebP 等，输入文件应直接复制到 `assets/`，程序递归读取并跳过符号链接。同一目录只放一个人的照片。
- 更换人物时，建议在另一个空目录重新解压或克隆，并只放新照片。也可把旧照片移出 `assets/`，使用独立的 `PORTRAIT_RUN_DIR` 保存新结果。切换输出目录不会改变输入目录。
- 同一项目重复相同命令时会校验并复用已完成阶段。不要同时向同一结果目录写入。`--from` 会归档指定阶段及其下游已有的受管产物并重算。
- 高分辨率贴图、多轮光照实验和逐帧渲染需要大量时间和空间。完整流程建议额外预留至少 150 GiB，另为历史归档留空间。单张照片无法确定侧脸、后脑或真实毫米尺度。程序会根据统计模板补全不可见部分。
- 部分精修模块针对特定参考图开发，尤其是眼镜、发型、胡须和光照。缺少对应图片的测量、私有标注或有效拟合时，相关环节可能跳过，或在质量检查时停止。请根据日志为新照片单独调整。不要把旧人物的标注、身份参数或检查点套用到新人像上。
- 默认尝试 Cycles HIP 并支持 CPU 回退。可用 `PORTRAIT_TORCH_PYTHON` 指定已准备好的 PyTorch 解释器，用 `PORTRAIT_BLENDER` 指定兼容的 Blender 4.5。若要在新照片上自动迭代，`prompt.txt` 提供了任务说明示例，`requirement.txt` 保留最初的需求。

## 复用下载缓存

`--setup` 准备基础重建所需的资产。运行过相应阶段并且本地缓存完整时，可用 `bash run_pipeline.sh --offline --to relief` 禁用下载。完整优化会按需获取其他模型，首次使用这些阶段需要网络连接。请保留 `.cache/ict.zip`、`.tools/`、`.venv/` 和 `models/`。这些运行文件都在 Git 忽略列表中。

## 测试和发布

完成基础准备后，可在没有私人数据和额外材质的环境中运行自包含测试。

```bash
.venv/bin/python -m pytest -q tests -m "not portrait_data and not mold_data"
```

`mold_data` 两项测试需要校验过的 `models/microrelief/haro-normalmaps.zip`。已有此文件时可用 `-m "not portrait_data"` 一并运行。另有七项 `portrait_data` 集成测试需要原始标注或历史重建结果。直接执行 `.venv/bin/python -m pytest -q tests` 会请求运行全部测试。

向 GitHub 提交时只使用源码包解压出的目录。保留 `.gitignore` 和各个依赖锁文件。提交前检查 `git status --short` 与 `git diff --cached --stat`，不要上传照片、私有标注、报告、运行环境、个人模型或第三方权重。第三方资料和各自的许可记录见 [LICENSES.md](LICENSES.md) 与 [licenses](licenses/)。项目自有代码暂未指定开源许可证。
