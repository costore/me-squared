# 第三方来源与使用范围

以下记录按本项目使用方式整理。原始许可证、模型卡和随包条款分别适用于相应文件。对外提供模型、权重或安装包时请保留相应署名与许可文本。拍摄者和照片中人物的权利不随开源组件授权。未给用户照片、重建资产或本项目自有代码另行设定公开许可。

## 进入三维文件或参与表面生成的数据

| 来源 | 许可记录 | 在项目中的处理 |
| --- | --- | --- |
| [ICT FaceKit](https://github.com/USC-ICT/ICT-FaceKit) · USC Institute for Creative Technologies | [MIT 原文](licenses/ICT-LICENSE) · [作者](licenses/ICT-CREDITS.md) · [随包说明](licenses/ICT-README.md) | 使用提交 da5f95a607f5e6b37755b38d3385d7f2853732e5 中的 FaceXModel。拟合身份与表情，改形、细分、重建细节，保留配准拓扑 |
| [Ear](https://www.artec3d.com/3d-models/ear) · Artec Group Inc. | 归档中为 [CC BY 3.0 Unported](licenses/Artec-Ear-CC-BY-3.0.txt)，作品页还标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 在原有人脸拓扑上估计耳廓结构，经过旋转、缩放、双侧适配和局部起伏变换。不可视作用户耳朵的扫描 |
| [Photo Studio Loft Hall](https://polyhaven.com/a/photo_studio_loft_hall) · [Studio Small 09](https://polyhaven.com/a/studio_small_09) · Sergej Majboroda | [Poly Haven 资产为 CC0](https://polyhaven.com/license) | 2K 环境贴图用于反射与方向拟合。采用的贴图由每版 params.json 记录 |
| [Fair Natural Pore Human Epidermis Skin](https://livepbr.com/textures/fair-natural-pore-human-skin/) · LivePBR | [归档许可与规格](licenses/LivePBR-CC0.txt)，CC0 1.0 | 2K 包中的高度、表面粗糙度和涂层变化，经尺度映射用于补充微观组织。下载地址与固定校验值见 [配置](configs/microrelief.json) |
| [A. Haro、B. Guenter、I. Essa，Real-time, Photo-realistic, Physically Based Rendering of Fine Scale Human Skin Structure，2001](https://diglib.eg.org/items/1bfc433a-8dc1-4c05-b14b-7251363cfd25) | [作者数据说明](http://www.antonioharo.com/skin/skin-data.html)要求引用论文。[本地署名](licenses/Haro-Guenter-Essa.txt) | 从样本法线积分出相对高度，按皮肤区域调整方向与尺度。这些细节是统计先验，原始包不作为自有数据发布 |

打开项目 Blender 文件的文本编辑器可查阅 Credits.txt。使用了耳廓先验的文件另含 Ear attribution.txt。GLB 交换时请同时保留此清单及对应署名，导出格式可能省去 Blender 文本块。

## 本地估计与质量评价

| 模型或工具 | 许可来源与角色 |
| --- | --- |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | [Apache 2.0](licenses/MediaPipe-Apache.txt)。使用 Google 发布的 [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)、[Selfie Multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) 和 [Iris Landmark](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/iris_landmark/iris_landmark_cpu.pbtxt) 做关键点、分割和虹膜跟踪。模型分发条件以相应发布页面为准 |
| [dlib 人脸 ResNet 与五点定位](https://github.com/davisking/dlib-models/tree/fd81b6308a6a73d4ce08859eb2f4b628a21e27a2) | 另行复核身份稳定性。仅取 dlib_face_recognition_resnet_model_v1 和 shape_predictor_5_face_landmarks。作者仓库列出 [CC0 1.0](licenses/dlib-models-CC0.txt)，训练材料来源见作者的模型说明。[dlib 20.0.1](https://pypi.org/project/dlib/20.0.1/) 使用 [Boost Software License 1.0](licenses/dlib-Boost.txt)。权重及压缩包校验值见 [文件清单](configs/independent-weights.json)。这两份模型均未分发进三维资产。 |
| [OpenCV SFace](https://huggingface.co/opencv/face_recognition_sface) | 目录声明 [Apache 2.0](licenses/SFace-Apache.txt)。本地身份特征比较，使用 ONNX 2021dec 权重 |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | 模型卡标注 Apache 2.0。只采用 Small 的相对深度，未引入其他规格权重 |
| [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) | Apache 2.0。对齐后比较脸部区域及局部图块特征 |
| [Microsoft DAViD](https://github.com/microsoft/DAViD) | [MIT](licenses/DAViD-MIT.txt)。三份官方 ONNX 模型分别估计多任务输出、深度与法线，详见 [模型说明](https://github.com/microsoft/DAViD/blob/main/model_cards/surface_normal_model.md) 和 [哈希](configs/david.json)。未下载训练人像数据集 |
| [Marigold Lighting](https://huggingface.co/prs-eth/marigold-iid-lighting-v1-1)、[Appearance](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1)、[Normals](https://huggingface.co/prs-eth/marigold-normals-v1-1) | 受 [OpenRAIL++-M](licenses/Marigold-OpenRAIL.md) 的使用与再分发条件约束。用于本地光照分解、表面估计和交叉检查，发布的头部文件不包含这些权重 |
| [RAFT Small](https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.optical_flow.raft_small.html) 和 [RAFT Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html) | 使用 TorchVision 提供的 C_T_V2 版本做局部位移估计。库代码为 [BSD 3-Clause](licenses/TorchVision-BSD-3-Clause.txt)。权重的训练数据与使用范围需单独核对，见 [TorchVision 模型使用说明](https://docs.pytorch.org/vision/stable/models.html) |
| [FBCNN](https://github.com/jiaxi-jiang/FBCNN) · Jiang、Zhang、Timofte，ICCV 2021 | [Apache 2.0](licenses/FBCNN-Apache.txt)。本地适配彩色模型，估计 JPEG 块效应。原实现、权重下载和校验值见 [记录](configs/codec-prior.json) |

[SPLiT](https://github.com/costrice/split) 仅用于独立研究对照，由 scripts/pigment_benchmark.py 单独运行。仓库与第三方组件的许可不同，其中 Adobe 的 BlurPool 代码带 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 条件。保持该实验和权重隔离，常规入口不调用，正式资产不采用该对照结果。其他研究过的 FLAME、MICA、DECA 和 EMOCA 的代码与参数文件也没有随正式资产分发。

## 运行工具

Blender 使用官方二进制包，条款见 [Blender GPL 许可与作品说明](https://www.blender.org/about/license/) 以及安装目录内的许可文件。Python 通过本地 Blender API 建模，Cycles 进行路径追踪。使用 [OpenCV](https://opencv.org/license/) 和 [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 等软件库，[ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) 做 CPU 推理，[Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator) 校验 GLB，imageio-ffmpeg 附带的 [FFmpeg](https://ffmpeg.org/legal.html) 编码并解码复核转台视频。依赖环境不作为本项目新授权的二进制产品。

软件版本见 [Python 主环境](requirements.lock)、[CPU 工作进程](requirements-cpu.lock)、[DAViD](requirements-david.lock)、[光照估计](requirements-lighting.txt) 和 [GLB 校验](configs/glb/package-lock.json)。固定模型入口与摘要保留在 [下载程序](scripts/bootstrap.py) 及 configs/ 下相应 JSON 中。代码目录中的资产说明由 [scripts/credits.py](scripts/credits.py) 按实际所选材质和环境写入。

## 方法对照与资料

下列资料仅用于评估路线和设计试验，未将对应实现、私有训练集或预训练参数打包进本次模型。

- 比较了 [MICA](https://github.com/Zielon/MICA)、[DECA](https://github.com/yfeng95/DECA)、[EMOCA](https://github.com/radekd91/emoca) 和 [FLAME](https://flame.is.tuebingen.mpg.de/)。不同版本、权重与关联数据需要分别核对授权。本次拟合保留 ICT FaceKit 形状与表情空间，报告中的个人几何不归因于这些对照网络。
- [Galerne 等人的随机相位纹理合成](https://doi.org/10.5201/ipol.2011.ggm_rpn)用于理解哪些统计特征能从可见皮肤向侧脸转移。项目从本人的左右脸分别估计频谱，自行实现局部合成，不引入论文示例纹理。
- [Neural Haircut](https://arxiv.org/abs/2306.05872)、[Im2Haircut](https://im2haircut.is.tuebingen.mpg.de/) 和 [EMS](https://github.com/kevinlee09/EMS)用于研究头发的朝向和不可见区域约束。未导入外部发型或人物照片。单张照片仅能约束可见发际线和局部投影。
- [Disney Research 眼睑重建](https://la.disneyresearch.com/publication/eyelidreconstruction/) 和 [3D Reconstruction and Semantic Modeling of Eyelashes](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.15040)用于了解眼睑与睫毛的接触约束。项目以本地眼睑曲线、折射路径和图像观测为依据。
- 灯光分解使用 Blender 自带的光照组，参见 [Blender 4.5 的渲染通道说明](https://docs.blender.org/manual/en/4.5/render/layers/passes.html)。各光源的独立贡献与完整线性图逐像素核验后才用于调色。
- 皮肤的散射、IOR 和粗糙度使用 [Blender 4.5 Principled BSDF](https://docs.blender.org/manual/en/4.5/render/shader_nodes/shader/principled.html) 的参数语义。中性基形用 [Set Position](https://docs.blender.org/manual/en/4.4/modeling/geometry_nodes/geometry/write/set_position.html) 逐点施加自行计算的毫米位移。文档用于查阅接口，项目没有复制文档的图例或素材。
