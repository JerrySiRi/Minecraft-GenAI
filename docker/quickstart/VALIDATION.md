# 初始 VPT 1x quick run 验证记录

这些是初始 1x 的连通性与功能检查，不是任务成功率或训练效果评估。当前默认已切换至 3x，见 [3x 验证记录](VALIDATION_3X.md)。

| 项目 | 实测结果 |
| --- | --- |
| 主机 | Ubuntu 24.04，x86-64，RTX 4090 24 GB |
| Python / Java | Python 3.10.22 / OpenJDK 1.8.0_512 |
| PyTorch | 2.6.0+cu124；CUDA 矩阵运算通过 |
| 依赖 | `pip check` 通过；169 个依赖版本已导出并重新解析验证 |
| 模型 | `CraftJarvis/MineStudio_VPT.foundation_model_1x`，70,998,654 参数 |
| 模型与引擎 | 固定修订版本下载，SHA-256 检查通过 |
| 模拟器 | 森林环境、种子 42，完成 256 步真实 VPT 控制，正常关闭 |
| 耗时 | 本次冷启动 108.85 秒；256 步及记录约 41.34 秒 |
| GPU 显存 | PyTorch 峰值已分配 308,830,208 字节；不等于进程总显存占用 |
| 回放 | 640×360，256 帧，按 20 FPS 编码，视频元信息检查通过 |
| 数据加载 | 同一真实回合转换为 LMDB；16 个长度 16 的窗口 |
| 批量推理 | 图像 `[2,16,128,128,3]`；buttons/camera 均为 `[2,16,1]` |
| 动作对齐 | `RawDataset` 读出的动作与源记录逐字段比较通过 |
| GUI | 首次 GUI 实机运行 330 步后主动停止以修正窗口尺寸，正常退出；修复旧 pyglet 不支持 `TextLayout.update()` 及窗口缩放条件错误的问题 |
| 修复后 GUI | 再次启动成功，冷启动约 99.52 秒；已运行超过 256 步。截图确认游戏画面及 `Role: agent` 状态栏显示完整，当时演示继续运行；之后为切换 3x 终止 |
| 浏览器通道 | noVNC HTTP 200；WebSocket 返回 RFB 握手；VNC 要求密码认证 |
| Docker | 基础镜像摘要已核实；锁定依赖可解析；COPY 路径、Compose 配置和入口脚本检查通过；无 `.git` 的构建目录通过可编辑包元数据生成检查。当前节点无 Docker 服务，尚未构建或启动最终镜像 |

运行结果目录：

- `/10623_GenAI/datah/runs/vpt-smoke-001/`：图像、视频、动作、摘要和短样本。
- `/10623_GenAI/datah/datasets/vpt-smoke-001/validation.json`：数据检查结果。
- `/10623_GenAI/datah/runs/vpt-gui-001/`：首次 GUI 演示的 330 步记录。
- `/10623_GenAI/datah/runs/vpt-gui-002/`：修正窗口尺寸后的浏览器 GUI 演示；切换 3x 时终止，最后进度为 8,192 步，退出码 143，未完成视频封装，详见 `stop-note.json`。
- `/10623_GenAI/datah/logs/`：安装、模型运行和数据检查日志。
- `/10623_GenAI/datah/screenshots/vpt-gui-fit.png`：修复后的原生 GUI 截图。

上游引擎输出了 Narrator、Realms、可选 OptiFine 纹理和无音频设备的警告；本次无 GUI 的 256 步检查仍正常完成，画面经目视检查。渲染采用软件方式，未将本次速度视为 GPU 渲染性能。

原始仓库提交为 `3ea729878fc3ceaf77a2377dc15a2558f603de91`；本次新增 quickstart/Docker 文件，并修复了 GUI 坐标赋值兼容性及窗口缩放条件。原有 `.gitignore` 修改与中文文档未被覆盖。

模型修订版本：`17a5f43b30c4f734489902fdc6a55bf47781be3a`。
引擎修订版本：`48d4809cfddc7e2b85295e8c39b3c5e8c6d46ae7`。

Docker 使用 Ubuntu 22.04 基础镜像，当前实测主机为 Ubuntu 24.04；平台完成镜像构建后，应在镜像内重跑同一 quick run 和数据检查，确认系统库组合。不能将当前主机检查当作最终镜像的运行验证。
