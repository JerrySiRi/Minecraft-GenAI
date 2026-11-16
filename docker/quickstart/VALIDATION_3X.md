# VPT 3x 推理部署验证（2026-11-16）

在现有 RTX 4090 24 GB 节点上使用 FP32 推理，无训练、无量化。默认模型为 `CraftJarvis/MineStudio_VPT.bc_early_game_3x`，修订版本 `e1f124c003fa322ae1e0a07465c090b421586b04`，参数量 532,504,318。模型及引擎的 SHA-256 校验通过。

## 单环境逐帧推理

使用之前实际 Minecraft 回合的 256 帧 RGB 图像（128×128）、batch size 1，保留循环记忆，预热 8 帧。CUDA 同步计时，包含输入传输及动作采样，不含模拟器、GUI 和视频编码。按钮及相机动作范围检查通过。

| 指标 | 本次实测 |
| --- | --- |
| 平均推理耗时 | 6.83 ms/帧 |
| P50 / P95 | 6.51 / 8.37 ms |
| PyTorch 峰值已分配显存 | 2,198,092,800 字节，约 2.05 GiB |
| PyTorch 峰值保留显存 | 2,208,301,056 字节 |
| 模型加载耗时 | 24.42 秒 |

该测量期间原有 1x GUI 仍在运行，因此是当前节点实测值，不是隔离性能基准。显存统计为 3x 探测进程内的 PyTorch 统计，不包括 CUDA 上下文等所有驱动开销。

原始报告：`/10623_GenAI/datah/reports/vpt-3x-inference.json`。

## 实际 Minecraft GUI

原有 1x 进程已停止，3x 已在森林环境（种子 42）启动，初始化耗时 107.94 秒；已检查连续运行 192 步，日志记录约 4.59 FPS，演示继续运行。截图确认窗口标题为 `VPT bc_early_game_3x`，底部显示 `Role: agent`，模型正在操作游戏。浏览器继续使用原来的 noVNC 地址和密码，HTTP 检查返回 200。

GUI 运行期间 `nvidia-smi` 单次采样整卡占用 2,578 MiB（约 2.52 GiB），总容量 24,564 MiB；这是采样值，不是峰值。模型推理占用 GPU，Minecraft 和 Xvfb/Mesa 软件渲染及视频编码也影响完整回合速度。不能用单帧模型推理延迟代表 GUI 帧率，也不能把低瞬时 GPU 利用率当作模型未使用 GPU。

运行目录：`/10623_GenAI/datah/runs/vpt-3x-gui-001`。
日志：`/10623_GenAI/datah/logs/vpt-3x-gui-001.log`。
截图：`/10623_GenAI/datah/screenshots/vpt-3x-gui.png`。
演示原设置为 12,000 步。随后为部署 Qwen，在第 4,686 步通过 SIGTERM 正常停止，视频、短样本和最终结果已保存；`stop_reason=interrupted`。这些检查仅证明推理及 GUI 连通，不代表任务成功率。

## 目录迁移及复用

- 模型：`/10623_GenAI/models/vpt-3x`；原有 `vpt-1x` 保留。
- 数据：`/10623_GenAI/datah`，包含 `assets`、`datasets`、`runs`、`logs`、`reports`、`screenshots`。
- 原 `runtime/assets`、`runtime/datasets`、`runtime/runs`、`runtime/logs`、`runtime/models` 已转为兼容软链接。
- Python 环境保持在 `runtime/env`，桌面状态及密码保持在 `runtime/desktop`。旧终端需重新 `source /10623_GenAI/runtime/activate.sh`。

Docker 默认切换为 3x，并分别挂载 `/datah`、`/models`。Python 语法、Shell 语法、目录迁移及 Compose 配置结构检查通过。当前节点没有 Docker 命令或服务，因此未构建或运行镜像；构建上下文压缩包也不是可导入的镜像 tar 包。平台构建后仍需执行镜像内验证。
