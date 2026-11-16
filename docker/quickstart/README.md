# MineStudio VPT 3x：浏览器 GUI 与 Docker quick run

同一环境也支持 proposal 中的 Qwen2.5-VL-3B-Instruct 冻结 B0 推理与 GUI，命令和 Docker 选择方式见 [QWEN.md](QWEN.md)。

本目录把单进程 Minecraft 模拟器、VPT BC early-game 3x、MineStudio 原生 GUI、noVNC 和小型轨迹读取串起来。模型使用 GPU；Minecraft 和桌面使用 Xvfb/Mesa 软件渲染，不依赖宿主机 X11 桌面。

模型是 OpenAI 训练、CraftJarvis 转换发布的 [bc_early_game_3x](https://huggingface.co/CraftJarvis/MineStudio_VPT.bc_early_game_3x)，并非语言指令模型。该示例验证能运行、能观察、能读取数据，不保证完成特定任务。

## 平台构建选择

选择 **Dockerfile**、**x86-64**。平台中的“仓库地址”指已经构建好的镜像仓库地址，不是 Git 源码仓库地址。

构建上下文必须包含完整仓库。本仓库中可执行：

```bash
docker build --platform linux/amd64 -f docker/quickstart/Dockerfile -t minestudio-vpt-quickstart:3x .
```

若使用准备好的 `docker-build/minestudio-vpt/` 目录，选择该目录根部的 `Dockerfile`，并将该目录作为构建上下文。不能只上传一份 Dockerfile；它还需要旁边的源码、锁定文件和脚本。

镜像描述可填写：

> MineStudio 1.1.5 / Python 3.10 / Java 8 / PyTorch 2.6 CUDA 12.4，支持VPT 3x 推理（可选 1x）、Minecraft 模拟器、浏览器 noVNC GUI 与 RawDataset 小型轨迹加载。

CUDA 基础镜像按摘要固定，Python 包版本记录在 `requirements.lock.txt`。引擎与模型按 Hugging Face 修订版本固定，并逐个校验 SHA-256。系统包由 Ubuntu 软件仓库安装，因此构建并非逐字节确定性；平台生成镜像后，可继续以其镜像摘要固定部署。

## 启动

宿主机需有 NVIDIA 驱动，并通过 NVIDIA Container Toolkit 或平台等效能力将 GPU 分配给容器。首次启动从 Hugging Face 下载约 2.59 GB 的引擎压缩包和模型文件，之后复用挂载目录中的文件。

```bash
docker run --rm --gpus all --shm-size=2g \
  --name minestudio-vpt \
  -p 127.0.0.1:6080:6080 \
  -v /10623_GenAI/datah:/datah \
  -v /10623_GenAI/models:/models \
  minestudio-vpt-quickstart:3x
```

默认使用 FP32 的 `bc_early_game_3x`，启动远程桌面和 12,000 步 VPT 演示，结束后保留最后画面。通过 `-e DEMO_STEPS=600` 可缩短演示。若只想启动桌面，在镜像名称后添加 `desktop`。通过 `-e VPT_VARIANT=1x` 可选择原有 foundation 1x。

也可用 Compose（需要支持 `gpus` 配置的 Docker Compose）：

```bash
MINESTUDIO_DATA_DIR=/10623_GenAI/datah \
MINESTUDIO_MODELS_DIR=/10623_GenAI/models \
  docker compose -f docker/quickstart/compose.yaml up -d --build
```

宿主机 `/10623_GenAI/datah` 挂载到容器 `/datah`，保存轨迹、数据集、引擎资源和运行结果；`/10623_GenAI/models` 挂载到 `/models`，保存模型权重及模型缓存。跨服务器复用这些目录可避免重新下载；若多台机器同时运行，请分别使用各自的数据目录，避免共享可变世界和锁文件。镜像提供相同的软件环境，不会共享某个正在运行的游戏进程。

## 打开浏览器画面

通过 VS Code 的“端口/Ports”转发服务器的 `6080`，以面板中显示的实际转发地址为准；若本地也分配到 6080，则在本机访问：

```text
http://localhost:6080/vnc.html?autoconnect=true&resize=scale
```

也可在本机使用 SSH 隧道：

```bash
ssh -L 6080:127.0.0.1:6080 USER@SERVER
```

平台若提供自定义服务映射，则将容器 HTTP 端口设为 `6080`，且需支持 WebSocket；通过平台给出的地址打开 `/vnc.html`。容器内服务监听 `0.0.0.0`，上述 Docker 命令仅将宿主端口绑定到回环地址。访问远程服务器时，`localhost` 指浏览器所在机器，必须先建立转发。

查看自动生成的 VNC 密码：

```bash
docker exec minestudio-vpt cat /datah/desktop/password.txt
```

不要公开暴露不带 TLS 的桌面服务；使用 SSH 转发或平台的 HTTPS/访问控制。密码无需填写到 Dockerfile 或构建参数中。

GUI 初始由模型控制。`Esc` 进入命令模式，`L` 切换模型／人工控制；`C` 捕获或释放鼠标；左 Ctrl+C 退出。浏览器可能占用部分组合键，可使用 noVNC 侧边栏发送按键。模型依据 128×128 RGB 输入控制，GUI 展示原始 640×360 游戏画面和状态信息。

## 单独执行推理和数据加载

以下命令在容器中运行；已有演示占用模拟器时，应先结束演示。每次使用新的输出目录。

```bash
python -m experiments.quickstart.run --steps 256 --output /datah/runs/check-001

python -m experiments.quickstart.check_data \
  --episode /datah/runs/check-001 \
  --output /datah/datasets/check-001 \
  --model /models/vpt-3x

python -m experiments.quickstart.run --gui --hold-gui --steps 600 \
  --output /datah/runs/gui-001
```

运行记录包含 `initial.png`、`final.png`、`rollout.mp4`、`actions.jsonl`、`result.json` 和最多 256 帧的对齐样本。视频按 20 FPS 编码，实际推理速度另记在结果中。

`check_data` 将实际轨迹转换为 MineStudio LMDB 格式，使用 `RawDataset`、`DataLoader` 和 VPT 批量推理读取，核对动作对齐。它使用单回合、`split_ratio=1.0` 进行冒烟检查；这些是模型轨迹，不是人工演示，也不构成训练／测试划分。需要真实公开训练数据时，再选择并下载 contractor 数据的合适子集。

## 当前机器

现有环境可通过以下方式进入，无需 Docker：

```bash
source /10623_GenAI/runtime/activate.sh
cd /10623_GenAI/Mine
```

GUI 密码位于 `/10623_GenAI/runtime/desktop/password.txt`。启动独立桌面的命令为：

```bash
python -m experiments.quickstart.desktop --state /10623_GenAI/runtime/desktop
```

左下角 xterm 是服务器的真实终端，可直接操作。当前终端如果仍继承旧环境，请重新执行上述 `source` 命令。

本机模型目录为 `/10623_GenAI/models/vpt-3x`；数据集、轨迹、运行日志在 `/10623_GenAI/datah/`。旧的 `runtime/models`、`runtime/runs` 等路径通过兼容软链接指向新目录。Python 环境仍在 `runtime/env`，本机桌面状态和密码仍在 `runtime/desktop`。

桌面已运行时不要重复启动。运行脚本会拒绝同时使用同一模拟器资源目录的另一个进程。桌面日志位于 `desktop/`，运行和安装日志位于 `/10623_GenAI/datah/logs/`。

3x 的实测参数、推理延迟和显存记录见 [VALIDATION_3X.md](VALIDATION_3X.md)。

Docker 构建与运行需要 Docker 服务；当前计算节点没有该服务，不能在此将构建文件的检查等同于镜像构建成功。实机运行结果另见验证记录。
