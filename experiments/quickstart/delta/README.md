# 在 Delta 上运行 Minecraft 和 Qwen

在已分配 GPU 的计算节点上，进入本仓库并激活已安装的环境。

```bash
cd /u/rshi3/Minecraft-GenAI/Minecraft-GenAI
source /work/hdd/bjop/rshi3/minecraft/activate.sh
```

Python 使用 Delta 的 PyTorch 2.8 CUDA 12.8 模块和独立 venv。模型由 Transformers 5.4 加载。Java 8 和 Mesa/Xvfb 负责 Minecraft 的渲染。模型目录为 `$HOME/models`，引擎位于 `$HOME/data/assets`。桌面状态、日志和实验结果写入仓库的 `outputs/minecraft/`，激活脚本通过 `$QUICKSTART_OUTPUT` 指向此目录。

## 运行模型和 GUI

```bash
model=Qwen3.5-2B
run=$(mktemp -d "$QUICKSTART_OUTPUT/runs/demo-XXXXXXXX")
bash experiments/quickstart/delta/desktop-run.sh \
  python -m experiments.quickstart.qwen --gui --hold-gui \
  --model "$MODEL_ROOT/$model" --task collect_dirt --seed 42 \
  --history-frames 16 --steps 64 --output "$run/episode"
```

`model` 可选 `Qwen2.5-VL-3B-Instruct`、`Qwen3.5-2B` 或 `Qwen3.5-4B`。桌面启动后，终端会显示 SSH 隧道命令和密码文件路径。在自己的电脑上运行该 SSH 命令，再用浏览器打开 `http://localhost:6080/vnc.html`。使用密码文件中的密码连接。GUI 显示游戏画面、模型动作和决策耗时。关窗或按 Ctrl+C 结束会话。

每次决策读取最新 16 个连续的模拟器画面，包含当前帧，按时间顺序输入模型。开局不足 16 帧时左侧重复首帧，并记录有效位置。每个动作执行最多 4 步。省略 `--history-frames 16` 可使用原来的一帧输入。

结束 GUI 会话后，在同一终端导出带动作和步数标注的 MP4。

```bash
python -m experiments.quickstart.render_qwen_episode --run "$run/episode" --annotated-only --fps 8
```

## 无窗口运行

以下命令在计算节点的终端中执行。外层 Xvfb 给 Python 的图形库提供显示，Minecraft 在自己的 Xvfb 中渲染。

```bash
run=$(mktemp -d "$QUICKSTART_OUTPUT/runs/headless-XXXXXXXX")
xvfb-run -a python -m experiments.quickstart.qwen \
  --model "$MODEL_ROOT/Qwen3.5-4B" --task collect_dirt --history-frames 16 --steps 64 --output "$run/episode"
```

单独测试 simulator 可以运行固定动作序列。

```bash
run=$(mktemp -d "$QUICKSTART_OUTPUT/runs/sim-XXXXXXXX")
xvfb-run -a python -m experiments.effect_control.validation.run \
  --task collect_dirt --seed 42 --output "$run/recipe"
```

单独测试模型可以传入一张游戏截图。

```bash
run=$(mktemp -d "$QUICKSTART_OUTPUT/runs/probe-XXXXXXXX")
python -m experiments.quickstart.qwen --model "$MODEL_ROOT/Qwen2.5-VL-3B-Instruct" \
  --probe-image docs/source/_static/image/gui.png --output "$run/probe"
```

## 视觉选点和决策轨迹

在相同的运行命令上添加 `--strategy grounded --history-frames 16`，即可让任一模型在最新画面选目标。每轮返回可见证据、上步效果、短意图、目标类型和归一化坐标。控制器输出最多四步键鼠动作。滚动窗口只提交有效帧，每张图带原始模拟步编号。GUI 和回放只在产生点位的画面上标出该点。

默认 `--reasoning brief` 直接生成带简短依据的 JSON。Qwen3.5 支持 `--reasoning native`，总预算 768 个 token，其中为最终回答预留 128 个。达到思考上限时，显式结束 thinking 并记录 reasoning_forced_close，仅解析随后的回答。输出不合规会记录为失败并消耗一次等待。直接动作基线使用 `--strategy direct`。

每次完成的视觉决策写入 `episode/trajectory.jsonl`。每行的 `messages` 按 system、user、assistant 保存，图片路径相对于该 episode。其后的 `executed`、`primitive_actions`、`next_image` 和 `stop_reason` 描述实际执行结果。评估计数保存在独立日志。使用上方的渲染命令可导出每个模型的带标注录像。

用人工像素点检查同一控制器时，在已分配节点运行 `xvfb-run -a python -m experiments.quickstart.point_control --output "$run/points" --steps 32`。根据终端列出的最新 PNG 输入意图与像素，如 `mine 224 60`。每次执行后按新画面重新选点。

视觉模式默认用 `llguidance==1.9.1` 约束最终 JSON 的类型、枚举与点位范围。本机的 Delta 环境已安装该依赖。用 `--grounded-format prompt` 可在相同的提示和控制器上关掉解码约束，比较纯提示的表现。
