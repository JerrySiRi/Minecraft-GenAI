# 本机验证记录

模型为 `/10623_GenAI/models/GameScaling-2B-S1`，无权重训练或 LoRA。
使用用户提供的 `iron-replay-handoff.zip` 中 `mine_iron_ore-s0001` 场景，
世界 seed 为 1374260117。原有世界、任务配置与引擎哈希校验、初始状态校验、
四步动作解码和 300 步评分流程均保留。

## 运行条件

对照为无 guidance、固定 rubric、同步动态 rubric、异步动态 rubric。
动态模式为 hybrid，48 ticks 定时刷新，24 ticks 自评，24 ticks 冷却，
连续两次 suspected stall 才允许模型停滞触发。初始化五个 rubric，此后每次
更新两个，最多五次更新、40 次 guidance 请求，每条 rubric 最多 64 tokens。
异步结果超过 80 ticks 则丢弃，每次只允许一个后台任务。

所有 actor 使用原 MCU 原生配置：temperature 0.9、top-p 0.99、top-k 0、
128 tokens、相同 policy seed 与 300-step 预算。各条件额外 guidance 计算量不同。
指导文本由模型直接生成；语义正确性没有用 evaluator 标签替代。

## 结果

| 条件 | 成功 / 首次成功步 | 平均策略等待 | 含启动耗时 | 运行期 GPU 利用率 | guidance 调用 |
| --- | --- | ---: | ---: | ---: | ---: |
| 无 guidance | 失败 / — | 1.256 s | 191.84 s | 17.8% | 0 |
| 固定 rubric | 失败 / — | 1.382 s | 199.21 s | 21.2% | 5 |
| 同步动态 rubric | 失败 / — | 1.565 s | 213.14 s | 23.4% | 25 |
| 异步动态 rubric | 成功 / 255 | 1.459 s | 200.22 s | 25.2% | 25 |

四组均完成 300 步 / 75 次 actor 查询，无非法动作，无死亡。异步动态最终
mined=4、pickup=2、inventory gain=2，首次成功在第 255 步。
固定 rubric 打碎过一个铁矿，但没有拾取，故未判成功。
原有验证器逐步重算了全部 **1,200 步评分与动作解码**，四组均通过。

三组 guided 条件的初始 guidance 文本 SHA-256 完全相同：
`4009628fe59e4635206f78967a778707755d36498fa3656dd71f0397b0886bf7`。
固定组在首个动作前生成 guidance；异步组前 5 次 actor 查询尚无 guidance，
在 tick 20 发布第一版，之后在 60、108、156、204、252 发布更新。
没有过期丢弃，所有版本均有对应决策哈希。原生聊天模板在 baseline 条件下
与部署版本逐字一致，四个原有受哈希保护的文件均未修改。

**延迟取舍：** 同步动态的实际 gameplay 时间为 139.77 秒，异步为 129.45 秒，
本次减少约 7.4%；含启动总耗时减少约 6.1%。平均策略等待减少约 6.7%，
但异步仍比无 guidance 增加约 16.2%。同步/异步各用了 25 次额外调用，
模型生成时间分别为 21.83 / 21.48 秒。异步 actor 的队列等待 P95 为 1.105 秒，
说明优先队列不能抢占已运行的后台请求。后台收尾仅 0.003 秒。

GPU 利用率取初始状态校验完成至 episode 结束的每秒采样，时间按采集机器
UTC+8 正确转换；峰值显存约 6,234 MiB。异步从同步的 23.4% 提升到 25.2%，
没有达到高占用。当前单轨迹仍受串行自回归生成、CPU 模拟器与请求间隙影响；
为提高百分比而加入无用推理会违背端到端延迟目标。

监控器在同步组输出 3 次 WORKING、7 次 SUSPECTED_STALL；异步组为 8 / 2。
本次两个 hybrid 轨迹的五次刷新均由定时间隔触发（停滞条件有时也同时满足）。
独立 model-only 的触发、连续停滞计数、冷却和 UNKNOWN 行为已通过单元测试，
不能把本次运行说成已测得模型触发模式的独立收益。

**推荐的当前取舍：** 单卡部署默认使用异步 trajectory-window 更新，每 48 ticks
刷新、每 24 ticks 检查、每次更新 2 个 rubric，并限制调用数和过期版本。
需要更完整的规则时保留代码默认的 80-token 上限；本次 64-token 上限更省时，
但已观察到截断。需要反事实探索证据时另外运行有预算的短分支，承担其恢复成本。
这次成功不能证明异步调度或动态 guidance 已有普遍优势，仍需多场景和多随机种子对照。


## 有效性与限制

- 首次 baseline 恢复因 local-block 指纹不匹配被原有校验拒绝，记录为基础设施失败；
  第二次恢复通过所有校验。没有修改参考场景来绕过检查。
- 早期 oak 开发场景试跑在推理服务重启时中断，不能作为完整对照；原始目录保留。
- 只在一个归档场景上运行，不能据此估计五任务 benchmark 成功率或统计显著性。
- 64-token 上限观察到截断句子和与 rubric 不完全对应的叙述。原始输出保留，
  新代码会标记 `possibly_truncated`；增加 token 上限会提高延迟，不能自动保证语义准确。
- 同步与异步采用相同调度参数，但发布时刻、观察状态、刷新次数及轨迹可能不同。
  这是端到端系统对照，不是保持轨迹完全一致的纯调度微基准。
- GPU 使用率由每秒一次的 nvidia-smi 采样估计；更高使用率不自动代表更快完成任务。
- 异步默认只读取轨迹快照，不同时修改 Minecraft 世界。反事实分支另走近似重建模式，
  不用于声称 MCU 的精确轨迹内分支能力。

## 原始证据

运行输出在 `/10623_GenAI/data/runs/adaptive-mcu-iron-*`。
归档解压在 `/10623_GenAI/data/adaptive-inputs/iron-replay-handoff`。
GPU 采样在 `/10623_GenAI/data/adaptive-gpu-samples.csv`。
汇总为 `/10623_GenAI/data/adaptive-mcu-comparison.json`，独立复核为
`/10623_GenAI/data/adaptive-mcu-verification.json`。
完整测试输出在 `/10623_GenAI/data/adaptive-tests.log`，60 项通过。

已有 K4 探索记录另生成了一个初始 rubric pool：
`/10623_GenAI/data/runs/adaptive-prelearned-rubrics-k4/guidance.json`。
该过程保留全部 4 个分支，使用 5 次模型调用、13,018 输入 tokens、371 输出 tokens、
9.57 秒生成时间，exploration seed 为 2101。这是独立的 oak 探索证据，未用于铁矿对照。

复现命令与参数说明见 [README.md](README.md)。


## 轨迹内分支重探索验证

`/10623_GenAI/data/runs/adaptive-online-branches-v1` 使用上面的 K4 初始 pool，
在不同布局 seed=1102 上运行 oak 开发场景。第 16 tick 触发 width=2、horizon=4
的原生随机候选探索；两个未成功分支均保留，更新两个 rubric 后恢复原轨迹，
继续到 40 ticks。运行完成但任务失败，没有非法动作。

额外执行 8 branch ticks、68 prefix-replay ticks；proposal 2 次调用 / 1.86 秒生成，
在线 rubric 更新 2 次调用 / 3.25 秒生成。episode 循环耗时 72.61 秒，包含分支
重建和回放，**不包含最初启动和 fixture 初始化**。环境重建中的准备 ticks
没有混入任务预算；不能把 8 branch ticks 当作全部成本。

两次分支的可观测状态指纹相同，但 RGB 均不相同；`exact_restore=false`。
因此该运行验证了调度、证据保留和成本记录，不证明精确共享状态、恢复有效性或成功率收益。

## MCU opt1 / opt2 在线分支刷新对照

新入口为 `mcu --opt opt1|opt2`。opt1 保留已有轨迹窗口刷新；opt2 每次刷新
运行 K 个独立模拟器的短分支，再把所有合格分支的 RGB 与实际动作交给 learner。
部署世界不重置，不接续“最佳分支”。opt2 是显式 `--approximate-pilot`：归档
初始校验保持完整；在线回放起点仅核对已有位置/视角、物品栏、生命/装备与事件
字段，没有额外查询局部体素或证明隐藏状态完全相同。

本轮共用 seed=1701、同一个 V2.1 初始池、periodic=48、最多 2 次刷新、每次更新
2 个维度。opt2 的 K=2、H=12、独立环境并行度=2、总 branch tick 预算=48。
初始池来自此前同场景的起始观察，仅用于控制初始化差异，不代表跨场景训练。

| 实跑 | 单场景得分 | 首次成功 tick | 最终确认采集 | 完整进程耗时 | 最大决策等待 | GPU 平均利用率 |
| --- | --- | --- | --- | --- | --- | --- |
| opt1 同步 | 1/1 | 74 | 3 | 201.64 s | 2.45 s | 11.89% |
| opt2 同步 | 1/1 | 74 | 6 | 405.48 s | 104.97 s | 6.71% |
| opt2 异步 | 1/1 | 74 | 4 | 213.04 s | 2.41 s | 12.23% |

完整进程耗时包含环境启动与退出清理，不含共享模型服务加载；GPU 每秒采样，
在 worker 记录开始至结果写出期间统计。采集数是辅助诊断，任务分数仍是二值成功。
这些是一个场景上的三个配置，不能写成三场景或 PPT 的 x/5。

- 同步 opt2 两次组耗时 98.39 / 101.99 s，4 个分支均通过可用状态检查；
  额外执行 48 branch、288 replay、972 setup `env.step` 调用。setup 计数不包含
  reset 内部不可见 ticks。分支 actor 12 次调用，learner 4 次。两组中不同 seed
  均实际生成了两条不同的动作轨迹。两轮规则均发布。
- 第一组短分支没有新确认采集。第二组起点 tick=96，回放前缀已在 tick=74
  成功；末端 success=True 不能归因于 12 ticks 的新试验。
- 异步 opt2 共运行 24 branch、96 replay、486 setup ticks，6 次分支调用。
  来源 tick=48 的组到 episode 结束仍有一个进程待返回，关闭时取消。没有新
  guidance 发布，learner 调用为 0；仅在 tick=4 安装初始 v1。实际事件是
  `episode_end_discard`，不是 `stale_rejected`。关闭 drain 为 0.16 s。
  该运行的成功不能视为动态分支刷新的收益。
- 因冷启动与回放成本，**opt2 默认同步**；使用 `--asynchronous` 显式测试并行
  部署。opt1 保留异步默认值。GPU 队列优先处理部署 actor；一个模型副本，
  不进行 GPU 批处理。并行环境本身不能保证提高 GPU 利用率或缩短总时长。
- 两次同步运行的初始 RGB 相同，但首次动作差异已出现在刷新之前的 tick=44。
  因而最终采集量 3 对 6 不能全部归因于分支方法。不同维度生成的规则仍趋同；
  目前证明的是分支刷新流程跑通，而不是效果提升或 rubric 语义稳定。

先前第一次联调在 tick=48 因部署遥测没有体素查询而报错，保留于
`opt2-sync-1701/`，记为基础设施失败，没有计入任务分母。修复后的完整运行
是 `opt2-sync-1701-v2/`。没有放宽原始归档校验，也没有额外推进部署查询。

本轮 32 项 adaptive 单元测试、15 项原 guidance 回归测试通过；4 个原固定文件
哈希匹配。另复核 900 步部署评分与动作、456 步分支/回放评分，以及 72 个原生
分支动作。取消分支只验证已完整记录的尾部，不把未返回请求计作已验证成功。

原始数据：`/10623_GenAI/data/adaptive-opts/`，含 `verified-results.json`、
`original-file-hashes.json`、`gpu.csv`、运行脚本、全部失败/取消和完成记录。
新报告：`temp/guidance_opt1_opt2_branch_report_zh.pdf`；生成脚本位于同目录。
