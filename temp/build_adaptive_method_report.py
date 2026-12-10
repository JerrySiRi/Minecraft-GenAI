"""Generate the Chinese PDF from local, independently verified experiment artifacts.
Run with PYTHONPATH=/10623_GenAI/data/report-libs python temp/build_adaptive_method_report.py
"""
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, Flowable, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4

ROOT=Path('/10623_GenAI/Minecraft-GenAI')
DATA=Path('/10623_GenAI/data/adaptive-stability')
OUT=ROOT/'temp'
ASSETS=OUT/'report_assets'
pdfmetrics.registerFont(TTFont('CN',str(ASSETS/'ReportSans.ttf')))
NAVY=colors.HexColor('#172c4c'); TEAL=colors.HexColor('#137e83'); LIGHT=colors.HexColor('#edf4f7'); GRAY=colors.HexColor('#566578'); ORANGE=colors.HexColor('#ae5b19')
styles={
 'body':ParagraphStyle('body',fontName='CN',fontSize=9.5,leading=15,textColor=NAVY,spaceAfter=7,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8,leading=12,textColor=GRAY,spaceAfter=5,wordWrap='CJK'),
 'h1':ParagraphStyle('h1',fontName='CN',fontSize=21,leading=28,textColor=NAVY,spaceAfter=15,wordWrap='CJK'),
 'h2':ParagraphStyle('h2',fontName='CN',fontSize=12.5,leading=18,textColor=TEAL,spaceBefore=10,spaceAfter=7,wordWrap='CJK'),
 'table':ParagraphStyle('table',fontName='CN',fontSize=8.4,leading=12,textColor=NAVY,wordWrap='CJK'),
 'code':ParagraphStyle('code',fontName='Courier',fontSize=7.3,leading=10,textColor=NAVY,wordWrap='CJK',spaceAfter=8),
 'quote':ParagraphStyle('quote',fontName='CN',fontSize=9,leading=14,textColor=NAVY,backColor=LIGHT,borderPadding=10,spaceBefore=4,spaceAfter=12,wordWrap='CJK'),
}
W=A4[0]-88
story=[]
def P(text,kind='body'):
 return Paragraph(escape(str(text)).replace('\n','<br/>'),styles[kind])
def add(text,kind='body'):story.append(P(text,kind))
def title(n,text):add(f'{n:02d}  {text}','h1')
def heading(text):add(text,'h2')
def table(rows,widths=None):
 t=Table([[P(v,'table') for v in row] for row in rows],colWidths=widths or [W/len(rows[0])]*len(rows[0]),hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.8,TEAL),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#cdd8e0')),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
 story.append(t);story.append(Spacer(1,8))
def page():story.append(PageBreak())
def code(text):
 # Manual wrapping keeps paths and JSON within the page, without changing source artifacts.
 import textwrap
 lines=[]
 for line in text.splitlines(): lines.extend(textwrap.wrap(line,95,replace_whitespace=False,drop_whitespace=False) or [''])
 add('\n'.join(lines),'code')
def load_episode(name):
 root=DATA/name
 s=json.loads((root/'summary.json').read_text())
 if s['status']!='completed':raise RuntimeError('Incomplete episode: '+name)
 ep=root/f"attempt-{s['selected_attempt']:02d}"/'episode'
 return ep,json.loads((ep/'result.json').read_text()),json.loads((ep/'method.json').read_text())
new=[load_episode(x) for x in ('baseline-1701','stable-v2-1701','stable-v21-1701')]
old=json.loads(Path('/10623_GenAI/data/adaptive-mcu-comparison.json').read_text())
probe=json.loads((DATA/'rubric-v21-probe/probe-summary.json').read_text())
probe2=json.loads((DATA/'rubric-v2-probe/probe-summary.json').read_text())
verify=json.loads((DATA/'verification.json').read_text())

class Harness(Flowable):
 def __init__(self):Flowable.__init__(self);self.width=W;self.height=275
 def draw(self):
  c=self.canv
  boxes=[(0,205,148,50,'归档 + 初始状态校验','scene / hashes / tool'),(180,205,148,50,'Minecraft 环境','RGB + executed actions'),(360,205,147,50,'独立 evaluator','mined / pickup / inventory'),(180,110,148,60,'Actor：冻结 GameScaling','Task + h_t + G_t'),(0,12,148,60,'后台 monitor / learner','不可变观察快照'),(180,12,148,60,'规则检查 + 版本发布','条件句 / staleness / budget'),(360,110,147,60,'原生 decoder + executor','1 packet -> 4 ticks')]
  for x,y,w,h,label,sub in boxes:
   c.setFillColor(LIGHT);c.setStrokeColor(TEAL);c.roundRect(x,y,w,h,6,fill=1,stroke=1)
   c.setFillColor(NAVY);c.setFont('CN',10);c.drawCentredString(x+w/2,y+h-18,label)
   c.setFont('CN',8);c.drawCentredString(x+w/2,y+13,sub)
  def arrow(x1,y1,x2,y2,color=TEAL):
   c.setStrokeColor(color);c.setLineWidth(1.1);c.line(x1,y1,x2,y2)
   import math
   a=math.atan2(y2-y1,x2-x1)
   for d in (-.45,.45):c.line(x2,y2,x2-6*math.cos(a+d),y2-6*math.sin(a+d))
  arrow(148,230,180,230);arrow(328,230,360,230);arrow(254,205,254,170)
  arrow(328,140,360,140);arrow(433,170,433,193);arrow(433,193,302,193);arrow(302,193,302,205)
  arrow(195,205,74,72);arrow(148,42,180,42);arrow(254,72,254,110)
  c.setFont('CN',8);c.setFillColor(GRAY);c.drawString(5,99,'后台不读取游戏事件计数器')

# 1
add('GAME SCALING  /  METHOD NOTE','small')
add('异步动态 Rubric Guidance\n实现范式与小规模迭代报告','h1')
add('冻结 GameScaling-2B-S1 · MCU 铁矿场景 · RGB 与已执行动作驱动','h2')
add('本报告整理已实现的 harness、trajectory、guidance 与 rubric 接口，并记录一次小规模规则格式迭代。用户最后将范围收敛为“简单尝试迭代并完成 PDF”；因此未启动新的五场景 benchmark。')
heading('可核验的结论')
last=new[-1][1]
add(f"当前 V2.1 在唯一归档场景 mine_iron_ore-s0001 上的本次分数为 {'1/1（成功）' if last['success'] else '0/1（未成功）'}；这是单场景诊断，不能写成 PPT 的 x/5。300 步内首次成功步为 {last['score']['first_success_step'] if last['success'] else '未达到'}。",'quote')
add('同场景、相同新采样 seed=1701 的无 guidance 基线也成功了。因此，已有结果不足以证明 rubric 改写带来成功率提升。')
add('V2.1 在三个历史观察状态上生成 15 条完整条件句，但后期不同维度的规则出现趋同。格式约束改善了可读性；状态判断和维度区分仍需独立验证。')
heading('本次交付边界')
table([['已完成','明确未覆盖'],['三状态离线诊断；基线 / V2 / V2.1 三次新实跑；评分与动作复核；PDF 与原始证据索引','PPT 原始五场景复现；微调模型复现；跨场景泛化；语义准确率；精确反事实状态恢复']], [W/2,W/2])
add('模型权重路径：/10623_GenAI/models/GameScaling-2B-S1。没有训练模型权重，也没有加载 handoff 中描述的 LoRA。','small')
page()
# 2
title(2,'PPT 的分数与当前测试范围')
add('来源：temp/poster.pdf 第 11 页。用户截图中的两列是 No guide / With guide；分数为 successful / evaluated episodes，用户进一步确认铁矿分母 5 指五个不同场景。')
story.append(Image(str(ASSETS/'poster-results.png'),width=W,height=W*918/1188))
add('原材料中的 Base 4/5、Fine-tuned 5/5 是历史五场景结果，本报告没有重新建立这两项结论。','small')
heading('为什么当前不能给出五场景分数')
add('用户提供的 iron-replay-handoff.zip 只含 mine_iron_ore-s0001 的 scene.json 与 base-world.zip。未找到其余四个原始场景。不同 sampling seed 是同场景重复，不是新的场景；本次也没有用新生成场景替换原始场景。')
page()
# 3
title(3,'任务分数：同场景的配对诊断')
add('场景：mine_iron_ore-s0001；world seed=1374260117；三次新增运行均使用 policy seed=1701，75 次查询、300 个原生游戏步。每次都恢复归档并通过初始状态校验。')
rows=[['条件','本次分数','首次成功步','最终采集数','无效动作']]
for name,(_,r,m) in zip(['无 guidance','V2：If 前缀','V2.1：目标条件前缀'],new):
 rows.append([name,'1/1' if r['success'] else '0/1',str(r['score']['first_success_step'] or '—'),str(r['score']['max_count']),str(r['invalid_generations'])])
table(rows,[151,65,85,83,123])
heading('评分的实际定义')
add('铁矿成功要求：新采集的目标物品同时获得 mined、pickup 与 inventory gain 的证据；放置物品的影响由原 scorer 扣除。首次达到 ≥1 即记录成功，但 episode 仍执行到 300 步。只打碎铁矿、没有拾取，不判成功。')
add('本次三个 episode 的全部 900 步日志使用原 EventScorer 与官方动作 decoder 逐步复核。显式重复 seed 的校验值是 1701；其余归档、状态、动作数、死亡与事件评分约束保持不变。')
heading('上一轮参考结果：不同采样 seed')
table([['条件（seed=1210782363）','成功','首次成功步'],['无 guidance','否','—'],['固定 rubric','否','—'],['同步动态 rubric','否','—'],['异步动态 rubric V1','是','255']], [287,100,120])
add('新 seed 下无 guidance 的首次成功是第 120 步，说明原本的“baseline 失败、动态版成功”对随机性敏感。不能把不同 seed、不同 rubric 版本的单次轨迹合并成独立场景成功率。','quote')
add('V2 诊断期间还并发执行过离线 probe，会影响后台排队与版本发布时间。因此不使用这组诊断的 wall time 声称调度加速。','small')
page()
# 4
title(4,'Harness：执行、更新与评分的边界')
story.append(Harness())
table([['组件','实现入口','职责'],['环境与评分','mcu_gamescaling_smoke.run\nselect_and_restore / EventScorer','复用原有归档恢复、初始状态校验、300-step 循环与成功条件。'],['Actor 适配器','adaptive_guidance/mcu.py','三张历史图像、两条历史动作、任务与当前 guidance；原生格式解码。'],['在线更新器','controller.py / stable.py','同一个冻结模型自评与写规则；输入仅 RGB、任务与已执行控制。'],['异步发布','async_controller.py','单个后台任务；完整版本只在动作边界发布；过期版本不应用。'],['GPU 队列','frozen_guidance/backend.py','单模型串行推理；actor 优先于后台；保留 queue / service 时间。']], [82,175,250])
add('Scorer 的事件计数器只用于终止判定、记录和离线评价，不能进入 actor 或在线 learner 的提示。条件/版本/时间预算等程序信息属于调度元数据。','small')
page()
# 5
title(5,'Trajectory：模型看见的内容与保存的内容')
add('每次决策约对应 4 个游戏 ticks：h_t = [I_(t−8), a_(t−8:t−4), I_(t−4), a_(t−4:t), I_t]。开局只有实际可用历史，不补造帧。')
table([['层','内容','用途'],['模型输入','任务；最多 3 张 448×252 JPEG（quality 90）；最多 2 个历史原生 action packet；G_t','支持当前控制判断。原始渲染为 640×360。'],['模型输出','原生 GameScaling action packet；MCU 使用闭合的空 think prefill','不要求额外自然语言反馈；未训练 feedback token。'],['解码执行','6 个约 33 ms 按键槽 → 4 个 50 ms 游戏步','yaw scale=0.192；pitch scale=0.108。非法输出消耗 4 个 no-op ticks。'],['独立日志','decisions / telemetry / model-calls / guidance / publication / trajectory.mp4','重算评分、追踪版本、审计推理与等待成本。']], [78,245,184])
heading('一条决策记录的核心字段')
ep=new[-1][0]
decisions=[json.loads(x) for x in (ep/'decisions.jsonl').read_text().splitlines()]
d=next((d for d in decisions if d['guidance_version']>0), decisions[0])
sample={'from_step':d['from_step'],'generation':d['generation'],'valid':d['valid'],'guidance_version':d['guidance_version'],'guidance_sha256':d['guidance_sha256'],'executed_native_steps':len(d['actions'])}
code(json.dumps(sample,indent=2,ensure_ascii=False))
add('模型输入中的图像与历史动作是真实执行历史。日志里的 score、mined、pickup、inventory 等字段属于 evaluator；上面的 actor 示例有意不包含这些字段。','small')
page()
# 6
title(6,'Guidance 与 Rubrics：新方法的范式')
add('Rubric 是“检查什么、如何判定”的维度标准；guidance 是“当前条件下如何行动”的具体文本。将二者分开，可避免模型每次刷新都改写任务本身或评价标准。')
table([['固定 rubric 维度','检查标准（人工设计）','状态相关 guidance 的目标'],['action_history','实际执行了什么、持续多久；意图不等于效果','决定维持、等待观察或重新考虑。'],['aim','目标相对准星的位置；已对准时避免无依据转向','给出当前可见条件下的瞄准行为。'],['range','瞄准和可交互距离是两个问题；转镜头不等于接近','必要时接近，移动后重查；避免无依据跳跃。'],['progress','区分损伤、方块消失、掉落物与拾取；短暂无变化不等于停滞','描述可见进展及尚不确定的阶段。'],['next_action','一次立即动作 + 下一次可见检查','衔接剩余任务阶段，包括适用时的拾取。']], [87,210,210])
heading('版本化的 guidance pool')
code('R = {action_history, aim, range, progress, next_action}\nG_v = {axis: {text, updated_tick, version, provenance, verified:false}}\nmonitor(h_t, G_v) -> label\nrevise(h_t, selected_rubrics, G_v) -> candidate_G\nvalidate(candidate_G) -> retain_old_or_accept\npublish(candidate_G, source_tick, apply_tick) -> G_(v+1)')
add('在线更新的“探索”默认指观察已发生的 trajectory window。候选分支重探索是另一条路径，会修改并恢复环境；当前只能同步、近似地执行。','quote')
add('稳定版固定的是 rubric 检查标准和输出合同，不是把人为写好的完整动作策略伪装成模型学习结果。模型生成的是条件句的续写；字面前缀单独记录。','small')
page()
# 7
title(7,'两次小迭代：格式改善与语义局限')
table([['版本','变化','实际观察'],['V1 自由 prose','五维逐条生成，64-token 上限','教程/成就复述；半句截断；维度之间重复。'],['V2','80-token 上限；If 前缀；完整条件句检查','15/15 通过当时的格式检查；但 13/15 出现无绑定数字条件（If 0…）。'],['V2.1（当前可选）','前缀改为 If the target；拒绝无绑定数字条件；保留完整首句','三状态 15/15 通过当前格式合同；后期 5 个维度仍可能退化为同一条泛化建议。']], [74,195,238])
heading('原样示例：保留失败证据')
add('V2: “If 0 is the iron ore, hold LB with the stone pickaxe until it breaks, then collect the dropped ore.”','quote')
example=probe['snapshots'][0]['pool']['aim']['text']
add('V2.1: “'+example+'”','quote')
add('V2.1 的首个历史观察包含 5 条不同文本；到 tick 192，5 个维度生成了同一条“保持准星并挖掘”的建议。这说明输出格式稳定不代表具备不同 rubric 的语义辨别能力。')
heading('诊断的量化口径')
add(f"离线诊断使用上一轮真实轨迹的 tick 0 / 96 / 192，不向模型提供事件计数器。V2.1 共 {probe['v2_candidates']} 次规则生成，当前格式合同接受 {probe['v2_accepted']} 条；输出 {probe['costs']['output_tokens']} tokens，生成时间 {probe['costs']['model_generation_seconds']:.2f} 秒。这些是开发数据指标，不是 held-out 语义准确率。")
add('当前保留 legacy 默认行为；stable 是显式可选实验配置。本次迭代没有证据支持直接宣称“规则更短，所以控制效果更好”。','small')
page()
# 8
title(8,'异步调度与 GPU / 延迟取舍')
add('更新模式支持 fixed、periodic、model、hybrid。monitor 输出 WORKING / STATE_CHANGED / SUSPECTED_STALL / UNKNOWN。默认连续疑似停滞与冷却条件共同限制模型触发；UNKNOWN 不当作停滞。')
table([['参数','本次诊断配置','含义'],['刷新 / 自评 / 冷却','48 / 24 / 24 ticks','按环境步调度，不按 wall time。'],['更新维度 / 更新次数','2 / 最多 5 次','初始化 5 维；后续分摊计算。'],['规则上限 / 调用预算','80 tokens / 40 次','控制单次不可抢占工作与总计算。'],['过期阈值 / 并发量','80 ticks / 1 个后台任务','完整候选在动作边界发布；不堆积多个过时任务。']], [155,155,197])
heading('上一轮无并发离线 probe 的系统测量')
rows=[['条件','平均策略等待','含启动耗时','GPU 平均利用率']]
for n,r in zip(['无指导','固定 rubric','同步动态','异步动态'],old):rows.append([n,f"{r['mean_policy_wait_seconds']:.3f} s",f"{r['episode_seconds_including_setup']:.2f} s",f"{r['gpu']['mean_utilization_percent']:.1f}%"])
table(rows,[135,124,124,124])
add('异步相对同步动态约减少 6.1% 总耗时，但仍有额外指导计算成本。单卡只有一个模型实例；队列可以优先安排 actor，不能中断正在运行的后台生成。CPU 环境执行可与 GPU 后台工作重叠。')
add('先前的短分支验证仅 8 branch ticks，却额外需要 68 prefix-replay ticks；40-tick 部署循环耗时 72.61 秒（不含最初启动）。因此反事实分支不作为低延迟默认路径，也不声称已经实现精确状态恢复。','small')
page()
# 9
title(9,'更新频率：三种节奏与设计依据')
add('本次选择 48 / 24 ticks 是一个控制成本与状态适应速度的工程起点，不是通过频率扫描找到的最优值。核心区分是：反复使用 guidance、检查 guidance、重新生成 guidance，三者的频率不同。')
table([['操作','本次频率','换算与用途'],['Actor 使用当前 G','每 4 ticks','每次原生动作查询都注入当前已发布版本；使用不等于更新。'],['Monitor 检查','每 24 ticks','约每 6 次 actor 决策检查一次；只输出状态标签，成本较低。'],['定时重新生成','每 48 ticks','约每 12 次 actor 决策修订 2 个维度，减少反复生成整套规则的开销。']], [129,113,265])
add('按每 tick 50 ms 的原生接口，24 / 48 ticks 对应 1.2 / 2.4 秒模拟时间。它们不是现实等待时间：模型推理与环境通信会增加 wall time。','small')
heading('为什么不每次动作都改写 guidance')
add('挖掘等动作需要连续执行后才出现效果；4 ticks 的无变化不足以证明失败。更新过密容易把正常的延迟效果当成停滞，也会增加指导文本波动、GPU 请求和 actor 排队。更新过疏则可能沿用已经不适用的瞄准、距离或任务阶段判断。48 ticks 给执行留出观察窗口；24 ticks 的轻量检查允许在定时刷新之前发现明显状态变化。')
heading('Hybrid 的具体触发顺序')
add('到达定时间隔时触发 interval 刷新。否则，在一次监控时发现 STATE_CHANGED，且距离上次刷新至少 24 ticks，可以提前更新；SUSPECTED_STALL 必须连续出现两次并满足同一冷却条件。WORKING、UNKNOWN 或非法判断会清除停滞连续计数。UNKNOWN 本身不触发模型刷新，但不阻止定时刷新。')
add('一个容易忽略的取舍：24-tick 监控 × 两次连续停滞 = 48 ticks。因此，在当前正常调度下，停滞确认通常恰好与定时刷新重合；代码此时优先记录 interval。模型的明确状态变化可在第 24 tick 提前触发，但本次实验没有验证这种提前触发的收益。','quote')
heading('总成本同样限制频率')
add('本次最多 5 次初始化后的刷新，最多 40 次 monitor / learner 调用；初始化单独生成 5 条规则。实际使用了 5 + 10 + 5×2 = 25 次调用。第 240 tick 的第五次刷新后，剩余部署继续使用已发布版本，监控与刷新均停止；不应把“每 48 ticks”理解为无预算限制的永久更新。')
add('本报告参数来自显式 CLI 配置。代码通用默认值仍为 refresh=40、monitor=16、cooldown=16；裸运行命令不会自动采用本报告的 48 / 24 / 24。','small')
page()
# 10
title(10,'实际更新：触发、发布与文本改变')
add('异步后台以触发时的 tick 为观察快照来源；last_refresh 也按该 source tick 更新。Actor 持续使用旧版，候选生成完成后，才在下一个动作边界切换。不能把请求刷新、发布新版本和文本真正改变视为同一个时刻。')
guidance_dir=new[-1][0]/'guidance'
pubs=[json.loads(x) for x in (guidance_dir/'publication.jsonl').read_text().splitlines()]
events=[json.loads(x) for x in (guidance_dir/'events.jsonl').read_text().splitlines()]
revision_by_tick={e['tick']:e for e in events if e['kind']=='revision'}
rows=[['来源 tick','应用 tick','延迟 ticks','后台 wall time','文本改变']]
for pub in pubs:
 if pub['kind']=='applied':
  e=revision_by_tick[pub['source_tick']]
  rows.append([str(pub['source_tick']),str(pub['applied_at_tick']),str(pub['age_ticks']),f"{pub['background_seconds']:.2f} s",'是' if e.get('changed') else '否'])
table(rows,[88,88,96,121,114])
add('上表直接读取 V2.1、seed=1701 的 publication.jsonl 与 events.jsonl。除初始化外，更新通常延迟 12 ticks（3 次 actor 决策）应用；例如 tick 48 的请求在 tick 60 才使用，后台花费约 3.59 秒。第 192 / 240 tick 虽然生成并发布了新版本，guidance 文本哈希却没有变化。','small')
heading('48 ticks 不是每个 rubric 的刷新上限')
add('每次只改写 2 个维度，其余沿用旧规则。定时刷新轮换维度，因此覆盖全部 5 个维度需要 3 轮；在无跳过的周期更新下，单一维度可能相隔最多 144 ticks 才被再次选中。选中也不保证内容改变，格式不合格时还会保留原文。')
heading('异步负载与过期控制')
add('当前最多允许 1 个后台任务。任务忙时不会再堆积更新；即使跨过下一个监控或刷新时点，也会等现有任务完成再处理。候选的来源观察距当前超过 80 ticks 时丢弃。因此 48 ticks 是目标触发间隔，不是严格的应用时延或内容新鲜度保证。单卡 actor 优先队列也不能抢占正在运行的后台生成。')
heading('目前能支持什么结论')
add('本次 V2.1 的五次刷新全由 interval 触发；尚无 24 / 48 / 96 等不同频率的配对扫描。因此可以报告该配置能运行、生成成本有界、发布延迟可审计，但不能说 48 ticks 最稳定或带来最优成功率。')
add('后续若需要选择频率，应固定场景、采样 seed、模型与总预算，比较 refresh=24/48/96 与相应监控间隔，并同时报告成功数、首次成功步、总耗时、actor 等待、规则变化/拒绝率和过期率。快速移动目标可能需要更早检查，持续挖掘可能允许更长观察窗口；这些是待检验假设，不是本次新增实验结论。','small')
page()
# 11
title(11,'可追踪的 trajectory 与复现入口')
add('以下是上一轮 V1 异步成功轨迹的真实视频帧。它仅用于说明记录样式，不是本次 V2.1 的成功证据。')
imgs=[]
for tick in (50,187,255):imgs.append(Image(str(ASSETS/f'trajectory-{tick:03}.png'),width=161,height=90.56))
t=Table([imgs,[P('tick 50','small'),P('tick 187：首次进展','small'),P('tick 255：首次成功','small')]],colWidths=[169]*3)
story.append(t)
heading('当前可选稳定版命令')
code('source /10623_GenAI/runtime/activate.sh\nexport PYTHONPATH=/10623_GenAI/Minecraft-GenAI\npython -m experiments.adaptive_guidance.mcu \\\n  --scene-file "$archive/manifest/mine_iron_ore-s0001.json" \\\n  --scene-dir "$archive/scenes/mine_iron_ore-s0001" \\\n  --mode hybrid --rubric-profile stable --policy-seed 1701 \\\n  --refresh-ticks 48 --monitor-ticks 24 --cooldown-ticks 24 \\\n  --max-refreshes 5 --max-calls 40 --rule-tokens 80 \\\n  --rubrics-per-refresh 2 --output /path/to/new-run')
add('需要预先启动 frozen_guidance.backend，并指定本地 GameScaling 权重。$archive 指向已解压 handoff 的 mcu-archive 目录。命令必须使用新的输出目录。','small')
heading('文件与证据索引')
table([['对象','位置'],['方法与原有测量','experiments/adaptive_guidance/README.md\nexperiments/adaptive_guidance/RESULTS.md'],['本次诊断与报告数据','/10623_GenAI/data/adaptive-stability/\ntemp/adaptive_report_data.json'],['核心新代码','stable.py / probe_stability.py / test_stable.py\nmcu.py 的 --policy-seed 与 --rubric-profile'],['输入与历史出处','temp/poster.pdf（第 6–11 页）\niron-replay-handoff.zip / docs/harness/vlm-harness-review.pdf']], [125,382])
add('使用归档哈希、初始状态、所有原生控制与每步事件评分审计结果。测试日志见 adaptive-stability/tests.log；格式规则不承担语义正确性证明。','small')


def footer(c,doc):
 c.saveState();c.setStrokeColor(colors.HexColor('#ccd8e2'));c.line(44,39,A4[0]-44,39)
 c.setFont('CN',7.5);c.setFillColor(GRAY);c.drawString(44,25,'Adaptive Rubric Guidance · GameScaling-2B-S1 · 单场景开发诊断')
 c.drawRightString(A4[0]-44,25,f'{doc.page}');c.restoreState()
output=OUT/'adaptive_guidance_method_report_zh.pdf'
doc=SimpleDocTemplate(str(output),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=42,bottomMargin=52,title='异步动态 Rubric Guidance：实现范式与小规模迭代',author='Minecraft-GenAI research workspace')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
report={'pdf':str(output),'scope':'one_archived_scene_development_not_five_scene_benchmark',
        'new_runs':[{'label':n,'episode':str(ep),'result':r,'method':m} for n,(ep,r,m) in zip(['baseline','v2','v2.1'],new)],
        'previous_four_condition_comparison':old,'v21_offline_probe':probe,'verification':verify,
        'guidance_schedule':{'config':json.loads((guidance_dir/'config.json').read_text())['config'],
            'publications':pubs,'revision_events':list(revision_by_tick.values()),
            'frequency_optimality_tested':False,'report_pages':[9,10]}}
(OUT/'adaptive_report_data.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(output)
