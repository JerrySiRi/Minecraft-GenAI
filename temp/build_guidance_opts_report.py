"""Build a readable Chinese PDF from verified opt1/opt2 run artifacts.
PYTHONPATH=/10623_GenAI/data/report-libs python temp/build_guidance_opts_report.py
"""
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, Flowable
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path('/10623_GenAI/Minecraft-GenAI')
DATA=Path('/10623_GenAI/data/adaptive-opts')
OUT=ROOT/'temp'
records=json.loads((DATA/'verified-results.json').read_text())
pdfmetrics.registerFont(TTFont('ReportCN',str(OUT/'report_assets/ReportSans.ttf')))
NAVY=colors.HexColor('#172c4c'); TEAL=colors.HexColor('#137e83'); LIGHT=colors.HexColor('#edf4f7'); GRAY=colors.HexColor('#566578')
W=A4[0]-88
styles={k:ParagraphStyle(k,fontName='ReportCN',fontSize=size,leading=leading,textColor=col,
          spaceAfter=after,wordWrap='CJK') for k,size,leading,col,after in
          [('body',9.5,15,NAVY,8),('small',8,12,GRAY,6),('h1',20,27,NAVY,16),
           ('h2',12,18,TEAL,9),('table',8.3,12,NAVY,0)]}
story=[]
def P(s,k='body'): return Paragraph(escape(str(s)).replace('\n','<br/>'),styles[k])
def add(s,k='body'): story.append(P(s,k))
def title(n,s): add(f'{n:02d}  {s}','h1')
def page(): story.append(PageBreak())
def table(rows,widths=None):
    t=Table([[P(v,'table') for v in row] for row in rows],colWidths=widths or [W/len(rows[0])]*len(rows[0]),repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),
      ('LINEBELOW',(0,0),(-1,0),.8,TEAL),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#cdd8e0')),
      ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
      ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.append(t);story.append(Spacer(1,9))
def fmt(x): return '—' if x is None else f'{x:.1f}'
def label(r): return r['opt'] + (' 同步' if r['synchronous'] else ' 异步')
def ep(r): return Path(r['episode'])
def pool(r,version): return json.loads((ep(r)/f'guidance/guidance-v{version:03d}.json').read_text())
opt1=next(r for r in records if r['opt']=='opt1')
opt2=next(r for r in records if r['opt']=='opt2' and r['synchronous'])
async_runs=[r for r in records if not r['synchronous']]

class Diagram(Flowable):
    def __init__(self): super().__init__();self.width=W;self.height=280
    def draw(self):
        c=self.canv
        boxes=[(0,210,145,48,'部署世界：300 ticks','原评估器 / 原生 decoder'),
               (181,210,145,48,'冻结 Actor + 当前 G','1 packet → 4 ticks'),
               (362,210,145,48,'原事件评分','只统计部署轨迹'),
               (0,111,145,55,'opt1：轨迹窗口','RGB + executed controls'),
               (181,111,145,55,'opt2：K 个独立世界','恢复归档 → 回放 → H ticks'),
               (362,111,145,55,'所有合格分支证据','before / actions / after'),
               (181,14,145,55,'Rubric Learner','更新部分维度 + 格式检查'),
               (0,14,145,55,'版本发布','同步 / 异步 + 过期拒绝')]
        for x,y,w,h,a,b in boxes:
            c.setFillColor(LIGHT);c.setStrokeColor(TEAL);c.roundRect(x,y,w,h,5,stroke=1,fill=1)
            c.setFillColor(NAVY);c.setFont('ReportCN',9.3);c.drawCentredString(x+w/2,y+h-19,a)
            c.setFont('ReportCN',7.6);c.drawCentredString(x+w/2,y+12,b)
        def arrow(x1,y1,x2,y2):
            import math
            c.setStrokeColor(TEAL);c.line(x1,y1,x2,y2)
            a=math.atan2(y2-y1,x2-x1)
            for d in [-.45,.45]: c.line(x2,y2,x2-5*math.cos(a+d),y2-5*math.sin(a+d))
        for coords in [(145,234,181,234),(145,252,362,252),(72,210,72,166),
                       (115,210,220,166),(326,138,362,138),(434,111,326,55),
                       (145,128,200,69),(181,42,145,42),(145,60,164,60),
                       (164,60,164,190),(164,190,254,190),(254,190,254,210)]:arrow(*coords)
        c.setFillColor(GRAY);c.setFont('ReportCN',8);c.drawString(350,35,'不选择或接续“最佳”分支')

# 1
add('GAME SCALING / TWO METHOD OPTIONS','small')
add('动态 Rubric Guidance\nopt1 与 opt2 实现及试跑报告','h1')
add('冻结 GameScaling-2B-S1 · MCU 铁矿归档 · 分支探索与时延权衡','h2')
add('交付两个独立运行选项：opt1 保留已有轨迹窗口刷新；opt2 在刷新时真实创建多个模拟器分支、短程执行，然后综合所有合格分支修改 guidance。初始化仍使用共享初始 rubric 池；分支探索发生在后续刷新。')
table([['选项','刷新证据','部署期间的世界'],['opt1','上次刷新以来的观察与实际动作','一个部署世界'],
       ['opt2','同一来源状态的 K 条近似重建分支 + 原轨迹窗口','部署世界不重置；分支世界独立']],[55,230,W-285])
add('本次结果','h2')
table([['配置','本场景分数','首次成功 tick','完整实跑耗时 s']]+[
    [label(r),'1/1' if r['result']['success'] else '0/1',r['result']['score']['first_success_step'],fmt(r['supervised_wall_seconds'])]
    for r in records],[110,100,130,W-340])
add('异步 opt2 本次未能在 episode 结束前发布新 guidance；其成功来自沿用初始规则的部署，不能归因于分支更新。当前 opt2 因此默认同步，--asynchronous 作为显式实验选项。')
add('分母 1 指唯一的 mine_iron_ore-s0001 场景；多个选项是该场景上的重复实验。不能写成 PPT 的 x/5，也不足以估计成功率提升。使用同一冻结模型，没有训练权重或加载 LoRA。')
add('“分支”目前是归档恢复 + 动作前缀回放，非精确隐藏状态克隆。报告把可用状态匹配、RGB 差异、额外模拟步、GPU 利用率和同步等待分别列出。','small')
page()
# 2
title(2,'Harness：共用 Actor，分开证据来源')
story.append(Diagram())
add('部署侧沿用原 MCU worker：300 个原生环境 tick、75 次四步动作包、原事件评分、原视频与日志。新代码只替换 policy factory；原 worker、原 prompt、原 decoder 和归档没有被改写。')
add('opt2 的一次刷新','h2')
table([['步骤','执行内容'],['1 取快照','冻结请求 tick 的 RGB、已经执行的完整动作前缀、当前 guidance；异步线程不读取未来部署状态。'],
 ['2 建立分支','K 个独立目录和进程，各自校验原始归档并回放前缀。采样 seed 由部署 seed、来源 tick、分支编号共同确定。'],
 ['3 检查与试跑','起点可用遥测匹配后，冻结同一 guidance，各分支运行 H ticks。不同 seed 不保证不同策略，需检查实际动作。'],
 ['4 综合与发布','把所有合格分支的起止图片和实际动作提供给 learner；按维度修改规则。少于两个合格分支则保留旧 guidance。']],[75,W-75])
add('分支 evaluator 仅记录在私有审计数据中；模型不读取事件分数、绝对坐标或“最佳分支”。Python 使用环境遥测筛除回放不匹配的分支，这一恢复校验依赖模拟器内部数据。','small')
page()
# 3
title(3,'Rubrics 与 Guidance 的范式')
add('Rubric 是固定的检查维度；guidance 是在当前证据下为各维度生成的条件式控制规则。维度由研究者设计，具体规则由冻结模型续写。')
table([['维度','检查内容'],['action_history','实际执行了什么、持续多久；区分意图与效果。'],
 ['aim','目标相对于准星的位置；何时保持或重新对准。'],['range','瞄准不等于可触及；移动之后重新观察距离。'],
 ['progress','区分破坏纹理、方块消失与捡到掉落物；暂时无变化不等于停滞。'],['next_action','给出一个立即动作与可见的复查条件。']],[110,W-110])
add('本次使用稳定格式 V2.1：显式前缀 “If the target ”，保留首个完整条件句，最多 45 词，拒绝动作 token、数字开头空条件和教程旁白。此检查只保证文本格式，不保证视觉判断准确，也不保证五个维度各不相同。')
add('同一来源状态下的实际规则','h2')
rows=[['版本 / 选项','action_history 规则']]
for r in [opt1,opt2]:
    paths=sorted((ep(r)/'guidance').glob('guidance-v*.json'))
    for path in paths[1:2]:
        d=json.loads(path.read_text()); rule=d['rubrics'].get('action_history',{}).get('text','(missing)')
        rows.append([f"{label(r)} / v{d['version']}\ntick={d.get('tick')}",rule])
table(rows,[130,W-130])
add('本次两种方法的 action_history 与 aim 都生成了近似同一句挖掘建议；opt2 加入分支证据后，第一轮主要只是增加了 “block” 一词。分支机制已运行，但维度区分和证据敏感性仍未改善到可以称为语义稳定。')
add('每次刷新仅轮换两个维度；未更新或格式失败的维度保留原文。所有分支是同一状态下的备选试验，不能把它们拼成一条连续经历，不能把分支中的事件记成部署已完成。')
page()
# 4
title(4,'刷新频率与时延预算')
add('调度（何时刷新）与 opt（用什么证据刷新）是两条独立轴。opt1 / opt2 均支持 periodic、model、hybrid；fixed / baseline 只适用于不分支的控制组。')
table([['机制','已有支持与本次设置'],['周期刷新','用原生环境 tick 计数。此次 periodic=48，即每 12 个四步动作包触发；最多 2 次，目标来源 tick 为 48 / 96。'],
 ['模型触发','hybrid/model 可每 24 ticks 做一次评估；STATE_CHANGED 在冷却后触发，连续两次 SUSPECTED_STALL 才触发；UNKNOWN 不视为确认停滞。本次对照为周期触发，不测试该机制。'],
 ['异步发布','后台生成期间继续用旧 guidance；只在动作边界整池发布。默认 max_staleness=80 ticks，年龄从来源 tick 计算，超龄丢弃；它是拒绝阈值，不是刷新间隔。'],
 ['预算','K=2、H=12、并发环境数=2、最多 48 exploration ticks、每个分支总墙钟上限 240 s。学习/监控 max_calls=20；分支 actor 另计，最多 12 次原生推理。']],[95,W-95])
add('成本关系','h2')
add('一次刷新额外工作 ≈ K 次环境启动 + K×来源 tick 的回放 + K×H 个试验 tick + 部分 rubric 生成。并行环境可以重叠 CPU 启动与运行，但 GPU 推理仍通过同一个队列串行执行。')
add('本次同步测试若两轮均执行满额：部署 300 ticks；分支 2×2×12=48 ticks；回放 2×48 + 2×96=288 ticks，另外还有环境初始化。它并不是“同样 300 ticks 的等计算量比较”。')
add('同一 GPU 单副本：部署 actor 优先级 0，分支 actor / learner 优先级 10；不能抢占已经开始的一次生成。后台只有一个待完成刷新，防止积压。episode 结束取消分支进程、拒绝晚到规则并记录 drain；被中断请求的成本可能只是下界。')
page()
# 5
title(5,'效果与 End-to-end 时间')
add('配对设置：同一场景、同一世界 seed、部署采样 seed=1701、同一初始 guidance 文件、同一稳定格式、同一原生 Actor 配方。该初始池来自此前同场景的起始观察，用于控制初始化差异，不代表跨场景探索训练。')
table([['配置','成功 / 首次 tick','最终收集量','总时长 s','平均决策等待 s','最大等待 s']]+[
 [label(r),f"{int(r['result']['success'])}/1 / {r['result']['score']['first_success_step']}",
  r['result']['score'].get('current_count'),fmt(r['supervised_wall_seconds']),fmt(r['policy_wait_seconds']['mean']),fmt(r['policy_wait_seconds']['max'])]
 for r in records],[83,94,66,77,95,W-415])
table([['配置','GPU 平均利用率','峰值显存 MiB','合格组 / 请求组','新更新 / 过期']]+[
 [label(r),fmt(r['gpu']['mean_util_percent'])+'%' if r['gpu'] else '—',fmt(r['gpu']['peak_memory_mib']) if r['gpu'] else '—',
  f"{r['method']['exploration_costs']['usable_groups']}/{r['method']['exploration_costs']['groups']}" if r['method'].get('exploration_costs') else '无分支',
  f"{sum(e['kind']=='applied' and e.get('source_tick',0)>0 for e in r['publication'])}/{sum(e['kind']=='stale_rejected' for e in r['publication'])}" if r['publication'] else '同步发布']
 for r in records],[90,110,103,102,W-405])
add('总时长取 supervisor 的完整 worker 生命周期，包含环境启动、探索、部署与退出清理，不含一次性的模型服务加载、报告生成与离线校验。最大决策等待对同步刷新尤为重要，均值会稀释等待峰值。GPU 每秒采样，统计 worker 记录开始至结果写出；包含 CPU 环境启动空档，不等于模型 kernel 的效率。','small')
table([['配置','setup ticks','replay ticks','branch ticks','分支 / 学习调用']]+[
 [label(r), r['method']['exploration_costs']['setup_ticks'] if r['method'].get('exploration_costs') else 0,
  r['method']['exploration_costs']['replay_ticks'] if r['method'].get('exploration_costs') else 0,
  r['method']['exploration_costs']['branch_ticks'] if r['method'].get('exploration_costs') else 0,
  str(r['method']['exploration_costs']['model_calls'] if r['method'].get('exploration_costs') else 0)+' / '+str(r['method']['guidance_costs']['model_calls'])]
 for r in records],[95,95,95,95,W-380])
add('setup ticks 仅统计分支公开 env.step 调用，不包括 reset 内部不可见 tick；取消或失败分支的计数可能是成本下界。', 'small')
add('可比性核对','h2')
add(f"初始 guidance 文件哈希是否一致：{len({r['initial_guidance_sha256'] for r in records}) == 1}。前 48 ticks 的实际动作哈希是否一致：{len({r['prefix48_sha256'] for r in records}) == 1}。所有完成运行均重新验证 300 步事件分数和原生动作解码。")
d1=[json.loads(x) for x in (ep(opt1)/'decisions.jsonl').read_text().splitlines()]
d2=[json.loads(x) for x in (ep(opt2)/'decisions.jsonl').read_text().splitlines()]
first_difference=next((a['from_step'] for a,b in zip(d1,d2) if a['actions']!=b['actions']),None)
add(f'两次同步运行首个动作差异在 tick={first_difference}，早于第一次刷新 tick=48。因而最终采集量的差异不能全部归因于分支证据；相同场景与 seed 未实现逐帧、全隐藏状态的完全复现。')
add('首次成功更早只描述这一条轨迹，不足以证明方法总体更好。特别是异步时，规则发布时刻受环境和推理速度影响，即使随机 seed 一致，后续策略输入也会不同。')
page()
# 6
title(6,'分支证据与恢复审计')
rows=[['来源 tick','分支','状态','试验/回放 tick','RGB MAE','耗时（组）s']]
for g in opt2['groups']:
    for b in g['branches']:
        raw=json.loads((ep(opt2)/f"guidance/exploration-{g['source_tick']:06d}/group.json").read_text())['results'][b['id']]
        rows.append([g['source_tick'],b['id'],b['status'],f"{raw.get('branch_ticks',0)}/{raw.get('replay_ticks',0)}",
                     fmt(b['audit']['rgb_mean_absolute_error']) if b['audit'] else '—',fmt(g['wall_seconds'])])
table(rows,[70,40,105,100,83,W-398])
add('两组中的两条完整动作轨迹均不同，首个动作包也不同；不同随机 seed 在本次实际产生了不同试验。', 'small')
add('RGB MAE 是 0–255 像素值的平均绝对差，只作审计；状态匹配不意味着 RGB 相同，也不证明隐藏状态相同。原始归档仍通过完整局部方块指纹校验，但在线回放末端没有持续体素查询；该处只比对现有位置/视角、物品栏、生命、装备与事件字段。')
for g in opt2['groups'][:1]:
    for b in g['branches']:
        folder=ep(opt2)/f"guidance/exploration-{g['source_tick']:06d}/branch-{b['id']}/episode"
        if not (folder/'after.png').exists(): continue
        add(f"tick {g['source_tick']} / 分支 {b['id']}：before → after",'small')
        ims=[Image(str(folder/x),width=(W-10)/2,height=(W-10)/2*360/640) for x in ('before.png','after.png')]
        story.append(Table([ims],colWidths=[W/2,W/2]));story.append(Spacer(1,7))
add('第一轮 12-tick 分支内没有新的确认采集。第二轮来源 tick=96 的部署前缀已在 tick=74 达到成功；分支末端 success=True 包含这一前缀成绩，不能归因于新试验。起点匹配失败不试跑，少于两个合格分支保留旧规则。短分支无事件也不证明控制无效。','small')
page()
# 7
title(7,'Trajectory、版本与实际发布时刻')
add('部署和探索保存为两类独立轨迹。部署记录是评分唯一来源；探索记录用于产生 guidance 的证据。')
table([['对象','字段 / 含义'],['部署决策','from_step, actions[4], generation, valid, guidance_version, guidance_sha256, policy_seconds'],
 ['部署逐步记录','step, info, score。原 scorer 对每一步重新计算，直到 300。'],
 ['探索请求','source_tick, executed prefix, guidance, branch_id, seed, horizon；审计指纹不进入模型 prompt。'],
 ['探索轨迹','before.png / after.png；decisions.jsonl；分开的 setup / replay / branch tick 成本；origin-audit.json。'],
 ['Guidance 版本','rubrics[axis].text / updated_tick / version，reason、accepted/rejected、模型调用成本与内容哈希。'],
 ['异步发布','source_tick → applied_at_tick；age_ticks；applied / stale_rejected / episode_end_discard。']],[110,W-110])
if async_runs:
    add('本次异步实际时间线','h2')
    rows=[['状态','来源 tick','处理 tick','年龄 tick','后台耗时 s']]
    for r in async_runs:
        for e in r['publication']:
            if e['kind'] in ('applied','stale_rejected','episode_end_discard'):
                rows.append([e['kind'],e.get('source_tick'),e.get('applied_at_tick',r['result']['steps']),e.get('age_ticks',r['result']['steps']-e.get('source_tick',0)),fmt(e.get('background_seconds'))])
    table(rows,[140,80,100,80,W-400])
add('本次异步只在 tick=4 安装了初始 v1，并未发布分支产生的新 guidance。来源 tick=48 的组耗时约 109.8 s；结束时其中一个分支进程仍待返回，于是取消、保留旧规则，drain 约 0.16 s。没有发生 stale_rejected 事件，实际状态是 episode_end_discard。该运行的任务成功不能作为分支刷新有效的证据。')
add('刷新频率不是“每隔固定墙钟秒数”。同步在来源状态等待，所以新规则可立即用于该状态；异步省掉这段阻塞，但可能得到很旧或 episode 结束后才完成的规则。因此必须报告“请求、生成、发布”三个时点，不能只报告 refresh_ticks。')
page()
# 8
title(8,'Trade-offs、限制与复现入口')
add('当前取舍','h2')
add('opt1 适合低等待的默认部署；opt2 提供实际试验过的备选行为证据，但归档恢复和前缀回放使成本随轨迹长度增长。K=2、H=12、最多两轮是本次受控预算；它控制了额外开销，也限制了分支能观察到的结果。')
add('同步 opt2 用于确认分支确实被综合并发布；异步 opt2 用于测量等待与过期之间的权衡。不要为了让异步实验“有更新”就无限放宽过期阈值。后续改善方向是可验证的运行中快照或预热环境池；本版本尚未实现这两项。')
add('此次没有证明：跨场景提升、最佳刷新间隔、最佳分支宽度/时域、精确反事实恢复、rubric 语义稳定。完整报告保留失败与取消记录。首次联调因部署遥测没有体素查询而报错，记录为基础设施失败，未计入任务成功率；修复改用现有遥测并明确声明局部方块未校验。')
add('入口与参数','h2')
add('运行入口：experiments/adaptive_guidance/mcu.py\n--opt opt1：保留轨迹刷新\n--opt opt2 --approximate-pilot：启用隔离分支刷新\nopt1 默认异步；opt2 默认同步；--asynchronous 显式开启 opt2 异步\n--branch-width 2 --branch-horizon 12 --branch-ticks 48\n--refresh-ticks 48 --max-refreshes 2 --mode periodic')
add('证据与复现文件','h2')
add('代码与命令说明：experiments/adaptive_guidance/README.md\n逐步评分与分支复核：experiments/adaptive_guidance/verify_opts.py\n本次运行根目录：/10623_GenAI/data/adaptive-opts\n本报告数据：verified-results.json\n运行脚本：run-pilot.sh / run-opt1.sh / run-async.sh\nGPU 原始采样：gpu.csv；测试日志：tests.log\n报告源文件：temp/build_guidance_opts_report.py','small')
add('验证：32 项 adaptive 单元测试与 15 项原 guidance 回归测试通过；原 worker / inference / prompt / decoder 的四项固定文件哈希保持一致。完成运行另逐步复核事件评分、动作解码与每条分支的部署前缀。','small')
add('本报告使用同时包含中文、拉丁字母和数字的嵌入字体；保留可提取文字，生成后逐页渲染检查。','small')

def footer(c,doc):
    c.setStrokeColor(TEAL);c.line(44,40,A4[0]-44,40)
    c.setFont('ReportCN',8);c.setFillColor(GRAY)
    c.drawString(44,27,'GameScaling · opt1 / opt2 · 单场景方法验证')
    c.drawRightString(A4[0]-44,27,str(doc.page))
path=OUT/'guidance_opt1_opt2_branch_report_zh.pdf'
SimpleDocTemplate(str(path),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=40,bottomMargin=53,
                  title='动态 Rubric Guidance：opt1 / opt2 分支探索报告',author='Minecraft-GenAI').build(story,onFirstPage=footer,onLaterPages=footer)
print(path)
