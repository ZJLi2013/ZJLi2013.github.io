# 从 human in the loop 到 human on the loop：agent-loop 低信任期复盘

[agent-loop](https://github.com/ZJLi2013/agent-loop) 是一套给 coding agent 用的工作流规则加 Harness（状态机、命令 runner、锁定的验收器）。它的出发点是 agentic everything：计划、执行、验收、评审都交给 agent，human 只在关键处拍板。v0.1 发布七周、合入 180 个 PR 之后，v0.2 的实际情况是另一幅样子：每个计划要 human 批，每个方向选择要 human 答，agent 跑偏要 human 喊停，按规格判对错的任务干脆整类交回 human 验收。

这里用两个概念区分 human 的位置。**human in the loop** 指 human 是循环里的必经一步，每一轮都要他过手才能继续；**human on the loop** 指循环自己转，human 在上面看读数、设边界、处理例外。前者一个人能带多少 agent，受他自己的验证带宽限制；后者不受。agent-loop 现在是前者。

Lauren Tan 在 AI Engineer 的演讲 [All Code Is Slop (Except Mine)](https://www.youtube.com/watch?v=O_zcc6Xl12g) 讲的正是怎么从前者走到后者。本文先把演讲精炼成一个框架，再把 agent-loop 从 v0.1 到 v0.2 的记录放进去对照：卡在哪、为什么卡住、v0.3 打算怎么走。

## 一、一条曲线、三个循环

![信任曲线：横轴是一个人同时指挥的 agent 数（1、1–5、5–10、10–20、几百、几千），纵轴是需要的信任](images/trust-curve.png)

演讲开头的这条曲线把 agent 数量和信任绑在一起。曲线前段最陡：从一个人盯 1 到 5 个 agent，走到 10 到 20 个，需要的信任增量最大；过了这一段，扩到几百、几千个只需要很少的额外信任。难的是第一跳。

第一跳难在哪，演讲结尾用三个循环回答：

![低信任、高信任、工厂三种循环：形状相同，变的是谁验证、谁启动](images/three-loops.png)

三个循环都是「agent 写代码、验证、发现问题、再写」。低信任循环里 agent 写的是 slop，验证的是 human，演讲者说大多数人卡在这里。高信任循环里 agent 写好代码，也由 agent 自己验证。工厂在高信任循环外加一个自动触发：工单、告警、定时任务直接把活派给 agent。

用前面的两个概念重述：低信任循环是 human in the loop，human 坐在验证那一格；高信任循环是 human on the loop，验证格换成 agent，human 只看结果和例外；到了工厂，human 连启动都不管，只设触发条件和策略。两次跃迁的顺序不能换，演讲反复说 "don't automate a bad loop"：低信任循环加上自动触发，产出的是批量 slop，验证格里的 human 只会更忙。

把 human 换出验证格，演讲给的办法是按一个倒金字塔投入：

![投入金字塔：codebase、static analysis、verification、prose、human review，越往下成本越高](images/pyramid.png)

最上面是代码本身（API 设计、架构），往下依次是静态分析（lint、类型、测试、CI）、验证（运行时、形式化）、散文（rules、skills、AGENTS.md），最底下是 human 评审。上两层是确定性的，越往下越贵、越依赖判断。时间先花在上面。支撑这个顺序的有三个做法。

**纠正变成检查。** 每次纠正 agent，先想能不能把它变成确定性检查，而不是在 rules 里加一行。散文承载纠正有三种失效：没有东西强制执行；agent 会把一次小纠正当成永远不能破的规矩；agent 会在注释里写下为什么这个 quick fix 合理，辩解随代码一起被复制。她举的例子是一行 `setTimeout` 绕开一次闪烁，agent 说正式修复「改动太大」；三周后这行被复制进共享模块，再过两周全应用有 183 个定时器。她的团队从 7 月到 11 月累计加了 167 条 lint，每条对应一类再也不用在评审里抓的问题。lint 的报错直接写根因和改法，免得 agent 换个写法绕过去。

**让错误写法没有入口。** 需要细致判断才能用好的东西直接禁掉，约束写进结构。她的 Dune 框架在产品代码里禁用 React 的 `useEffect`，只留在框架内部；渲染进程与主进程分成两个顶层目录，依赖分析禁止互相 import。agent 不读任何说明也会遵守。

**验证是投入的大头。** 她引了 Cindy Sridharan 隔六个月的两条推文。5 月，Sridharan 说一周内好几个带细微 bug 的 AI PR 被合并，修了好几天，「速度」并没有上去；11 月，她说这些问题已经不再遇到，当初缺的是她现在用的验证流程，日常 token 约 70% 花在验证补丁上，20% 到 30% 花在生成补丁上。

![Sridharan 的验证手段，按合并前、部署、发布、发布后排成四列](images/verification-lifecycle.png)

这张表的要点是验证覆盖整个生命周期，合并前那一列只是其中一段。演讲者的补充是这些技术都不新，以前写和维护太贵，agent 把成本降了下来。她自己的验证分两类。运行时验证让 agent 用一个固定的 CLI 驱动真实应用，配一份 feature map，写清楚有哪些功能、用户怎么走到、什么能证明它工作。形式化验证用 TLA+ 穷举跨设备通知流程的状态，用 Lean 证明自研的虚拟列表不会闪烁，她自己说仍在实验。

做完这些，她的评审对象从 diff 换成了验证产物（视频、截图、状态图），大多数 PR 由 agent 自己合并。按她的自述，团队 10 月合并了一万多个 PR，回滚率稳定在 0.5% 左右。

## 二、agent-loop 卡在曲线最左端

agent-loop v0.1 的设计已经朝「agent 验证」去了：Harness 锁定 verifier 的命令与文件，记录证据指纹，任务未验证或证据过期时，完成门拒绝 agent 声明完成；计划和任务的边界上各有一个模型 reviewer。v0.2 在这个方向上又走了一步：要交给 human 的推荐，先过独立 reviewer，reviewer 能定的直接执行。

按循环图逐格对照，v0.2 仍是低信任循环。human 在验证格里的位置很具体：每个计划要过 Human Review Gate；reviewer 标了 `human: true` 的选择、task reviewer 的 `ask_human` 要 human 答；agent 跑偏要 human 发 `pause --require-revision` 纠正。v0.2 还把「对错由规格或 human 偏好决定」的任务（文档改写、按规格修 bug、重构、配置、规则条文）整类划出 loop，直接交 human 验收。这条范围收窄本身就承认了，这类工作的验证者只能是 human。

![把 v0.2 套进低信任循环：验证格由项目 verifier、读文档的检查和 human 三部分组成，human 是必经一步；发现问题靠 human 纠偏，纠正多落成规则文字](images/fig-v02-loop.png)

[v0.2 的复盘](https://github.com/ZJLi2013/agent-loop/blob/v0.2.0/docs/releases/v0.2.0.md#what-seven-weeks-of-use-showed)记下的现象，正好对应低信任循环卡住的四个原因。

**纠正落在散文层。** 复盘写道，大多数缺陷的修法是新增或改写规则文字；agent 通过 self-report 提的 4 个 open issue 里，3 个提议再加一条规则（[#304](https://github.com/ZJLi2013/agent-loop/issues/304)、[#305](https://github.com/ZJLi2013/agent-loop/issues/305)、[#306](https://github.com/ZJLi2013/agent-loop/issues/306)）。规则的体量也在涨，v0.2 不得不把 7 个不属于任务生命周期的 skill 移到外部 pack，主仓库的 skill 因此少了约 2,000 行。演讲说的散文失效在这里同样成立：规则没有执行者，只能靠 agent 读到并照做；一次具体的纠正写进规则，就对所有项目生效。

![v0.1.0 到 v0.2.0 的 183 个 PR 按合并时间排开，颜色是主要改动落点；规则与 skill 文字占 70 个，最后一周尤其集中](images/fig-pr-timeline.png)

PR 记录里看得更直接：两个版本之间合并的 183 个 PR，主要改动落在规则与 skill 文字上的有 70 个，最多；发版前最后一周的 32 个 PR 里占了 20 个。

**用模型 reviewer 顶替 human 验证。** plan reviewer、task reviewer、进入实验前的 entry restatement、CLOSE 前的文档 lint，这些 v0.2 加强的机制读的都是文档：设计写没写全、记录在不在该在的位置、链接通不通。复盘的说法是 Harness 增长了约 2,600 行，增长在记录生命周期、文档 lint、评审记录和迁移上，状态机一行没变；任务产出对不对，仍交给各项目自带的 verifier 和读文档的模型 reviewer。落到循环图上，验证格里的 human 被部分换成了读文档的模型，没有换成运行产出的 agent。读文档的模型判断不了产出对错，最后那一下仍要 human。

![Harness 净增 2,623 行：文档 lint 与记录生命周期 1,371 行，验收门与执行 681 行，模型评审 571 行，状态机 protocol.py 0 行](images/fig-harness-growth.png)

**介入有记录，没有读数。** Harness 留下的记录覆盖不全：计划评审的审批与逐项回应会保留，pause 文件在恢复后删除，task review 的决定每轮覆盖；作者本地还有一份跨项目的决策日志，human 每回答一次选择、每纠正一次 agent 的做法，agent 就追加一行，同一做法第二次被纠正时起草一条规则改动。这些记录的用途是把纠正沉淀成规则，从没被换算成一个数：每个通过验证的任务，human 介入了几次。决策日志按事件记，不对应到任务，算不出分母；Harness 的记录对应到任务，纠偏、`ask_human` 和打回却留不过任务结束。没有这个数，就说不清哪次改动让 human 少操心了，曲线上的位置有没有移动也无从判断。现有记录本身还不准：agent 自己发起的 pause 会被记成 human 发起的（[#302](https://github.com/ZJLi2013/agent-loop/issues/302)）。

**散文层没有测试。** v0.2 规定，改变决策的规则改动要用 behavior replay 验收：写几个合成场景，在改动前后各跑一遍，记录模型的动作。这是给散文做测试的正确方向，可每份回放写完就留在 PR 里，后续改动同一条规则时没有常驻的回归集去重跑。v0.2 留下的 7 份回放记录都在 `docs/study/` 下，`tests/` 里一份也没有。

站得住的部分恰好是确定性的那几样。锁定 verifier、证据指纹、完成门从 v0.1 到 v0.2 都没改设计，只做了扩展（锁住 verifier 读的文件、声明证据文件）。它们不管 agent 怎么解释，只看命令有没有通过、证据有没有过期。

把这些放回金字塔，agent-loop 两个版本的投入顺序是倒过来的：散文和模型评审最多，确定性检查较少，让 agent 运行产出的验证几乎没有。

![左边是演讲建议的倒金字塔；右边是 183 个 PR 按主要改动落点归到各层：状态与执行门 14、文档与记录检查 22、运行时验证 0、规则与 skill 文字 70、模型评审 22](images/fig-pr-layers.png)

按 PR 数算：落在确定性检查上的 36 个，其中 22 个检查的是文档与记录；运行时验证一层是 0，没有一个 PR 让 agent 去跑训练、评测或测试套件来判产出对错。归类按每个 PR 改动行数最多的那一类文件：`rules/` 与 `skills/` 算散文，Harness 按模块分成评审、文档与记录、状态与执行三类。183 是两个 tag 之间按合并时间数的，比发版说明的 180 多出几个重复落地的 PR（如 #85 与 #87）。

## 三、v0.3：把 human 从验证格里换出来

[v0.3 的路线图](https://github.com/ZJLi2013/agent-loop/blob/v0.2.0/ROADMAP.md)只做第一跳，按演讲的顺序排了五件事。

**先装读数。** 统计每个通过验证的任务需要几次 human 介入（纠偏、回答 `ask_human`、批准 `human: true` 项），按项目、按版本报告；reviewer 的打回单列，因为没有 human 参与。装之前要做两件事：建一份任务结束后仍保留的介入记录，并修好 #302，否则读数从第一天就是错的。没有这个数，后面四件事做没做对都无法判断。

**同一类纠正第二次出现，落点从规则换成检查。** 触发条件 v0.2 已经有了：同一做法第二次被纠正，就起草一份改动。但起草出来的是规则条文，要么改写已有的一条，要么新加一段。v0.3 保留这个触发，换掉落点：先写成项目 verifier、lint 规则或 guard 测试，写不成才落成规则文字。`rules/` 与 `skills/` 的总体量在 CI 里报出来，让体量增长的 PR 写明理由。这对应演讲的「纠正变成检查」，也就是把投入从金字塔的散文层往上搬。

**verifier 像用户那样运行产出。** 今天的 verifier 是项目自带的任意命令。v0.3 要的是：实验类任务跑训练或评测、读出指标，给上游的补丁跑上游自己的测试套件。完成的判据是在选定的工作流上，这个 verifier 能接受一份合法输出、拒绝一份已知的坏输出。这对应演讲的运行时验证，也是把读文档的模型换成运行产出的 agent 的那一步。

**回放变成常驻 eval。** 过去为规则改动写的回放收成一套能跑的集合，每次改规则、skill 或 reviewer prompt 都重跑，至少用两种模型执行，另由一个模型判定。散文层消灭不了，但可以像代码一样有回归测试。

**只留有用的评审层。** 统计 plan reviewer 和 task reviewer 的 must 项有多少真改变了结果，很少改变结果的层撤掉，它查的东西下沉到 Harness 或项目 verifier。这对应演讲里评审缩成看验证产物：评审层要证明自己有用才留下。

验收也写成了数：至少在一个真实工作流上，human 介入率在一个版本内低于基线，同时合并后发现的缺陷不增加。介入率不动，就回头重审这个顺序，先不加新机制。并行和云端编排明确不在 v0.3，那是工厂那一跳，要等 human 不再逐个任务评审之后才值得建。

## References

- Lauren Tan, *All Code Is Slop (Except Mine)*, AI Engineer, 2026-11：[视频](https://www.youtube.com/watch?v=O_zcc6Xl12g)、[演讲页](https://ai.engineer/talks/O_zcc6Xl12g-all-code-is-slop-except-mine)
- Cindy Sridharan（[@copyconstruct](https://x.com/copyconstruct)）2026-05-15 与 2026-11-05 的推文；转述见 Martin Fowler, [Fragments: November 10](https://martinfowler.com/fragments/2026-11-10.html)
- agent-loop：[v0.1.0 release](https://github.com/ZJLi2013/agent-loop/blob/v0.1.0/docs/releases/v0.1.0.md)、[v0.2.0 release](https://github.com/ZJLi2013/agent-loop/blob/v0.2.0/docs/releases/v0.2.0.md)、[CHANGELOG](https://github.com/ZJLi2013/agent-loop/blob/v0.2.0/CHANGELOG.md)、[ROADMAP](https://github.com/ZJLi2013/agent-loop/blob/v0.2.0/ROADMAP.md)、[#302](https://github.com/ZJLi2013/agent-loop/issues/302)

---

*AI 使用说明：初稿由 Cursor agent（Claude）根据演讲转写稿、agent-loop 的 release notes、CHANGELOG、ROADMAP 与 issue 起草，作者审阅并修改后发布。第一节的 4 张图是演讲幻灯片截图，版权归原作者；第二节的 4 张图由 agent 用 matplotlib 从 agent-loop 的 PR 记录与 git diff 绘制，不是生成图。*
