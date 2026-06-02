# 第十一章 Agentic-RL

## 11.1 从 LLM 训练到 Agentic RL

你有没有想过：为什么 ChatGPT 能写诗、翻译、聊天，但让它帮你订个外卖、改个 bug、分析个仓库，就常常力不从心？原因很简单——对话和"干活"是两回事。聊天只需要一轮一答，但做事需要多步决策、调用工具、应对意外。怎么让 AI 从"嘴上功夫"进化成"干活高手"？答案就是 <strong>Agentic RL</strong>（基于强化学习的智能体训练）。

本章将为 HelloAgents 框架引入强化学习训练能力，手把手教你训练出具备推理、工具使用等高级能力的智能体。路线很清晰：先搞懂 LLM 训练的基础知识，再依次拿下监督微调（SFT）和群组相对策略优化（GRPO），最终拼出一条完整的智能体训练 pipeline。

### 11.1.1 从强化学习到 Agentic RL

第二章的 2.4.2 节已经介绍过强化学习的基本概念。<strong>强化学习（Reinforcement Learning，RL）</strong>——简单说就是"让 AI 在不断试错中学会做事"。一个智能体在环境里采取行动、观察结果、获得奖励，目标是学到一套策略，让长期累积奖励最大化。

现在把这个套路搬进 LLM 的世界。想象一个数学解题智能体，面对这道题：

```
问题: Janet's ducks lay 16 eggs per day. She eats three for breakfast
every morning and bakes muffins for her friends every day with four.
She sells the remainder at the farmers' market daily for $2 per fresh
duck egg. How much in dollars does she make every day at the farmers' market?
```

这道题需要多步推理：先算出 Janet 每天剩余的鸡蛋（16 - 3 - 4 = 9），再算收入（9 x 2 = 18）。放在强化学习框架里：

- <strong>智能体</strong>:基于 LLM 的推理系统
- <strong>环境</strong>:数学问题和验证系统
- <strong>状态</strong>:当前的问题描述和已有的推理步骤
- <strong>行动</strong>:生成下一步推理或最终答案
- <strong>奖励</strong>:答案对不对（正确 +1，错误 0）

那传统监督学习有什么问题呢？三个硬伤：第一，模型只能模仿训练数据，数据里没出现过的解题路径它学不会；第二，模型是被动学习，不会主动探索更好的方法；第三，多步推理任务很难用"模仿"来优化中间步骤，因为正确的中间步骤并不在训练数据里。

强化学习提供了新思路。让智能体自己生成多个候选答案，根据答对答错获得奖励，它就能慢慢摸清：哪些推理路径更靠谱、哪些步骤是关键、甚至发现比人类标注还巧妙的解法<sup>[8]</sup>。这就是 Agentic RL 的核心：<strong>把 LLM 当成一个可学习的策略，嵌入到"感知 → 决策 → 执行"的循环中，用强化学习来训练它在多步任务中的表现</strong>。

### 11.1.2 LLM 训练全景图

要理解 Agentic RL，得先搞清楚一个大模型是怎么"炼"出来的。像 GPT、Claude、Qwen 这些强大的 LLM，一般要经历两个阶段：<strong>预训练（Pretraining）</strong>和<strong>后训练（Post-training）</strong>。图 11.1 展示了从"语言模型"到"对话助手"的完整路线。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-1.png" alt="" width="85%"/>
  <p>图 11.1 LLM 训练全景图</p>
</div>

<strong>预训练阶段</strong>——你可以把它想象成"让模型读遍天下书"。这个阶段用海量文本数据（通常是 TB 级别）进行训练，方式叫<strong>因果语言建模（Causal Language Modeling）</strong>，也叫<strong>下一个词预测（Next Token Prediction）</strong>。说白了就是：给模型一段话，让它猜下一个词是什么。猜错了就调整参数，猜对了就强化。训练信号完全来自文本本身，不需要人工标注，所以叫"自监督学习"。

给定一个文本序列 $x_1, x_2, ..., x_t$，模型需要预测下一个词 $x_{t+1}$:

$$
\mathcal{L}_{\text{pretrain}} = -\sum_{t=1}^{T} \log P(x_t | x_1, x_2, ..., x_{t-1}; \theta)
$$

其中 $\theta$ 是模型参数。你可以把这个公式理解为：模型的目标就是让预测正确词的概率尽可能大。举个例子，给定"The cat sat on the"，模型应该猜出下一个词最可能是"mat"。通过在海量文本上反复做这种"猜词"训练，模型逐渐学会语法规则、语义关系、世界知识，还有一丁点基础推理能力。

预训练阶段的特点：数据量巨大、计算成本高，学到的是通用语言能力，训练信号从文本中自动构造，不需要人工标注。

<strong>后训练阶段</strong>——解决"能力很强但不会做人"的问题。预训练后的模型就像一个读过很多书但没上过班的毕业生：它能写文章，但不知道什么叫"听指令"；它什么都能说，但分不清什么该说什么不该说；它没有对话意识，也不知道怎么用对话的方式跟人交流。后训练就是"岗前培训"，目标是让模型对齐人类的偏好和价值观。

后训练通常分三步走。

第一步是<strong>监督微调（SFT）</strong><sup>[15]</sup>——手把手教模型"怎么说话"。训练数据是人工准备的（prompt， completion）对，也就是"问题 → 标准答案"的例子。训练目标和预训练类似，还是最大化正确输出的概率：

$$
\mathcal{L}_{\text{SFT}} = -\sum_{i=1}^{N} \log P(y_i | x_i; \theta)
$$

SFT 的特点：数据量不用太大，但需要人工精心标注；见效快，主要让模型学会任务格式和基本能力。

第二步是<strong>奖励建模（RM）</strong>。SFT 后的模型虽然学会了"格式"，但回答质量参差不齐。怎么判断哪个回答好、哪个差？这需要一个"裁判"——也就是<strong>奖励模型（Reward Model）</strong><sup>[13,14]</sup>。裁判的训练方式很直觉：给它同一个问题的两个回答，告诉它哪个更好（chosen），哪个更差（rejected），让它学会打分。

$$
\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l)} [\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))]
$$

其中 $r_\phi(x, y)$ 是奖励模型，输入(提示，回答)对，输出质量分数；$y_w$ 是更好的回答（chosen），$y_l$ 是更差的回答（rejected）。你可以理解为：训练目标就是让裁判给好回答打高分、给差回答打低分。

第三步是<strong>强化学习微调</strong>。有了"裁判"打分，就可以用强化学习来优化模型了。经典算法是 PPO（Proximal Policy Optimization）<sup>[1]</sup>，目标函数如下：

$$
J_{\text{PPO}} = \mathbb{E}_{x, y \sim \pi_\theta} [r_\phi(x, y)] - \beta \cdot D_{KL}(\pi_\theta || \pi_{\text{ref}})
$$

其中 $\pi_\theta$ 是当前策略（也就是语言模型），$\pi_{\text{ref}}$ 是参考策略（可以理解为"基准线"，通常是 SFT 模型），$D_{KL}$ 是 KL 散度，$\beta$ 是平衡系数。这个公式的意思很直白：<strong>尽可能拿高分，但别跑太偏</strong>。KL 散度惩罚就像一根"绳子"，防止模型为了拿高分而走极端、产生胡言乱语。

传统 RLHF（Reinforcement Learning from Human Feedback）<sup>[5]</sup> 需要大量人工标注偏好数据，成本非常高。于是研究者提出了 RLAIF（Reinforcement Learning from AI Feedback）<sup>[7]</sup>——让 GPT-4 这样的强模型当"AI 裁判"代替人类标注员。流程是：先用 SFT 模型生成多个候选回答，再让 AI 裁判评分排序，然后训练奖励模型，最后做强化学习。实验表明，RLAIF 的效果接近甚至超过 RLHF，但成本大幅降低<sup>[11]</sup>。

### 11.1.3 Agentic RL 的核心理念

了解了 LLM 的基础训练流程，下面来看 Agentic RL 和传统训练方法到底有什么不同。传统后训练（学术界叫 PBRFT：Preference-Based Reinforcement Fine-Tuning）本质上是在优化<strong>单轮对话质量</strong>——给一个问题，生成一个回答，评分完事。这对付聊天助手够用了，但对于需要多步推理、调用工具、长期规划的智能体任务，就明显不够了。

<strong>Agentic RL</strong> 是一种新范式。它把 LLM 当作一个可学习的策略，放进一个顺序决策的循环里——智能体要在动态环境中跟外部世界交互，执行多步行动来完成复杂任务，从中间反馈中学习，并优化长期累积奖励而非单步奖励。

举个例子你就明白了。在 PBRFT 场景下，用户问"请解释什么是强化学习"，模型一把梭生成完整回答，然后拿一个总分。而在 Agentic RL 场景下，用户请求"帮我分析这个 GitHub 仓库的代码质量"，智能体得走好几步：先调用 GitHub API 获取仓库信息，成功了得 +0.1 奖励；再读取主要代码文件，又得 +0.1；然后分析代码质量，得 +0.2；最后生成报告质量高，得 +0.6。总奖励是各步累积：1.0。

看到区别了吗？Agentic RL 的关键词是：多步交互、每步行动改变环境、每步都有反馈、优化的是整个任务的完成质量。

如果要用数学语言描述，两者都可以套进<strong>马尔可夫决策过程（Markov Decision Process，MDP）</strong>框架。MDP——简单说就是"在每一步，你只需要根据当前状态做决策，不需要考虑更早的历史"。它由五元组 $(S, A, P, R, \gamma)$ 定义：状态空间 $S$、行动空间 $A$、状态转移函数 $P(s'|s,a)$、奖励函数 $R(s,a)$ 和折扣因子 $\gamma$。下面从 MDP 角度把 PBRFT 和 Agentic RL 做个对比。

<div align="center">
  <p>表 11.1 PBRFT 与 Agentic RL 对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-1.png" alt="" width="85%"/>
</div>

先看<strong>状态</strong>。PBRFT 的状态很简单，$s_0 = \text{prompt}$，就是用户那句话，全程就一步（$T=1$），状态不变。Agentic RL 的状态是动态演化的，$s_t = (\text{prompt}, o_1, o_2, ..., o_t)$，其中 $o_t$ 是第 $t$ 步的观察（比如工具返回的结果、环境的反馈）。你可以把 PBRFT 想象成"一锤子买卖"，而 Agentic RL 像"边干边看、随时调整"。

再看<strong>行动</strong>。PBRFT 的行动只有文本生成，$a = y \sim \pi_\theta(y|s_0)$。Agentic RL 的行动空间丰富得多，$a_t \in \{a_t^{\text{text}}, a_t^{\text{tool}}\}$——既能"想"（生成思考过程或回答），也能"做"（调用计算器、搜索引擎等工具）。

在<strong>转移函数</strong>方面，PBRFT 压根没有状态转移，$P(s'|s,a) = \delta(s' - s_{\text{terminal}})$，一拍即合、一答即止。Agentic RL 的状态则随着行动和环境不断变化，$s_{t+1} \sim P(s_{t+1}|s_t, a_t)$。比如调用了搜索工具，状态里就会多出搜索结果，为下一步决策提供新信息。

在<strong>奖励</strong>方面，PBRFT 只有单步奖励 $r(s_0, y)$，任务结束时给一次分，通常由奖励模型给出。Agentic RL 的奖励是多步的，可以在中间步骤就给予反馈：

$$
R_{\text{Agentic}} = \sum_{t=0}^{T} \gamma^t r(s_t, a_t)
$$

其中 $\gamma \in [0,1]$ 是折扣因子——你可以理解为"对未来的奖励打个折"，越远的奖励打的折越多。$r(s_t, a_t)$ 可以是稀疏奖励（只在任务完成时给，比如答对了 +1）、密集奖励（每步都给，比如工具调用成功 +0.1），或者两者结合。

在<strong>目标函数</strong>方面，PBRFT 最大化的是单步期望奖励：

$$
J_{\text{PBRFT}}(\theta) = \mathbb{E}_{s_0, y \sim \pi_\theta} [r(s_0, y)]
$$

Agentic RL 则最大化累积折扣奖励：

$$
J_{\text{Agentic}}(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[\sum_{t=0}^{T} \gamma^t r(s_t, a_t)\right]
$$

其中 $\tau = (s_0, a_0, s_1, a_1, ..., s_T)$ 是完整的<strong>轨迹（trajectory）</strong>——也就是智能体从头到尾的完整"行动路线"。

这种转变不只是技术细节的差异，而是思维方式的根本切换。打个比方：PBRFT 就像"只看期末考试成绩"，Agentic RL 则像"考察整个学期的作业、实验、小测、期中和期末"。PBRFT 关注"怎么写好一个回答"，Agentic RL 关注"怎么完成一个复杂任务"。前者优化的是语言表达，后者优化的是行动策略；前者是单步决策，后者是多步规划。这种转变让 LLM 从"聊天助手"进化为"自主智能体"——能主动找信息、知道何时该用工具、为了最终目标愿意走"弯路"、能从错误中学习。

Agentic RL 要赋予 LLM 智能体六大核心能力，如图 11.2 所示。下面逐个拆解。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-2.png" alt="" width="85%"/>
  <p>图 11.2 Agentic RL 的六大核心能力</p>
</div>

<strong>推理（Reasoning）</strong>——让智能体学会"动脑子"。传统的思维链（CoT）提示依赖少样本示例，泛化能力有限；SFT 只能模仿训练数据中的推理模式，遇到没见过的题型就抓瞎。强化学习的优势在于：通过试错学习有效的推理策略，甚至能发现训练数据里没有的推理路径，学会"什么时候该深思熟虑、什么时候可以快速作答"。形式化地说，给定问题 $q$，智能体需要生成推理链 $c = (c_1, c_2, ..., c_n)$ 和最终答案 $a$。奖励函数通常设计为 $r(q, c, a) = 1$ if $a = a^*$ else $0$，训练目标是 $\max_\theta \mathbb{E}_{q, (c,a) \sim \pi_\theta} [r(q, c, a)]$。通过这种方式，模型学会的是生成高质量推理链，而不只是死记硬背答案。

<strong>工具使用（Tool Use）</strong>——让智能体学会"借力"。在工具使用任务中，行动空间扩展为 $a_t \in \{a_t^{\text{think}}, a_t^{\text{tool}}\}$，其中 $a_t^{\text{think}}$ 是生成思考过程，$a_t^{\text{tool}} = (\text{tool\_name}， \text{arguments})$ 是调用工具。强化学习教会智能体三个关键判断：什么时候需要用工具？该选哪个工具？多个工具怎么配合？比如解数学题时，智能体要自己判断：这步用计算器更靠谱，那步用代码解释器，有些步骤直接推理就行。

<strong>记忆（Memory）</strong>——让智能体学会"记笔记"。LLM 的上下文窗口有限，装不下所有历史信息；静态的 RAG 检索策略又无法针对具体任务做优化。强化学习可以教智能体学会管理记忆：什么信息值得记？什么时候该更新？什么时候该忘？这很像人的工作记忆——我们会主动筛选和管理脑子里的信息，记住重要的、丢掉无关的。

<strong>规划（Planning）</strong>——让智能体学会"画路线图"。传统的 CoT 是一条道走到黑的线性思考，无法回头；提示工程用的是静态规划模板，遇到新情况就不灵了。强化学习让智能体学会动态规划：通过试错发现有效的行动序列，学会权衡短期和长期收益。举个例子，在多步任务中，智能体可能需要先执行一些看似"绕弯子"的步骤（比如收集更多信息），才能最终成功完成任务。

<strong>自我改进（Self-Improvement）</strong>——让智能体学会"复盘"。强化学习让智能体学会回头看自己的输出：哪步做错了？失败原因是什么？下次该怎么调整？这种能力使得智能体可以在没有人工干预的情况下持续进化，就像人"吃一堑长一智"。

<strong>感知（Perception）</strong>——让智能体"看得见"。这指的是理解多模态信息的能力。比如，强化学习可以提升视觉推理能力，让模型学会使用视觉工具、进行视觉规划。这样一来，智能体不光能读懂文字，还能理解和操作视觉世界。

### 11.1.4 HelloAgents 的 Agentic RL 设计

理论讲够了，接下来看看 HelloAgents 怎么落地。

技术选型上，我们集成了 <strong>TRL（Transformer Reinforcement Learning）</strong>框架<sup>[9]</sup>，模型选用 <strong>Qwen3-0.6B</strong><sup>[10]</sup>。TRL 是 Hugging Face 出品的强化学习库，成熟稳定、开箱即用。Qwen3-0.6B 是阿里云的小型语言模型，只有 0.6B 参数——在普通 GPU 上就能训练，性能不错还开源免费，非常适合学习和实验。

HelloAgents 的 Agentic RL 模块采用四层架构，如图 11.3 所示。从底向上看：

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-3.png" alt="" width="85%"/>
  <p>图 11.3 HelloAgents Agentic RL 架构</p>
</div>

最底层是<strong>数据集层</strong>，包含<code>GSM8KDataset</code>类、<code>create_sft_dataset()</code>和<code>create_rl_dataset()</code>函数，负责加载数据和格式转换。第二层是<strong>奖励函数层</strong>，包含<code>MathRewardFunction</code>基类和三种具体奖励（<code>AccuracyReward</code> 准确率奖励、<code>LengthPenaltyReward</code> 长度惩罚、<code>StepReward</code> 步骤奖励），负责定义"什么是好的行为"。第三层是<strong>训练器层</strong>，封装了<code>SFTTrainerWrapper</code>和<code>GRPOTrainerWrapper</code>，处理具体的训练逻辑并支持 LoRA。最顶层是<strong>统一接口层</strong>，通过<code>RLTrainingTool</code>一个入口搞定所有操作：<code>action="train"</code>（训练模型）、<code>action="load_dataset"</code>（加载数据集）、<code>action="create_reward"</code>（创建奖励函数）、<code>action="evaluate"</code>（评估模型）。

### 11.1.5 快速上手示例

理论先了解到这里，我们先动手跑一遍完整流程，有个直观感受。由于这一章理论多、实战调试也繁琐，重点放在"学会用"而不是"造工具"。首先安装 HelloAgents 框架：

```bash
# 安装HelloAgents框架(第11章版本)
pip install "hello-agents[rl]==0.2.5"

# 或者从源码安装
cd HelloAgents
pip install -e ".[rl]"
```

然后运行快速训练示例。这段代码做了三件事：SFT 训练教模型基本的推理格式和对话模式，GRPO 训练用强化学习优化推理策略提升准确率，最后在测试集上评估训练效果。

```python
import sys
import json

from hello_agents.tools import RLTrainingTool

# 创建RL训练工具
rl_tool = RLTrainingTool()

# 1. 快速测试:SFT训练(10个样本，1个epoch)
sft_result_str = rl_tool.run({
    "action": "train"，
    "algorithm": "sft",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/quick_test_sft",
    "max_samples": 10,      # 只用10个样本快速测试
    "num_epochs": 1,        # 只训练1轮
    "batch_size": 2,
    "use_lora": True        # 使用LoRA加速训练
})

sft_result = json.loads(sft_result_str)
print(f"\n✓ SFT训练完成,模型保存在: {sft_result['output_dir']}")

# 2. GRPO训练(5个样本,1个epoch)
grpo_result_str = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",  # 使用基础模型
    "output_dir": "./models/quick_test_grpo",
    "max_samples": 5,       # 只用5个样本快速测试
    "num_epochs": 1,
    "batch_size": 2,        # 必须能被num_generations(8)整除,使用2
    "use_lora": True
})

grpo_result = json.loads(grpo_result_str)
print(f"\n✓ GRPO训练完成,模型保存在: {grpo_result['output_dir']}")

# 3. 评估模型
eval_result_str = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/quick_test_grpo",
    "max_samples": 10,      # 在10个测试样本上评估
    "use_lora": True
})

eval_result = json.loads(eval_result_str)
print(f"\n✓ 评估完成:")
print(f"  - 准确率: {eval_result['accuracy']}")
print(f"  - 平均奖励: {eval_result['average_reward']}")
print(f"  - 测试样本数: {eval_result['num_samples']}")

print("\n" + "=" * 50)
print("🎉 恭喜!你已经完成了第一个Agentic RL模型的训练!")
print("=" * 50)
print(f"\n模型路径:")
print(f"  SFT模型: {sft_result['output_dir']}")
print(f"  GRPO模型: {grpo_result['output_dir']}")
```

这个快速示例展示了完整的训练流水线。另外提醒一下：跑完之后准确率很低是正常的——模型只见过 0.7% 的训练样本，而且只训练了一轮。后续章节会教你用全量数据和更多轮次来提升效果。

## 11.2 数据集与奖励函数

强化学习训练有两大基石：<strong>数据集</strong>和<strong>奖励函数</strong>。数据集定义了"学什么"，奖励函数定义了"什么是好的"。这一节就来搞定这两个东西。

### 11.2.1 GSM8K 数学推理数据集

为什么选数学推理作为训练任务？三个理由：第一，数学题有明确的对错，可以自动评估，不需要人工打分；第二，解题过程天然是多步推理——分解问题、逐步推导，正好是智能体该训练的能力；第三，学到的推理能力能迁移到其他领域。相比之下，开放式问题（比如"如何学编程？"）的答案对错很难客观衡量。

<strong>GSM8K（Grade School Math 8K）</strong><sup>[4]</sup> 是一个高质量的小学数学应用题数据集。如表 11.2 所示，它包含 7,473 个训练样本和 1,319 个测试样本，难度为小学 2-8 年级水平，全是应用题，每道题需要 2-8 步推理才能解出。

<div align="center">
  <p>表 11.2 GSM8K 数据集统计</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-2.png" alt="" width="85%"/>
</div>
来看一个典型题目：

```
问题: Natalia sold clips to 48 of her friends in April, and then she sold half 
      as many clips in May. How many clips did Natalia sell altogether in April 
      and May?

答案: Natalia sold 48/2 = <<48/2=24>>24 clips in May.
      Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
      #### 72

最终答案: 72
```

这道题需要两步推理：先算 5 月份卖了多少（48 的一半），再算总数。答案里的 `<<48/2=24>>` 是中间计算的标记，`#### 72` 标记最终答案。这种格式设计很方便程序自动提取。

GSM8K 需要转换成不同格式来适配不同的训练方法，如图 11.4 所示。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-4.png" alt="" width="85%"/>
  <p>图 11.4 GSM8K 数据格式转换</p>
</div>


三种格式各有分工。原始格式直接来自数据集，包含问题和答案（带解题步骤），适合人类阅读。SFT 格式用于监督微调，把问题包装成对话 prompt，把完整解答作为 completion：

```python
{
    "prompt": "<|im_start|>user\nNatalia sold clips to 48 of her friends...<|im_end|>\n<|im_start|>assistant\n",
    "completion": "Let me solve this step by step.\n\nStep 1: ...\n\nFinal Answer: 72<|im_end|>"
}
```

注意要使用模型的对话模板（如 Qwen 的 `<|im_start|>` 标记）。prompt 里放用户问题，completion 里放完整的解题过程和答案。这样模型就能学会：怎么格式化输出、怎么分步推理。

RL 格式用于强化学习，只给问题和正确答案，不给解题过程：

```python
{
    "prompt": "<|im_start|>user\nNatalia sold clips to 48 of her friends...<|im_end|>\n<|im_start|>assistant\n",
    "ground_truth": "72"
}
```

关键区别在于：prompt 和 SFT 相同，但 ground_truth 只有最终答案（用来计算奖励），解题过程要模型自己生成。这就像考试不给步骤分——你得自己想出怎么解。这种设计迫使模型学会真正的自主推理，而不是简单地背答案。

三种格式各有用途，如表 11.3 所示。

<div align="center">
  <p>表 11.3 数据格式对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-3.png" alt="" width="85%"/>
</div>

HelloAgents 提供了现成的数据集加载函数，用起来很方便：

```python
from hello_agents.tools import RLTrainingTool
import json

# 创建工具
rl_tool = RLTrainingTool()

# 1. 加载SFT格式数据集
sft_result = rl_tool.run({
    "action": "load_dataset",
    "format": "sft",
    "max_samples": 5  # 只加载5个样本查看
})
sft_data = json.loads(sft_result)

print(f"数据集大小: {sft_data['dataset_size']}")
print(f"数据格式: {sft_data['format']}")
print(f"样本字段: {sft_data['sample_keys']}")

# 2. 加载RL格式数据集
rl_result = rl_tool.run({
    "action": "load_dataset",
    "format": "rl",
    "max_samples": 5
})
rl_data = json.loads(rl_result)

print(f"数据集大小: {rl_data['dataset_size']}")
print(f"数据格式: {rl_data['format']}")
print(f"样本字段: {rl_data['sample_keys']}")
```

运行后你会看到：SFT 格式包含完整的解题过程，供监督学习使用；RL 格式只有最终答案，模型需要自己生成推理过程。`max_samples` 参数可以控制加载的样本数量，方便快速测试。

### 11.2.2 奖励函数设计

<strong>奖励函数</strong>——简单说就是"给智能体打分的标准"。它定义了什么是"好的行为"，直接决定了训练效果。设计得好，模型越训越聪明；设计得差，模型可能学到"作弊"的歪招，甚至训练直接崩掉。

在强化学习中，奖励函数 $r(s, a)$ 或 $r(s, a, s')$ 为每个行动打一个分。智能体的目标就是让累积奖励最大化：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[\sum_{t=0}^{T} \gamma^t r(s_t, a_t)\right]
$$

对于数学推理任务，可以简化为：

$$
r(q, a) = f(a, a^*)
$$

其中 $q$ 是问题，$a$ 是模型生成的答案，$a^*$ 是正确答案，$f$ 是评估函数。

那什么样的奖励函数才算好？四条标准：能清晰定义成功、能提供有效的梯度信号、方差不能太大、容易调整和组合。什么样的奖励函数会翻车？比如只在任务结束时给一次奖励（中间步骤没反馈）、存在"奖励黑客"让智能体找到作弊方式、多个目标相互打架、方差大到训练不收敛。

HelloAgents 内置了三种奖励函数，可以单独用也可以组合用，如图 11.5 所示。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-5.png" alt="" width="85%"/>
  <p>图 11.5 奖励函数设计</p>
</div>
<strong>（1）准确率奖励</strong>

<strong>准确率奖励（AccuracyReward）</strong>——最简单粗暴的评分方式：答对给分，答错零分。

$$
r_{\text{acc}}(a, a^*) = \begin{cases}
1 & \text{if } a = a^* \\
0 & \text{otherwise}
\end{cases}
$$

其中 $a$ 是模型生成的答案，$a^*$ 是正确答案。二值奖励，非黑即白。

实际实现时，还要处理两个问题：答案提取和答案比较。模型输出可能是一大段文本，需要从中提取最终答案——常见方法包括查找"Final Answer:"后面的数字、查找"####"标记后的数字、用正则表达式提取最后一个数字。比较时要处理精度问题（72.0 和 72 算相同）、单位差异（1000 和 1k）、格式差异（"72"和"seventy-two"）。

使用示例:

```python
from hello_agents.tools import RLTrainingTool
import json
rl_tool = RLTrainingTool()

# 创建准确率奖励函数
reward_result = rl_tool.run({
    "action": "create_reward",
    "reward_type": "accuracy"
})
reward_data = json.loads(reward_result)

print(f"奖励类型: {reward_data['reward_type']}")
print(f"描述: {reward_data['description']}")

# 注意: RLTrainingTool的create_reward操作返回的是配置信息,
# 实际的奖励函数会在训练时自动创建和使用
```

输出:

```json
预测: 72, 真实: 72, 奖励: 1.0
预测: 72.0, 真实: 72, 奖励: 1.0
预测: 73, 真实: 72, 奖励: 0.0
```

准确率奖励的优点：简单直接，容易理解和实现，适合有明确正确答案的任务。缺点也很明显：奖励太稀疏，只有完全答对才有分，无法区分"差一点就对了"和"完全离谱"，训练初期模型可能根本拿不到有效反馈。

<strong>（2）长度惩罚</strong>

<strong>长度惩罚（LengthPenaltyReward）</strong>——鼓励模型说人话，别啰嗦。答对了但写得太长？扣分。

$$
r_{\text{length}}(a, a^*, l) = r_{\text{acc}}(a, a^*) - \alpha \cdot \max(0, l - l_{\text{target}})
$$

其中 $l$ 是生成文本的长度（字符数或 token 数），$l_{\text{target}}$ 是目标长度，$\alpha$ 是惩罚系数（默认 0.001）。注意：只在答对的情况下才扣分，避免模型为了少扣分就瞎写短答案。

设计思路：答错了，奖励 0（不管长短）；答对且长度合理，奖励 1；答对但太长，奖励 = $1 - \alpha \times (l - l_{\text{target}})$。举个例子：目标长度 200 字符，实际写了 500 字符，惩罚系数 0.001，奖励就是 $1 - 0.001 \times 300 = 0.7$。

使用示例:

```python
# 创建长度惩罚奖励函数
reward_result = rl_tool.run({
    "action": "create_reward",
    "reward_type": "length_penalty",
    "max_length": 1024,      # 最大长度
    "penalty_weight": 0.001  # 惩罚权重
})
reward_data = json.loads(reward_result)

print(f"奖励类型: {reward_data['reward_type']}")
print(f"描述: {reward_data['description']}")
print(f"最大长度: {reward_data['max_length']}")
print(f"惩罚权重: {reward_data['penalty_weight']}")
```

输出:

```
预测: 72, 真实: 72, 长度: 50, 奖励: 1.000
预测: 72, 真实: 72, 长度: 200, 奖励: 1.000
预测: 72, 真实: 72, 长度: 500, 奖励: 0.700
预测: 73, 真实: 72, 长度: 50, 奖励: 0.000
```

长度惩罚的优点：鼓励简洁表达，减少废话，还能控制推理成本（更短的输出 = 更少的 token 消耗）。缺点：可能抑制必要的详细推理；惩罚系数要精心调参；不同任务的"合适长度"差别很大。

<strong>（3）步骤奖励</strong>

<strong>步骤奖励（StepReward）</strong>——鼓励模型写出清晰的推理步骤，别光给答案。步骤越清晰，答案越容易验证和调试。

$$
r_{\text{step}}(a, a^*, s) = r_{\text{acc}}(a, a^*) + \beta \cdot s
$$

其中 $s$ 是检测到的推理步骤数量，$\beta$ 是步骤奖励系数（默认 0.1）。同样，只有答对了才给步骤奖励。

步骤检测可以靠查找"Step 1:"等标记、计算换行符数量、或用正则表达式匹配推理模式。比如一个包含 3 个清晰步骤的正确答案，奖励 = $1 + 0.1 \times 3 = 1.3$。

使用示例:

```python
# 创建步骤奖励函数
reward_result = rl_tool.run({
    "action": "create_reward",
    "reward_type": "step",
    "step_bonus": 0.1  # 每个步骤奖励0.1
})
reward_data = json.loads(reward_result)

print(f"奖励类型: {reward_data['reward_type']}")
print(f"描述: {reward_data['description']}")
print(f"步骤奖励: {reward_data['step_bonus']}")
```

输出:

```
预测: 72, 真实: 72, 步骤: 0, 奖励: 1.00
预测: 72, 真实: 72, 步骤: 2, 奖励: 1.20
预测: 72, 真实: 72, 步骤: 5, 奖励: 1.50
预测: 73, 真实: 72, 步骤: 5, 奖励: 0.00
```

步骤奖励的优点：鼓励可解释的推理，让答案更容易验证和调试，有助于模型养成系统化思考的习惯。缺点：模型可能为了"刷分"生成多余的步骤；需要在步骤数量和答案质量之间找平衡；步骤检测本身也可能不准确。

实际使用中，通常会把多个奖励函数组合起来，兼顾不同目标。常见的组合策略有三种：

<strong>准确率 + 长度惩罚</strong>：既对又简练，适合对话系统、问答系统。

$$
r = r_{\text{acc}} - \alpha \cdot \max(0, l - l_{\text{target}})
$$

<strong>准确率 + 步骤奖励</strong>：鼓励详细的推理过程，适合教育场景、可解释 AI。

$$
r = r_{\text{acc}} + \beta \cdot s
$$

<strong>三者平衡</strong>：全面优化答案质量、简洁性和可解释性。
$$
r = r_{\text{acc}} - \alpha \cdot \max(0, l - l_{\text{target}}) + \beta \cdot s
$$

需要仔细调整 $\alpha$ 和 $\beta$ 的权重，避免某个目标"一家独大"。

使用示例:

```python
# 组合奖励函数:准确率 + 长度惩罚 + 步骤奖励
# 注意: RLTrainingTool目前支持单一奖励类型
# 组合奖励需要在训练配置中通过reward_fn参数指定
# 这里展示如何配置不同类型的奖励函数

# 准确率奖励
accuracy_result = rl_tool.run({
    "action": "create_reward",
    "reward_type": "accuracy"
})
print("准确率奖励:", json.loads(accuracy_result)['description'])

# 长度惩罚奖励
length_result = rl_tool.run({
    "action": "create_reward",
    "reward_type": "length_penalty",
    "max_length": 1024,
    "penalty_weight": 0.001
})
print("长度惩罚奖励:", json.loads(length_result)['description'])

# 步骤奖励
step_result = rl_tool.run({
    "action": "create_reward",
    "reward_type": "step",
    "step_bonus": 0.1
})
print("步骤奖励:", json.loads(step_result)['description'])
```

输出:

```
组合奖励: 1.200
  - 准确率: 1.0
  - 长度惩罚: -0.100
  - 步骤奖励: +0.3
```

如表 11.4 所示，不同奖励函数适合不同的应用场景。

<div align="center">
  <p>表 11.4 奖励函数对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-4.png" alt="" width="85%"/>
</div>

### 11.2.3 自定义数据集和奖励函数

HelloAgents 内置了 GSM8K 数据集和常用奖励函数，但实际项目中你多半需要自己的数据集或定制奖励函数。下面介绍怎么扩展框架。

用自定义数据集之前，先了解两种格式的数据要求：

<strong>SFT 格式</strong>:用于监督微调，需要包含以下字段:
- `prompt`: 输入提示(包含 system 和 user 消息)
- `completion`: 期望的输出
- `text`: 完整的对话文本(可选)

<strong>RL 格式</strong>:用于强化学习，需要包含以下字段:
- `question`: 原始问题
- `prompt`: 输入提示(包含 system 和 user 消息)
- `ground_truth`: 正确答案
- `full_answer`: 完整答案(包含推理过程)

最简单的转换方式：准备好包含 `question` 和 `answer` 字段的原始数据，用 `format_math_dataset()` 函数一键转换：

```python
from datasets import Dataset
from hello_agents.rl import format_math_dataset

# 1. 准备原始数据
custom_data = [
    {
        "question": "What is 2+2?",
        "answer": "2+2=4. #### 4"
    },
    {
        "question": "What is 5*3?",
        "answer": "5*3=15. #### 15"
    },
    {
        "question": "What is 10+7?",
        "answer": "10+7=17. #### 17"
    }
]

# 2. 转换为Dataset对象
raw_dataset = Dataset.from_list(custom_data)

# 3. 转换为SFT格式
sft_dataset = format_math_dataset(
    dataset=raw_dataset,
    format_type="sft",
    model_name="Qwen/Qwen3-0.6B"
)
print(f"SFT数据集: {len(sft_dataset)}个样本")
print(f"字段: {sft_dataset.column_names}")

# 4. 转换为RL格式
rl_dataset = format_math_dataset(
    dataset=raw_dataset,
    format_type="rl",
    model_name="Qwen/Qwen3-0.6B"
)
print(f"RL数据集: {len(rl_dataset)}个样本")
print(f"字段: {rl_dataset.column_names}")
```

也可以用 RLTrainingTool 的 `custom_dataset` 参数直接传入自定义数据集：

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# SFT训练
result = rl_tool.run({
    "action": "train",
    "algorithm": "sft",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/custom_sft",
    "num_epochs": 3,
    "batch_size": 4,
    "use_lora": True,
    "custom_dataset": sft_dataset  # 直接传入自定义数据集
})

# GRPO训练
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/custom_grpo",
    "num_epochs": 2,
    "batch_size": 2,
    "use_lora": True,
    "custom_dataset": rl_dataset  # 直接传入自定义数据集
})
```

如果一个数据集要反复使用，推荐用注册方式，一劳永逸：

```python
# 1. 注册数据集
rl_tool.register_dataset("my_math_dataset", rl_dataset)

# 2. 使用注册的数据集
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "dataset": "my_math_dataset",  # 使用注册的数据集名称
    "output_dir": "./models/custom_grpo",
    "num_epochs": 2,
    "use_lora": True
})
```

奖励函数用来评估模型生成的答案质量。自定义奖励函数需要遵循下面的签名：

```python
from typing import List
import re

def custom_reward_function(
    completions: List[str],
    **kwargs
) -> List[float]:
    """
    自定义奖励函数

    Args:
        completions: 模型生成的完成文本列表
        **kwargs: 其他参数,通常包含:
            - ground_truth: 正确答案列表
            - 其他数据集字段

    Returns:
        奖励值列表(每个值在0.0-1.0之间)
    """
    ground_truths = kwargs.get("ground_truth", [])
    rewards = []

    for completion, truth in zip(completions, ground_truths):
        reward = 0.0

        # 提取答案
        numbers = re.findall(r'-?\d+\.?\d*', completion)
        if numbers:
            try:
                pred = float(numbers[-1])
                truth_num = float(truth)
                error = abs(pred - truth_num)

                # 根据误差给予不同奖励
                if error < 0.01:
                    reward = 1.0  # 完全正确
                elif error < 1.0:
                    reward = 0.8  # 非常接近
                elif error < 5.0:
                    reward = 0.5  # 接近

                # 额外奖励:鼓励展示推理步骤
                if "step" in completion.lower() or "=" in completion:
                    reward += 0.1

            except ValueError:
                reward = 0.0

        rewards.append(min(reward, 1.0))  # 限制最大值为1.0

    return rewards
```

两种方式使用自定义奖励函数：

<strong>（1）直接传入</strong>

```python
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/custom_grpo",
    "custom_dataset": rl_dataset,
    "custom_reward": custom_reward_function  # 直接传入奖励函数
})
```

<strong>（2）注册使用(推荐)</strong>

```python
# 1. 注册奖励函数
rl_tool.register_reward_function("my_reward", custom_reward_function)

# 2. 使用注册的奖励函数
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "dataset": "my_math_dataset",
    "output_dir": "./models/custom_grpo"
    # 奖励函数会自动使用与dataset同名的注册函数
})
```

下面是一个完整的自定义数据集 + 奖励函数示例：

```python
from datasets import Dataset
from hello_agents.tools import RLTrainingTool
from hello_agents.rl import format_math_dataset
import re
from typing import List

# 1. 准备自定义数据
custom_data = [
    {"question": "What is 2+2?", "answer": "2+2=4. #### 4"},
    {"question": "What is 5+3?", "answer": "5+3=8. #### 8"},
    {"question": "What is 10+7?", "answer": "10+7=17. #### 17"}
]

# 2. 转换为训练格式
raw_dataset = Dataset.from_list(custom_data)
rl_dataset = format_math_dataset(raw_dataset, format_type="rl")

# 3. 定义自定义奖励函数
def tolerant_reward(completions: List[str], **kwargs) -> List[float]:
    """带容差的奖励函数"""
    ground_truths = kwargs.get("ground_truth", [])
    rewards = []

    for completion, truth in zip(completions, ground_truths):
        numbers = re.findall(r'-?\d+\.?\d*', completion)
        if numbers:
            try:
                pred = float(numbers[-1])
                truth_num = float(truth)
                error = abs(pred - truth_num)

                if error < 0.01:
                    reward = 1.0
                elif error < 5.0:
                    reward = 0.5
                else:
                    reward = 0.0
            except ValueError:
                reward = 0.0
        else:
            reward = 0.0

        rewards.append(reward)

    return rewards

# 4. 创建工具并注册
rl_tool = RLTrainingTool()
rl_tool.register_dataset("my_dataset", rl_dataset)
rl_tool.register_reward_function("my_dataset", tolerant_reward)

# 5. 训练
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "dataset": "my_dataset",
    "output_dir": "./models/custom_grpo",
    "num_epochs": 2,
    "batch_size": 2,
    "use_lora": True
})
```

## 11.3 SFT 训练

<strong>监督微调（SFT）</strong>是强化学习的"打地基"阶段。SFT 让模型学会任务的基本格式、对话模式和初步推理能力。地基不打牢，上面的强化学习就是空中楼阁——模型连输出格式都不会，强化学习就无从谈起。

### 11.3.1 为什么需要 SFT

预训练模型虽然语言能力很强，但它本质上是个"续写机器"——目标是预测下一个词，而不是解数学题或用工具。它不会按你要的格式输出（比如 "Step 1: ... Final Answer: ..."），也没见过任务相关的数据，不知道什么样的推理过程才算"好"。

SFT 干的事很简单：手把手教模型"怎么写作业"。具体来说四件事：学会输出格式（用 "Step 1"、"Final Answer" 等标记组织答案）、学会推理模式（通过看示例学会分步推导）、建立基线能力（给后续强化学习一个合理的起点）、缩小探索空间（RL 不用从零开始，有 SFT 打底就行）。

通过一个对比实验，你就能直观感受 SFT 的重要性。先看看预训练模型直接上手的效果：

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# 加载预训练模型
model_name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# 测试问题
question = """Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"""

# 构造输入
prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt")

# 生成回答
outputs = model.generate(**inputs, max_new_tokens=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=False)

print("预训练模型的回答:")
print(response)
```

预训练模型的输出可能是:

```bash
<|im_start|>user
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?<|im_end|>
<|im_start|>assistant
I can help you with that. Let me think about this problem. Natalia sold clips to her friends. In April she sold 48 clips. In May she sold half as many. So we need to find out how many she sold in May and then add them together. But I'm not sure how to calculate half of 48. Maybe I should use a calculator? Or maybe I can just estimate...
```

看到了吧？预训练模型虽然理解了问题，但输出：又臭又长、没个结构、没有明确答案、推理过程乱七八糟。这样的输出根本没法做强化学习——你都没法提取答案、没法评估质量、没法给有效的奖励信号。

再看 SFT 之后的效果：

```python
# 加载SFT模型(假设已经训练好)
sft_model_path = "./models/sft_model"
sft_model = AutoModelForCausalLM.from_pretrained(sft_model_path)

# 使用相同的问题
outputs = sft_model.generate(**inputs, max_new_tokens=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=False)

print("SFT模型的回答:")
print(response)
```

SFT 模型的输出:

```bash
<|im_start|>user
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?<|im_end|>
<|im_start|>assistant
Let me solve this step by step.

Step 1: Calculate clips sold in May
Natalia sold half as many clips in May as in April.
Clips in May = 48 / 2 = 24

Step 2: Calculate total clips
Total = April + May = 48 + 24 = 72

Final Answer: 72<|im_end|>
```

对比太明显了：SFT 模型的输出结构清晰（"Step 1"、"Step 2"、"Final Answer"标记到位）、推理正确、答案明确、格式统一。这样的输出才适合做强化学习——答案可以提取，奖励可以计算，策略可以优化。

如图 11.6 所示，SFT 就是连接预训练模型和强化学习的那座桥。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-6.png" alt="" width="85%"/>
  <p>图 11.6 SFT 在训练流程中的作用</p>
</div>

### 11.3.2 LoRA:参数高效微调

直接微调整个模型？算算账就知道不划算。Qwen3-0.6B 虽然只有 0.6B 参数，全量微调也要 12GB 显存（FP16）或 24GB（FP32）。更大的模型（7B、13B）在消费级 GPU 上基本没法全量微调。

有没有"花小钱办大事"的方法？有，就是 <strong>LoRA（Low-Rank Adaptation）</strong><sup>[3]</sup>——<strong>参数高效微调</strong>的代表方法。核心思想只有一句话：微调时模型参数的变化量可以用两个小矩阵的乘积来近似。

假设原模型权重矩阵为 $W \in \mathbb{R}^{d \times k}$，微调后变成 $W' = W + \Delta W$。LoRA 的关键假设是：$\Delta W$ 可以分解为两个矮胖矩阵的乘积：

$$
\Delta W = BA
$$

其中 $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$，$r \ll \min(d, k)$ 是<strong>秩（rank）</strong>。原模型参数 $W$ 冻结不动，只训练 $B$ 和 $A$ 这两个小矩阵。

前向传播时：

$$
h = Wx + \Delta Wx = Wx + BAx
$$

原模型参数 $W$ 保持冻结，只训练 $B$ 和 $A$。

看看参数量的差距：原模型参数量 = $d \times k$，LoRA 参数量 = $d \times r + r \times k = r(d + k)$。举个实际例子：$d=4096, k=4096, r=8$ 时，原模型参数量是 $16,777,216$，LoRA 参数量只有 $65,536$——少了 <strong>256 倍</strong>！

LoRA 的优势一目了然：显存占用大幅降低、训练更快、部署方便（合并权重后和普通模型一样用）、还能防过拟合。当然有得就有失，效果通常会比全量微调差一些。

如表 11.5 所示，LoRA 在不同模型规模下的效果对比。

<div align="center">
  <p>表 11.5 LoRA vs 全量微调对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-5.png" alt="" width="85%"/>
</div>

LoRA 有几个关键超参数需要了解：<strong>秩（rank，r）</strong>控制表达能力，越大越灵活但参数也越多，典型值 4-64，默认 8；<strong>Alpha（$\alpha$）</strong>是缩放因子，实际更新为 $\Delta W = \frac{\alpha}{r} BA$，控制 LoRA 的影响强度，一般设为 rank 的值；<strong>目标模块（target_modules）</strong>指定哪些层用 LoRA，通常选注意力层（q_proj、k_proj、v_proj、o_proj），也可以加上 MLP 层（gate_proj、up_proj、down_proj）。

### 11.3.3 SFT 训练实战

理论到位了，动手吧。用 HelloAgents 做 SFT 训练，流程是：准备数据集 → 配置 LoRA → 设训练参数 → 开始训练 → 保存模型。

基础训练示例：

```python
from hello_agents.tools import RLTrainingTool

# 创建训练工具
rl_tool = RLTrainingTool()

# SFT训练
result = rl_tool.run({
    # 训练配置
    "action": "train",
    "algorithm": "sft",
    
    # 模型配置
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/sft_model",
    
    # 数据配置
    "max_samples": 100,     # 使用100个样本快速测试
    
    # 训练参数
    "num_epochs": 3,        # 训练3轮
    "batch_size": 4,        # 批次大小
    "learning_rate": 5e-5,  # 学习率
    
    # LoRA配置
    "use_lora": True,       # 使用LoRA
    "lora_rank": 8,         # LoRA秩
    "lora_alpha": 16,       # LoRA alpha
})

print(f"\n✓ 训练完成!")
print(f"  - 模型保存路径: {result['model_path']}")
print(f"  - 训练样本数: {result['num_samples']}")
print(f"  - 训练轮数: {result['num_epochs']}")
print(f"  - 最终损失: {result['final_loss']:.4f}")
```

如果训练过程中 loss 在稳步下降，说明模型在认真学习。

<strong>（1）训练参数详解</strong>

下面详细拆解各个参数的含义和调优建议。

<strong>数据参数</strong>:

- `max_samples`: 用多少个训练样本。快速验证时 100-1000 个够了，正式训练建议全量（7473 个）。样本越多效果通常越好，但训练时间也更长。
- `split`: 数据集划分，默认"train"。设成"train[:1000]"可以只用前 1000 个。

<strong>训练参数</strong>:

- `num_epochs`: 训练轮数。1 轮 = 把数据集过一遍。太少（1-2 轮）容易欠拟合，太多（>10 轮）容易过拟合。建议从 3 轮开始，盯着 loss 曲线调整。
- `batch_size`: 每次更新用多少个样本。越大越稳定，但越吃显存。根据显存大小选：4GB → batch_size 1-2，8GB → 4-8，16GB → 8-16。
- `learning_rate`: 学习率，控制参数更新的步子大小。太小（1e-6）收敛慢得要命，太大（1e-3）容易发散。SFT 推荐 5e-5，LoRA 可以稍大一些（1e-4）。

<strong>LoRA 参数</strong>:

- `use_lora`: 是否用 LoRA。建议默认开启，除非你显存充足到任性。
- `lora_rank`: LoRA 的秩，控制表达能力。小任务 4-8 够用，复杂任务 16-32，大规模微调用 64。
- `lora_alpha`: 缩放因子，一般设为 rank 的 2 倍。rank=8 → alpha=16，rank=16 → alpha=32。

<strong>优化器参数</strong>:

- `optimizer`: 优化器类型，默认"adamw"。AdamW 是最常用的，也可以试试"sgd"或"adafactor"。
- `weight_decay`: 权重衰减，防过拟合用的。默认 0.01，可以试 0.001-0.1 之间的值。
- `warmup_ratio`: 学习率预热比例。前 warmup_ratio 的步数学习率线性增大，然后线性衰减。默认 0.1（前 10% 的步数预热）。

<strong>（2）完整训练示例</strong>

来一次正式的 SFT 训练，用全部数据和推荐配置：

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 完整SFT训练
result = rl_tool.run({
    "action": "train",
    "algorithm": "sft",

    # 模型配置
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/sft_full",

    # 数据配置
    "max_samples": None,    # 使用全部数据(7473个样本)

    # 训练参数
    "num_epochs": 3,
    "batch_size": 8,
    "learning_rate": 5e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,

    # LoRA配置
    "use_lora": True,
    "lora_rank": 16,        # 使用更大的rank
    "lora_alpha": 32,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],

    # 其他配置
    "save_steps": 500,      # 每500步保存一次
    "logging_steps": 100,   # 每100步记录一次
    "eval_steps": 500,      # 每500步评估一次
})

print(f"训练完成! 模型保存在: {result['model_path']}")
```

这个配置在 8GB 显存的 GPU 上就能跑，预计 30-60 分钟搞定。

<strong>（3）训练监控和调试</strong>

训练过程中要盯三个指标：

<strong>损失（Loss）</strong>应该逐步下降。如果不降，可能是学习率太小或数据有问题；先降后升，可能是学习率太大或过拟合了。

<strong>梯度范数（Gradient Norm）</strong>应该在 0.1-10 之间。太大（>100）说明梯度爆炸，赶紧降低学习率；太小（<0.01）说明梯度消失，检查模型配置。

<strong>学习率（Learning Rate）</strong>应按 warmup 策略变化：前 10% 的步数线性增大，然后线性衰减到 0。

常见问题及应对：显存不够？减小 batch_size 或 max_length，用梯度累积，或者换小模型。训练太慢？增大 batch_size、减少日志频率、用混合精度训练。loss 不降？增大学习率、检查数据格式、增加训练轮数。过拟合？增大 weight_decay、减少轮数、用更多数据。

### 11.3.4 模型评估

训练完了，效果怎么样？得好好评估一下。评估不只看一个数字，需要多角度衡量：

- <strong>准确率(Accuracy)</strong>:答案完全正确的比例，最直接的指标，范围 0-1，越高越好。

- <strong>平均奖励(Average Reward)</strong>:所有样本的平均奖励，综合考虑准确率、长度、步骤等因素，范围取决于奖励函数设计。

- <strong>推理质量(Reasoning Quality)</strong>:推理过程的清晰度和逻辑性，需要人工评估或使用专门的评估模型。

用 HelloAgents 评估模型：

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 评估SFT模型
eval_result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/sft_full",
    "max_samples": 100,     # 在100个测试样本上评估
    "use_lora": True,
})

eval_data = json.loads(eval_result)
print(f"\n评估结果:")
print(f"  - 准确率: {eval_data['accuracy']}")
print(f"  - 平均奖励: {eval_data['average_reward']}")
print(f"  - 测试样本数: {eval_data['num_samples']}")
```

对于 Qwen3-0.6B 这样的小模型，SFT 后在 GSM8K 上达到 40-50% 的准确率就算正常。后面再用强化学习，可以进一步拉到 60-70%。

更好的做法是对比不同阶段的模型，看看 SFT 到底提升了多少：

```python
# 评估预训练模型(未经SFT)
base_result = rl_tool.run({
    "action": "evaluate",
    "model_path": "Qwen/Qwen3-0.6B",
    "max_samples": 100,
    "use_lora": False,
})
base_data = json.loads(base_result)

# 评估SFT模型
sft_result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/sft_full",
    "max_samples": 100,
    "use_lora": True,
})
sft_data = json.loads(sft_result)

# 对比结果
print("模型对比:")
print(f"预训练模型准确率: {base_data['accuracy']}")
print(f"SFT模型准确率: {sft_data['accuracy']}"
```

本节覆盖了 SFT 的关键知识：为什么需要 SFT（学格式、打基础）、LoRA 原理（低秩分解、省参数）、SFT 训练实战（参数配置、训练监控）、模型评估（准确率、对比分析）。

## 11.4 GRPO 训练

SFT 之后，模型已经学会了"写作业的格式"。但 SFT 本质上是"照葫芦画瓢"——模仿训练数据里的推理过程，并没有真正学会独立思考。接下来要上的<strong>强化学习</strong>，就是让模型通过试错来优化推理策略，突破训练数据的天花板。

### 11.4.1 从 PPO 到 GRPO

在强化学习领域，<strong>PPO（Proximal Policy Optimization）</strong><sup>[1]</sup> 是最经典的算法之一——它的思路是"更新策略时步子别迈太大"，保证训练稳定性。但 PPO 用在 LLM 训练上问题不少：需要额外训练一个 Value Model（价值模型），增加复杂度和显存占用；同时要维护四个模型（策略模型、参考模型、价值模型、奖励模型），工程上很繁琐；训练还容易不稳定，奖励崩塌或策略退化时有发生。

<strong>GRPO（Group Relative Policy Optimization）</strong><sup>[2]</sup> 是专门为 LLM 设计的 PPO 简化版。核心思路很简单：不要 Value Model 了，改用"组内相对奖励"来代替优势函数；训练流程精简到只需策略模型和参考模型两个；训练更稳定，奖励崩塌的风险更低。

用公式来说明两者的区别。PPO 的目标函数：

$$
J_{\text{PPO}}(\theta) = \mathbb{E}_{s,a \sim \pi_\theta} \left[ \min\left( \frac{\pi_\theta(a|s)}{\pi_{\text{old}}(a|s)} A(s,a), \text{clip}\left(\frac{\pi_\theta(a|s)}{\pi_{\text{old}}(a|s)}, 1-\epsilon, 1+\epsilon\right) A(s,a) \right) \right]
$$

其中 $A(s,a)$ 是<strong>优势函数（Advantage）</strong>——衡量"这个行动比平均水平好多少"，需要 Value Model 来估算：

$$
A(s,a) = Q(s,a) - V(s) = r(s,a) + \gamma V(s') - V(s)
$$

GRPO 把目标函数简化为：

$$
J_{\text{GRPO}}(\theta) = \mathbb{E}_{s,a \sim \pi_\theta} \left[ \frac{\pi_\theta(a|s)}{\pi_{\text{ref}}(a|s)} \cdot (r(s,a) - \bar{r}_{\text{group}}) \right] - \beta \cdot D_{KL}(\pi_\theta || \pi_{\text{ref}})
$$

其中 $\bar{r}_{\text{group}}$ 是组内平均奖励，$\beta$ 是 KL 散度惩罚系数。关键区别有三点：第一，用 $r(s,a) - \bar{r}_{\text{group}}$ 替代优势函数 $A(s,a)$，省掉了 Value Model；第二，用组内相对奖励，减小了奖励方差；第三，加了 KL 散度惩罚，防止策略跑偏。

如图 11.7 所示，对比两者的训练流程——GRPO 省去了 Value Model 的训练，整个流程清爽了不少。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-7.png" alt="" width="85%"/>
  <p>图 11.7 PPO vs GRPO 训练流程</p>
</div>

表 11.6 给出了更详细的对比。

<div align="center">
  <p>表 11.6 PPO vs GRPO 对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-6.png" alt="" width="85%"/>
</div>



对 LLM 训练来说，GRPO 更简单、更稳定、更省显存，是更好的选择。

### 11.4.2 GRPO 训练实战

GRPO 训练的前提是 SFT 已经完成——你需要一个"会写格式"的初始策略，GRPO 在此基础上做优化。

基础 GRPO 训练示例：

```python
from hello_agents.tools import RLTrainingTool

# 创建训练工具
rl_tool = RLTrainingTool()

# GRPO训练
result = rl_tool.run({
    # 训练配置
    "action": "train",
    "algorithm": "grpo",
    
    # 模型配置
    "model_name": "./models/sft_full",  # 从SFT模型开始
    "output_dir": "./models/grpo_model",
    
    # 数据配置
    "max_samples": 100,     # 使用100个样本快速测试
    
    # 训练参数
    "num_epochs": 3,
    "batch_size": 4,
    "learning_rate": 1e-5,  # GRPO学习率通常比SFT小
    
    # GRPO特定参数
    "num_generations": 4,   # 每个问题生成4个答案
    "kl_coef": 0.05,        # KL散度惩罚系数
    
    # LoRA配置
    "use_lora": True,
    "lora_rank": 16,
    "lora_alpha": 32,
    
    # 奖励函数配置
    "reward_type": "accuracy",  # 使用准确率奖励
})

print(f"\n✓ 训练完成!")
print(f"  - 模型保存路径: {result['model_path']}")
print(f"  - 训练样本数: {result['num_samples']}")
print(f"  - 训练轮数: {result['num_epochs']}")
print(f"  - 平均奖励: {result['average_reward']:.4f}")
```

如果训练中平均奖励在逐步上升，KL 散度保持在合理范围内，说明一切正常。

GRPO 有一些特有参数需要了解。

<strong>生成参数</strong>:

- `num_generations`: 每个问题生成几个答案。越多信号越丰富，但计算成本也越高。典型值 4-8。这些答案组成一个"组"，用来计算相对奖励。
- `max_new_tokens`: 每个答案最多生成多少 token。太少可能截断答案，太多浪费算力。建议 256-512。
- `temperature`: 生成温度，控制随机性。0 = 贪婪解码（确定性最强），1 = 标准采样。GRPO 建议 0.7-1.0，保持适度探索。

<strong>优化参数</strong>:

- `learning_rate`: GRPO 的学习率通常比 SFT 小，因为不想偏离 SFT 模型太远。建议 1e-5 到 5e-5。
- `kl_coef`: KL 散度惩罚系数，控制策略更新幅度。太小（0.01）可能偏离太远，太大（0.5）限制学习。建议 0.05-0.1。
- `clip_range`: 策略比率裁剪范围，类似 PPO 的 epsilon。建议 0.2。

<strong>奖励参数</strong>:

- `reward_type`: 奖励函数类型，可选"accuracy"、"length_penalty"、"step"或"combined"。
- `reward_config`: 奖励函数的额外配置，如目标长度、步骤奖励系数等。

下面是完整的 GRPO 训练，用全量数据和推荐配置：

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 完整GRPO训练
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",

    # 模型配置
    "model_name": "./models/sft_full",
    "output_dir": "./models/grpo_full",
    
    # 数据配置
    "max_samples": None,    # 使用全部数据
    
    # 训练参数
    "num_epochs": 3,
    "batch_size": 4,
    "learning_rate": 1e-5,
    "warmup_ratio": 0.1,
    
    # GRPO特定参数
    "num_generations": 4,
    "max_new_tokens": 512,
    "temperature": 0.8,
    "kl_coef": 0.05,
    "clip_range": 0.2,
    
    # LoRA配置
    "use_lora": True,
    "lora_rank": 16,
    "lora_alpha": 32,
    
    # 奖励函数配置
    "reward_type": "combined",
    "reward_config": {
        "components": [
            {"type": "accuracy", "weight": 1.0},
            {"type": "length_penalty", "weight": 0.5, "target_length": 200},
            {"type": "step", "weight": 0.3, "step_bonus": 0.1}
        ]
    },
    
    # 其他配置
    "save_steps": 500,
    "logging_steps": 100,
})

print(f"训练完成! 模型保存在: {result['model_path']}")
```

### 11.4.3 GRPO 训练过程解析

光会跑还不够，得搞清楚每一步到底在干什么。

<strong>（1）训练循环</strong>

GRPO 的训练循环分五步：

1. <strong>采样</strong>:对每个问题，用当前策略生成 `num_generations` 个答案，组成一个"组"。

2. <strong>奖励计算</strong>:对组内每个答案算奖励 $r_i$。可以用准确率、长度惩罚、步骤奖励或组合。

3. <strong>相对奖励</strong>:算组内平均 $\bar{r} = \frac{1}{N}\sum_{i=1}^{N} r_i$，然后每个答案的相对奖励 = $r_i - \bar{r}$。这一步的好处是：奖励方差大幅降低，训练更稳定。

4. <strong>策略更新</strong>:用相对奖励更新策略，同时加 KL 散度惩罚，防止跑偏。

5. <strong>循环</strong>:重复以上步骤，直到训练完成。

来个具体例子：

```python
# 假设我们有一个问题
question = "What is 48 + 24?"

# 生成4个答案
answers = [
    "48 + 24 = 72. Final Answer: 72",      # 正确
    "48 + 24 = 72. Final Answer: 72",      # 正确
    "48 + 24 = 70. Final Answer: 70",      # 错误
    "Let me think... 72. Final Answer: 72" # 正确但冗长
]

# 计算奖励(假设使用准确率 + 长度惩罚)
rewards = [1.0, 1.0, 0.0, 0.8]  # 第4个答案因为冗长被惩罚

# 计算组内平均奖励
avg_reward = (1.0 + 1.0 + 0.0 + 0.8) / 4 = 0.7

# 计算相对奖励
relative_rewards = [
    1.0 - 0.7 = 0.3,   # 正确且简洁,相对奖励为正
    1.0 - 0.7 = 0.3,   # 正确且简洁,相对奖励为正
    0.0 - 0.7 = -0.7,  # 错误,相对奖励为负
    0.8 - 0.7 = 0.1    # 正确但冗长,相对奖励较小
]

# 策略更新:增加前两个答案的概率,减少第三个答案的概率
```

看出来了吗？相对奖励机制的核心思想不是"追求绝对高分"，而是"比同组的平均水平更好"。这样可以减少奖励方差，训练自然更稳定。

<strong>（2）KL 散度惩罚</strong>

KL 散度惩罚是 GRPO 的"安全绳"——防止策略偏离参考模型太远。KL 散度衡量的是两个概率分布之间的"距离"：

$$
D_{KL}(\pi_\theta || \pi_{\text{ref}}) = \mathbb{E}_{s,a \sim \pi_\theta} \left[ \log \frac{\pi_\theta(a|s)}{\pi_{\text{ref}}(a|s)} \right]
$$

实践中我们按 token 粒度计算 KL 散度再求和：

$$
D_{KL} = \sum_{t=1}^{T} \log \frac{\pi_\theta(a_t|s, a_{<t})}{\pi_{\text{ref}}(a_t|s, a_{<t})}
$$

KL 散度越大，说明当前策略跟参考模型差异越大。加了 $-\beta \cdot D_{KL}$ 这个惩罚项，就等于限制了策略更新的幅度，避免把 SFT 阶段学到的东西"忘光"。

`kl_coef`（$\beta$）的设置很重要：

- 太小(0.01):策略可能偏离太远，导致输出格式混乱或质量下降
- 太大(0.5):策略更新受限，学习缓慢，难以超越 SFT 模型
- 建议(0.05-0.1):平衡探索和稳定性

<strong>（3）训练监控</strong>

GRPO 训练过程中要盯这几个指标：

- <strong>平均奖励（Average Reward）</strong>:应该逐步上升。如果不动，可能是学习率太小、KL 惩罚太大、奖励函数设计不合理。如果先升后降，可能是过拟合或奖励崩塌。

- <strong>KL 散度（KL Divergence）</strong>:应保持在 0.01-0.1。超过 0.5 说明跑偏了，需要增大 kl_coef 或降低学习率；低于 0.001 说明策略几乎没更新，需要反过来调。

- <strong>准确率（Accuracy）</strong>:最直观的指标，应该逐步提升。

- <strong>生成质量（Generation Quality）</strong>:需要人工抽查生成的答案，确认格式正确、推理清晰。

HelloAgents 集成了两种主流监控工具：Weights & Biases 和 TensorBoard。

<strong>方式 1:使用 Weights & Biases（推荐）</strong>

Weights & Biases 是目前最流行的 ML 实验跟踪平台，可视化和实验管理功能很强。

```python
import os

# 1. 设置wandb(需要先注册账号: https://wandb.ai)
os.environ["WANDB_PROJECT"] = "hello-agents-grpo"  # 项目名称
os.environ["WANDB_LOG_MODEL"] = "false"            # 不上传模型文件

# 2. 在训练配置中启用wandb
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/grpo_monitored",
    "num_epochs": 2,
    "batch_size": 2,
    "use_lora": True,
    # wandb会自动记录所有训练指标
})

# 训练完成后,访问 https://wandb.ai 查看训练曲线
```

wandb 会自动记录以下指标:
- `train/reward`: 平均奖励
- `train/kl`: KL 散度
- `train/loss`: 训练损失
- `train/learning_rate`: 学习率
- `train/epoch`: 训练轮数

<strong>方式 2:使用 TensorBoard</strong>

TensorBoard 是 TensorFlow 提供的可视化工具，也支持 PyTorch 训练。

```python
# 1. 训练时会自动在output_dir下创建tensorboard日志
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/grpo_tb",
    "num_epochs": 2,
    "batch_size": 2,
    "use_lora": True,
})

# 2. 启动TensorBoard查看训练曲线
# 在命令行运行:
# tensorboard --logdir=./models/grpo_tb
# 然后访问 http://localhost:6006
```

<strong>方式 3:离线监控(无需外部工具)</strong>

如果不想使用 wandb 或 TensorBoard，也可以通过训练日志进行监控:

```python
# 训练过程会打印详细日志
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/grpo_simple",
    "num_epochs": 2,
    "batch_size": 2,
    "use_lora": True,
})

# 日志示例:
# Epoch 1/2 | Step 100/500 | Reward: 0.45 | KL: 0.023 | Loss: 1.234
# Epoch 1/2 | Step 200/500 | Reward: 0.52 | KL: 0.031 | Loss: 1.156
# ...
```

训练中遇到问题别慌，常见问题和对策如下：

<strong>奖励不上升</strong>：可能是学习率太小或 KL 惩罚太大限制了更新，也可能是奖励函数设计有问题或 SFT 模型质量太差。对策：增大学习率（1e-5 → 5e-5）、减小 kl_coef（0.1 → 0.05）、检查奖励函数或重训 SFT。

<strong>KL 散度爆炸</strong>（超过 0.5 甚至 1.0）导致输出格式崩坏：通常是学习率太大或 KL 惩罚太小，或者奖励函数过于激进。对策：降低学习率（5e-5 → 1e-5）、增大 kl_coef（0.05 → 0.1）、调整奖励函数、加梯度裁剪。

<strong>生成质量下降</strong>（准确率升了但格式乱了、推理不清晰）：可能是奖励函数只盯着准确率忽略了其他指标，或者 KL 惩罚太小导致模型偏离 SFT 太远，或者过拟合了。对策：用组合奖励函数、增大 kl_coef、减少训练轮数或增加训练数据。

<strong>显存不足（OOM）</strong>：GRPO 训练比 SFT 更吃显存（要同时生成多个答案还要存参考模型输出）。对策：减小 num_generations（8 → 4）、batch_size（4 → 2）或 max_new_tokens（512 → 256），或者开梯度检查点和混合精度训练。

## 11.5 模型评估与分析

训练完了，不能只看一个准确率就收工。需要全面评估模型的推理质量、错误模式、泛化能力，从多个维度"体检"一遍。本节教你系统地评估和分析 Agentic RL 模型。

### 11.5.1 评估指标体系

好的评估体系应该多维度、多角度。我们把评估指标分为三类：准确性、效率、质量。

<strong>（1）准确性指标</strong>

衡量模型答对了多少。

<strong>准确率（Accuracy）</strong>:最基本的指标，答对的比例。公式：
$$
\text{Accuracy} = \frac{\text{正确答案数}}{\text{总问题数}}
$$

优点是简单直观，缺点是无法区分"差点就对"和"完全离谱"，对复杂任务可能太粗糙。

<strong>Top-K 准确率</strong>:生成 K 个答案，只要有一个对就算对。公式：
$$
\text{Accuracy@K} = \frac{\text{至少有一个正确答案的问题数}}{\text{总问题数}}
$$

这个指标反映的是模型的"潜力"——多试几次能不能找到正确答案。

<strong>数值误差（Numerical Error）</strong>:数学问题中，预测值和真实值之间的误差。公式：

$$
\text{Error} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|
$$

能区分"差一点"（预测 72.5，真实 72）和"差很多"（预测 100，真实 72）。

<strong>（2）效率指标</strong>

衡量生成答案花了多少"成本"。

<strong>平均长度（Average Length）</strong>:答案的平均 token 数。公式：

$$
\text{Avg Length} = \frac{1}{N} \sum_{i=1}^{N} |y_i|
$$

更短的答案 = 更低的推理成本 + 更快的响应速度。

<strong>推理步骤数（Reasoning Steps）</strong>:答案里包含几个推理步骤。公式：

$$
\text{Avg Steps} = \frac{1}{N} \sum_{i=1}^{N} s_i
$$

2-5 步说明模型能系统地分解问题；步骤太多可能是推理冗余。

<strong>推理时间（Inference Time）</strong>:生成一个答案需要多久。部署时这个指标很关键，直接影响用户体验。

<strong>（3）质量指标</strong>

衡量答案的可读性和可解释性。

<strong>格式正确率（Format Correctness）</strong>:答案是否符合预期格式（有没有"Step 1"、"Final Answer"等标记）。公式：
$$
\text{Format Correctness} = \frac{\text{格式正确的答案数}}{\text{总答案数}}
$$

格式正确是底线——格式乱的答案就算结果对了也没法用。

<strong>推理连贯性（Reasoning Coherence）</strong>:推理步骤之间是否逻辑通顺。通常需要人工评估或用专门的评估模型。

<strong>可解释性（Explainability）</strong>:答案是否容易理解和验证。有清晰步骤的答案比直接甩结果的更有可解释性。

如表 11.7 所示，不同指标的对比。

<div align="center">
  <p>表 11.7 评估指标对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-7.png" alt="" width="85%"/>
</div>


### 11.5.2 评估实战

HelloAgents 的评估功能可以一次性算多个指标：

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 全面评估
print("=" * 50)
print("全面评估GRPO模型")
print("=" * 50)

result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/grpo_full",
    "max_samples": 200,
    "use_lora": True,
    
    # 评估配置
    "metrics": [
        "accuracy",           # 准确率
        "accuracy_at_k",      # Top-K准确率
        "average_length",     # 平均长度
        "average_steps",      # 平均步骤数
        "format_correctness", # 格式正确率
    ],
    "k": 3,  # Top-3准确率
})

# 解析结果
eval_data = json.loads(result)

# 打印结果
print(f"\n评估结果:")
print(f"  准确率: {eval_data['accuracy']}")
print(f"  平均奖励: {eval_data['average_reward']}")
print(f"  测试样本数: {eval_data['num_samples']}")
```

更好的做法是横向对比三个阶段的模型：

```python
# 评估三个模型
models = [
    ("预训练模型", "Qwen/Qwen3-0.6B", False),
    ("SFT模型", "./models/sft_full", True),
    ("GRPO模型", "./models/grpo_full", True),
]

results = []
for name, path, use_lora in models:
    print(f"\n评估{name}...")
    result = rl_tool.run({
        "action": "evaluate",
        "model_path": path,
        "max_samples": 200,
        "use_lora": use_lora,
        "metrics": ["accuracy", "average_length", "format_correctness"],
    })
    results.append((name, result))

# 打印对比表格
print("\n" + "=" * 70)
print(f"{'模型':<15} {'准确率':<12} {'平均长度':<15} {'格式正确率':<12}")
print("=" * 70)
for name, result in results:
    print(f"{name:<15} {result['accuracy']:<12.2%} {result['average_length']:<15.1f} {result['format_correctness']:<12.2%}")
print("=" * 70)
```

### 11.5.3 错误分析

只知道"错了多少"远远不够，得知道"错在哪、为什么错"，才能针对性改进。模型的错误大致分四类：<strong>计算错误</strong>（推理逻辑对但算错了，如"48/2=25"，说明数值计算能力不行）、<strong>推理错误</strong>（推理逻辑本身就错了，如先加后除而非先除后加）、<strong>理解错误</strong>（没读懂题目，如问"总共"但只算了一部分）、<strong>格式错误</strong>（答案对了但格式不对，如缺少"Final Answer:"标记）。

错误分析示例:

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 评估并收集错误样本
result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/grpo_full",
    "max_samples": 200,
    "use_lora": True,
    "return_details": True,  # 返回详细结果
})

# 分析错误样本
errors = result['errors']  # 错误样本列表
print(f"总错误数: {len(errors)}")

# 按错误类型分类
error_types = {
    "计算错误": 0,
    "推理错误": 0,
    "理解错误": 0,
    "格式错误": 0,
}

for error in errors:
    question = error['question']
    prediction = error['prediction']
    ground_truth = error['ground_truth']
    
    # 简单的错误分类逻辑(实际应用中可能需要更复杂的分析)
    if "Final Answer:" not in prediction:
        error_types["格式错误"] += 1
    elif "Step" in prediction:
        # 有推理步骤,可能是计算或推理错误
        # 这里需要更细致的分析
        error_types["计算错误"] += 1
    else:
        error_types["理解错误"] += 1

# 打印错误分布
print("\n错误类型分布:")
for error_type, count in error_types.items():
    percentage = count / len(errors) * 100
    print(f"  {error_type}: {count} ({percentage:.1f}%)")
```

输出示例:

```bash
总错误数: 76

错误类型分布:
  计算错误: 32 (42.1%)
  推理错误: 18 (23.7%)
  理解错误: 22 (28.9%)
  格式错误: 4 (5.3%)
```

可以看到，计算错误占了大头（42.1%），说明模型的数值计算能力最需要加强。格式错误很少（5.3%），说明 SFT 的格式训练效果不错。再按难度分组看看：

```python
# 按推理步骤数分组
step_groups = {
    "简单(1-2步)": [],
    "中等(3-4步)": [],
    "困难(5+步)": [],
}

for sample in result['details']:
    steps = sample['ground_truth_steps']  # 真实答案的步骤数
    correct = sample['correct']
    
    if steps <= 2:
        step_groups["简单(1-2步)"].append(correct)
    elif steps <= 4:
        step_groups["中等(3-4步)"].append(correct)
    else:
        step_groups["困难(5+步)"].append(correct)

# 计算每组的准确率
print("\n不同难度的准确率:")
for group_name, results in step_groups.items():
    if len(results) > 0:
        accuracy = sum(results) / len(results)
        print(f"  {group_name}: {accuracy:.2%} ({len(results)}个样本)")
```

输出示例:

```bash
不同难度的准确率:
  简单(1-2步): 78.50% (85个样本)
  中等(3-4步): 58.30% (96个样本)
  困难(5+步): 31.60% (19个样本)
```

结论很清楚：简单题答得不错（78.5%），难题就拉胯了（31.6%）。模型的多步推理能力还有很大提升空间。

### 11.5.4 改进方向

根据评估和分析结果，就能确定下一步的改进方向，如图 11.8 所示。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-8.png" alt="" width="85%"/>
  <p>图 11.8 模型改进迭代流程</p>
</div>

这是一个持续迭代的过程：训练 → 评估 → 分析错误 → 定位问题 → 选改进方向 → 重新训练。每轮迭代都能带来性能提升。

## 11.6 完整训练流程实战

前面分别讲了数据准备、SFT 训练、GRPO 训练和模型评估。现在把它们串起来，跑一次完整的端到端 Agentic RL 训练流程。

### 11.6.1 端到端训练流程

完整的 Agentic RL 训练分六步：数据准备 → SFT 训练 → SFT 评估 → GRPO 训练 → GRPO 评估 → 模型部署。如图 11.9 所示。

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-9.png" alt="" width="85%"/>
  <p>图 11.9 端到端训练流程</p>
</div>

下面用一个完整的脚本来实现：

```python
"""
完整的Agentic RL训练流程
从数据准备到模型部署的端到端示例
"""

from hello_agents.tools import RLTrainingTool
import json
from datetime import datetime

class AgenticRLPipeline:
    """Agentic RL训练流水线"""
    
    def __init__(self, config_path="config.json"):
        """
        初始化训练流水线
        
        Args:
            config_path: 配置文件路径
        """
        self.rl_tool = RLTrainingTool()
        self.config = self.load_config(config_path)
        self.results = {}
        
    def load_config(self, config_path):
        """加载配置文件"""
        with open(config_path, 'r') as f:
            return json.load(f)
    
    def log(self, message):
        """记录日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}")
    
    def stage1_prepare_data(self):
        """阶段1: 数据准备"""
        self.log("=" * 50)
        self.log("阶段1: 数据准备")
        self.log("=" * 50)

        # 加载并检查数据集
        result = self.rl_tool.run({
            "action": "load_dataset",
            "format": "sft",
            "max_samples": self.config["data"]["max_samples"],
        })

        # 解析JSON结果
        dataset_info = json.loads(result)

        self.log(f"✓ 数据集加载完成")
        self.log(f"  - 样本数: {dataset_info['dataset_size']}")
        self.log(f"  - 格式: {dataset_info['format']}")
        self.log(f"  - 数据列: {', '.join(dataset_info['sample_keys'])}")

        self.results["data"] = dataset_info

        return dataset_info
    
    def stage2_sft_training(self):
        """阶段2: SFT训练"""
        self.log("\n" + "=" * 50)
        self.log("阶段2: SFT训练")
        self.log("=" * 50)

        sft_config = self.config["sft"]

        result = self.rl_tool.run({
            "action": "train",
            "algorithm": "sft",
            "model_name": self.config["model"]["base_model"],
            "output_dir": sft_config["output_dir"],
            "max_samples": self.config["data"]["max_samples"],
            "num_epochs": sft_config["num_epochs"],
            "batch_size": sft_config["batch_size"],
            "use_lora": True,
            # 训练监控配置
            "use_wandb": self.config.get("monitoring", {}).get("use_wandb", False),
            "use_tensorboard": self.config.get("monitoring", {}).get("use_tensorboard", True),
            "wandb_project": self.config.get("monitoring", {}).get("wandb_project", None),
        })

        # 解析JSON结果
        result_data = json.loads(result)

        self.log(f"✓ SFT训练完成")
        self.log(f"  - 模型路径: {result_data['output_dir']}")
        self.log(f"  - 状态: {result_data['status']}")

        self.results["sft_training"] = result_data

        return result_data["output_dir"]
    
    def stage3_sft_evaluation(self, model_path):
        """阶段3: SFT评估"""
        self.log("\n" + "=" * 50)
        self.log("阶段3: SFT评估")
        self.log("=" * 50)
        
        result = self.rl_tool.run({
            "action": "evaluate",
            "model_path": model_path,
            "max_samples": self.config["eval"]["max_samples"],
            "use_lora": True,
        })
        eval_data = json.loads(result)

        self.log(f"✓ SFT评估完成")
        self.log(f"  - 准确率: {eval_data['accuracy']}")
        self.log(f"  - 平均奖励: {eval_data['average_reward']}")

        self.results["sft_evaluation"] = eval_data

        return eval_data
    
    def stage4_grpo_training(self, sft_model_path):
        """阶段4: GRPO训练"""
        self.log("\n" + "=" * 50)
        self.log("阶段4: GRPO训练")
        self.log("=" * 50)

        grpo_config = self.config["grpo"]

        result = self.rl_tool.run({
            "action": "train",
            "algorithm": "grpo",
            "model_name": sft_model_path,
            "output_dir": grpo_config["output_dir"],
            "max_samples": self.config["data"]["max_samples"],
            "num_epochs": grpo_config["num_epochs"],
            "batch_size": grpo_config["batch_size"],
            "use_lora": True,
            # 训练监控配置
            "use_wandb": self.config.get("monitoring", {}).get("use_wandb", False),
            "use_tensorboard": self.config.get("monitoring", {}).get("use_tensorboard", True),
            "wandb_project": self.config.get("monitoring", {}).get("wandb_project", None),
        })

        # 解析JSON结果
        result_data = json.loads(result)

        self.log(f"✓ GRPO训练完成")
        self.log(f"  - 模型路径: {result_data['output_dir']}")
        self.log(f"  - 状态: {result_data['status']}")

        self.results["grpo_training"] = result_data

        return result_data["output_dir"]
    
    def stage5_grpo_evaluation(self, model_path):
        """阶段5: GRPO评估"""
        self.log("\n" + "=" * 50)
        self.log("阶段5: GRPO评估")
        self.log("=" * 50)
        
        result = self.rl_tool.run({
            "action": "evaluate",
            "model_path": model_path,
            "max_samples": self.config["eval"]["max_samples"],
            "use_lora": True,
        })
        eval_data = json.loads(result)

        self.log(f"✓ GRPO评估完成")
        self.log(f"  - 准确率: {eval_data['accuracy']}")
        self.log(f"  - 平均奖励: {eval_data['average_reward']}")

        self.results["grpo_evaluation"] = eval_data

        return eval_data
    
    def stage6_save_results(self):
        """阶段6: 保存结果"""
        self.log("\n" + "=" * 50)
        self.log("阶段6: 保存结果")
        self.log("=" * 50)
        
        # 保存训练结果
        results_path = "training_results.json"
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        self.log(f"✓ 结果已保存到: {results_path}")
    
    def run(self):
        """运行完整流程"""
        try:
            # 阶段1: 数据准备
            self.stage1_prepare_data()
            
            # 阶段2: SFT训练
            sft_model_path = self.stage2_sft_training()
            
            # 阶段3: SFT评估
            self.stage3_sft_evaluation(sft_model_path)
            
            # 阶段4: GRPO训练
            grpo_model_path = self.stage4_grpo_training(sft_model_path)
            
            # 阶段5: GRPO评估
            self.stage5_grpo_evaluation(grpo_model_path)
            
            # 阶段6: 保存结果
            self.stage6_save_results()
            
            self.log("\n" + "=" * 50)
            self.log("✓ 训练流程完成!")
            self.log("=" * 50)
            
        except Exception as e:
            self.log(f"\n✗ 训练失败: {str(e)}")
            raise

# 使用示例
if __name__ == "__main__":
    # 创建配置文件
    config = {
        "model": {
            "base_model": "Qwen/Qwen3-0.6B"
        },
        "data": {
            "max_samples": 1000  # 使用1000个样本
        },
        "sft": {
            "output_dir": "./models/sft_model",
            "num_epochs": 3,
            "batch_size": 8,
        },
        "grpo": {
            "output_dir": "./models/grpo_model",
            "num_epochs": 3,
            "batch_size": 4,
        },
        "eval": {
            "max_samples": 200,
            "sft_accuracy_threshold": 0.40  # SFT准确率阈值
        },
        "monitoring": {
            "use_wandb": False,  # 是否使用Wandb
            "use_tensorboard": True,  # 是否使用TensorBoard
            "wandb_project": "agentic-rl-pipeline"  # Wandb项目名
        }
    }
    
    # 保存配置
    with open("config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    # 运行训练流程
    pipeline = AgenticRLPipeline("config.json")
    pipeline.run()
```

运行这个脚本，完整的训练流程一气呵成。

几个实战小建议：

<strong>从小规模开始</strong>:别上来就全量训练。先用 100-1000 个样本快速迭代，验证流程和参数没问题，再扩大规模。省时省力省显存。

<strong>数据质量检查</strong>:训练前务必检查数据质量——格式对不对、答案准不准、有没有重复。可以用以下代码：

```python
def check_data_quality(dataset):
    """检查数据质量"""
    issues = []

    # 检查必需字段
    required_fields = ["prompt", "completion"]
    for field in required_fields:
        if field not in dataset.column_names:
            issues.append(f"缺少字段: {field}")

    # 检查空值
    for i, sample in enumerate(dataset):
        if not sample["prompt"] or not sample["completion"]:
            issues.append(f"样本{i}包含空值")

    # 检查重复
    prompts = [s["prompt"] for s in dataset]
    duplicates = len(prompts) - len(set(prompts))
    if duplicates > 0:
        issues.append(f"发现{duplicates}个重复样本")

    return issues

# 使用
issues = check_data_quality(dataset)
if issues:
    print("数据质量问题:")
    for issue in issues:
        print(f"  - {issue}")
else:
    print("✓ 数据质量检查通过")
```

<strong>数据增强</strong>:数据量不够怎么办？可以试试改写问题（答案不变）、生成相似题目、反向翻译等。但要注意保持数据质量，别引入噪声。

### 11.6.2 超参数调优

超参数调得好不好，直接影响模型效果。下面是三种常用的调优策略。

<strong>（1）网格搜索</strong>

<strong>网格搜索（Grid Search）</strong>——最暴力的方法，把所有参数组合试一遍，选最好的。

```python
# 定义参数网格
param_grid = {
    "learning_rate": [1e-5, 5e-5, 1e-4],
    "lora_rank": [8, 16, 32],
    "kl_coef": [0.05, 0.1, 0.2],
}

best_accuracy = 0
best_params = None

# 遍历所有组合
for lr in param_grid["learning_rate"]:
    for rank in param_grid["lora_rank"]:
        for kl in param_grid["kl_coef"]:
            print(f"测试参数: lr={lr}, rank={rank}, kl={kl}")

            # 训练模型
            result = rl_tool.run({
                "action": "train",
                "algorithm": "grpo",
                "learning_rate": lr,
                "lora_rank": rank,
                "kl_coef": kl,
                # 其他参数...
            })

            # 评估模型
            eval_result = rl_tool.run({
                "action": "evaluate",
                "model_path": result["model_path"],
            })

            # 更新最佳参数
            if eval_result["accuracy"] > best_accuracy:
                best_accuracy = eval_result["accuracy"]
                best_params = {"lr": lr, "rank": rank, "kl": kl}

print(f"最佳参数: {best_params}")
print(f"最佳准确率: {best_accuracy:.2%}")
```

网格搜索的优点：简单粗暴，一定能找到全局最优。缺点：参数多时组合爆炸，计算成本扛不住。

<strong>（2）随机搜索</strong>

<strong>随机搜索（Random Search）</strong>——随机抽参数组合，比网格搜索更高效。

```python
import random

# 定义参数范围
param_ranges = {
    "learning_rate": (1e-6, 1e-4),  # 对数均匀分布
    "lora_rank": [4, 8, 16, 32, 64],
    "kl_coef": (0.01, 0.5),
}

best_accuracy = 0
best_params = None

# 随机采样N次
N = 10
for i in range(N):
    # 随机采样参数
    lr = 10 ** random.uniform(-6, -4)  # 对数均匀
    rank = random.choice(param_ranges["lora_rank"])
    kl = random.uniform(0.01, 0.5)

    print(f"[{i+1}/{N}] 测试参数: lr={lr:.2e}, rank={rank}, kl={kl:.3f}")

    # 训练和评估(同上)
    # ...

print(f"最佳参数: {best_params}")
print(f"最佳准确率: {best_accuracy:.2%}")
```

随机搜索的优点：效率高，适合参数空间大的场景。缺点：可能错过最优解。

<strong>（3）贝叶斯优化</strong>

<strong>贝叶斯优化（Bayesian Optimization）</strong>——用概率模型指导搜索，比随机搜索更"聪明"。可以用 Optuna 等库：

```python
import optuna

def objective(trial):
    """优化目标函数"""
    # 采样参数
    lr = trial.suggest_loguniform("learning_rate", 1e-6, 1e-4)
    rank = trial.suggest_categorical("lora_rank", [8, 16, 32])
    kl = trial.suggest_uniform("kl_coef", 0.01, 0.5)

    # 训练模型
    result = rl_tool.run({
        "action": "train",
        "algorithm": "grpo",
        "learning_rate": lr,
        "lora_rank": rank,
        "kl_coef": kl,
        # 其他参数...
    })

    # 评估模型
    eval_result = rl_tool.run({
        "action": "evaluate",
        "model_path": result["model_path"],
    })

    return eval_result["accuracy"]

# 创建研究
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

# 打印最佳参数
print(f"最佳参数: {study.best_params}")
print(f"最佳准确率: {study.best_value:.2%}")
```

贝叶斯优化的优点：样本效率高，能快速收敛到好参数。缺点：实现复杂，需要额外的库。

如表 11.8 所示，不同调优方法的对比。

<div align="center">
  <p>表 11.8 超参数调优方法对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-8.png" alt="" width="85%"/>
</div>
### 11.6.3 分布式训练

数据量和模型规模一上来，单 GPU 就扛不住了。这时需要分布式训练来加速。HelloAgents 基于 TRL 和 Hugging Face Accelerate，天然支持多 GPU 和多节点分布式训练。

<strong>方案选择建议</strong>:

- <strong>单机多卡（2-8 卡）</strong>:用 DDP，简单高效
- <strong>大模型（>7B）</strong>:用 DeepSpeed ZeRO-2 或 ZeRO-3
- <strong>多节点集群</strong>:用 DeepSpeed ZeRO-3 + Offload

<strong>（1）配置 Accelerate</strong>

先创建 Accelerate 配置文件，运行：

```bash
accelerate config
```

按照提示选择配置（以下示例为单机 4 卡 + DeepSpeed ZeRO-2）：

```
In which compute environment are you running?
> This machine

Which type of machine are you using?
> multi-GPU

How many different machines will you use?
> 1

Do you wish to optimize your script with torch dynamo?
> NO

Do you want to use DeepSpeed?
> YES

Which DeepSpeed config file do you want to use?
> ZeRO-2

How many GPU(s) should be used for distributed training?
> 4
```

配置文件会生成在 `~/.cache/huggingface/accelerate/default_config.yaml`。

<strong>（2）使用 DDP 训练</strong>

<strong>数据并行（DDP）</strong>——最简单的分布式方案：每个 GPU 持有完整模型副本，数据切分到各个 GPU 上。

<strong>Accelerate 配置文件</strong> (`multi_gpu_ddp.yaml`):

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_processes: 4  # GPU数量
machine_rank: 0
num_machines: 1
gpu_ids: all
mixed_precision: fp16
```

<strong>训练脚本</strong> (无需修改):

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 训练代码完全不变
result = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/grpo_ddp",
    "num_epochs": 3,
    "batch_size": 4,  # 每个GPU的batch size
    "use_lora": True,
})
```

<strong>启动训练</strong>:

```bash
# 使用配置文件
accelerate launch --config_file multi_gpu_ddp.yaml train_script.py

# 或者直接指定参数
accelerate launch --num_processes 4 --mixed_precision fp16 train_script.py
```

<strong>（3）使用 DeepSpeed ZeRO 训练</strong>

<strong>DeepSpeed ZeRO</strong>通过分片存储优化器状态、梯度和模型参数，大幅降低显存占用，能训练更大的模型、用更大的 batch size。

<strong>ZeRO-2 配置文件</strong> (`deepspeed_zero2.yaml`):

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
num_processes: 4
machine_rank: 0
num_machines: 1
gpu_ids: all
mixed_precision: fp16
deepspeed_config:
  gradient_accumulation_steps: 4
  gradient_clipping: 1.0
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: false
  zero_stage: 2  # ZeRO-2
```

<strong>ZeRO-3 配置文件</strong> (`deepspeed_zero3.yaml`):

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
num_processes: 4
machine_rank: 0
num_machines: 1
gpu_ids: all
mixed_precision: fp16
deepspeed_config:
  gradient_accumulation_steps: 4
  gradient_clipping: 1.0
  offload_optimizer_device: cpu  # 优化器状态卸载到CPU
  offload_param_device: cpu      # 参数卸载到CPU
  zero3_init_flag: true
  zero_stage: 3  # ZeRO-3
```

<strong>启动训练</strong>:

```bash
# ZeRO-2
accelerate launch --config_file deepspeed_zero2.yaml train_script.py

# ZeRO-3
accelerate launch --config_file deepspeed_zero3.yaml train_script.py
```

如表 11.9 所示，这是 Qwen3-0.6B 模型用不同方式训练的显存对比:

<div align="center">
  <p>表 11.9 显存对比 (Qwen3-0.6B 模型)</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/11-figures/11-table-9.png" alt="" width="85%"/>
</div>

<strong>（4）多节点训练</strong>

对于超大规模训练，可以使用多个节点(机器)。

<strong>主节点配置</strong> (`multi_node_main.yaml`):

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
num_processes: 16  # 4节点 x 4GPU
machine_rank: 0    # 主节点
num_machines: 4
main_process_ip: 192.168.1.100  # 主节点IP
main_process_port: 29500
gpu_ids: all
mixed_precision: fp16
deepspeed_config:
  zero_stage: 3
  offload_optimizer_device: cpu
  offload_param_device: cpu
```

<strong>工作节点配置</strong> (修改`machine_rank`为 1, 2, 3):

```yaml
machine_rank: 1  # 工作节点1
# 其他配置相同
```

<strong>启动训练</strong>:

```bash
# 在主节点上
accelerate launch --config_file multi_node_main.yaml train_script.py

# 在工作节点1上
accelerate launch --config_file multi_node_worker1.yaml train_script.py

# 在工作节点2上
accelerate launch --config_file multi_node_worker2.yaml train_script.py

# 在工作节点3上
accelerate launch --config_file multi_node_worker3.yaml train_script.py
```

<strong>（5）分布式训练最佳实践</strong>

<strong>1. Batch Size 调整</strong>

分布式训练时，总 batch size = `per_device_batch_size × num_gpus × gradient_accumulation_steps`

```python
# 单GPU: batch_size=4, gradient_accumulation=4, 总batch=16
# 4GPU DDP: batch_size=4, gradient_accumulation=1, 总batch=16 (保持一致)
```

<strong>2. 学习率缩放</strong>

使用线性缩放规则: `lr_new = lr_base × sqrt(total_batch_size_new / total_batch_size_base)`

```python
# 基准: 单GPU, batch=16, lr=5e-5
# 4GPU: batch=64, lr=5e-5 × sqrt(64/16) = 1e-4
```

<strong>3. 监控和调试</strong>

```python
# 启用详细日志
export ACCELERATE_LOG_LEVEL=INFO

# 启用NCCL调试(多节点)
export NCCL_DEBUG=INFO

# 检查GPU利用率
watch -n 1 nvidia-smi
```

### 11.6.4 生产部署

模型训好了，最终要部署上线。下面是一些关键步骤。

<strong>（1）模型导出</strong>

将 LoRA 权重合并到基础模型，方便部署:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")

# 加载LoRA权重
model = PeftModel.from_pretrained(base_model, "./models/grpo_model")

# 合并权重
merged_model = model.merge_and_unload()

# 保存合并后的模型
merged_model.save_pretrained("./models/merged_model")

# 保存tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
tokenizer.save_pretrained("./models/merged_model")

print("✓ 模型已导出到: ./models/merged_model")
```

<strong>（2）推理优化</strong>

使用量化和优化技术加速推理:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 加载模型(使用8-bit量化)
model = AutoModelForCausalLM.from_pretrained(
    "./models/merged_model",
    load_in_8bit=True,  # 8-bit量化
    device_map="auto",  # 自动分配设备
)

tokenizer = AutoTokenizer.from_pretrained("./models/merged_model")

# 推理
def generate_answer(question):
    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    return response

# 测试
question = "What is 48 + 24?"
answer = generate_answer(question)
print(answer)
```

<strong>（3）API 服务</strong>

使用 FastAPI 创建推理服务:

```python
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

app = FastAPI()

# 加载模型
model = AutoModelForCausalLM.from_pretrained("./models/merged_model")
tokenizer = AutoTokenizer.from_pretrained("./models/merged_model")

class Question(BaseModel):
    text: str
    max_tokens: int = 512

class Answer(BaseModel):
    text: str
    confidence: float

@app.post("/generate", response_model=Answer)
def generate(question: Question):
    """生成答案"""
    prompt = f"<|im_start|>user\n{question.text}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=question.max_tokens,
        temperature=0.7,
        return_dict_in_generate=True,
        output_scores=True,
    )

    response = tokenizer.decode(outputs.sequences[0], skip_special_tokens=False)

    # 计算置信度(简化版)
    confidence = 0.8  # 实际应该基于输出概率计算

    return Answer(text=response, confidence=confidence)

# 运行: uvicorn api:app --host 0.0.0.0 --port 8000
```



## 11.8 本章小结

回顾一下本章的核心内容。

<strong>（1）Agentic RL 的本质</strong>

Agentic RL 就是把 LLM 当作可学习策略，放进智能体的"感知 → 决策 → 执行"循环里，用强化学习训练它完成多步任务。和传统后训练（PBRFT）的核心区别在于：

- <strong>任务性质</strong>:从单轮对话优化扩展到多步序贯决策
- <strong>状态空间</strong>:从静态提示扩展到动态演化的环境状态
- <strong>行动空间</strong>:从纯文本生成扩展到文本 + 工具 + 环境操作
- <strong>奖励设计</strong>:从单步质量评估扩展到长期累积回报
- <strong>优化目标</strong>:从短期响应质量扩展到长期任务成功

<strong>（2）六大核心能力</strong>

Agentic RL 要给智能体装上六种"超能力"：

1. <strong>推理（Reasoning）</strong>:多步逻辑推导
2. <strong>工具使用（Tool Use）</strong>:API/工具调用
3. <strong>记忆（Memory）</strong>:长期信息保持
4. <strong>规划（Planning）</strong>:行动序列规划
5. <strong>自我改进（Self-Improvement）</strong>:从错误中学习
6. <strong>感知（Perception）</strong>:多模态理解

<strong>（3）训练流程</strong>

完整的 Agentic RL 训练路线：

1. <strong>预训练（Pretraining）</strong>:在大规模文本上学习语言知识（通常直接用现成的预训练模型）
2. <strong>监督微调（SFT）</strong>:学习任务格式和基础推理能力——"打地基"
3. <strong>强化学习（RL）</strong>:通过试错优化推理策略，超越训练数据质量——"盖高楼"

SFT 是基础，RL 是提升。没有 SFT 打底，RL 很难成功；没有 RL 优化，模型只能模仿训练数据。

想继续深入？建议按以下路径学习：

<strong>基础阶段</strong>

1. <strong>强化学习基础</strong>:MDP、策略梯度、PPO 等基本概念
2. <strong>LLM 基础</strong>:Transformer、预训练、微调
3. <strong>动手实践</strong>:跑通本章示例代码，理解完整流程

<strong>进阶阶段</strong>

1. <strong>深入 TRL</strong>:研究 TRL 库源码，搞懂 SFT 和 GRPO 的算法细节
2. <strong>自定义数据集</strong>:用自己的数据训练模型
3. <strong>自定义奖励函数</strong>:为自己的任务设计奖励
4. <strong>参数调优</strong>:系统地调超参数，提升模型性能

<strong>高级阶段</strong>

1. <strong>多步推理</strong>:长序列推理任务的研究
2. <strong>工具学习</strong>:让智能体学会使用工具
3. <strong>多智能体</strong>:多智能体协作
4. <strong>前沿论文</strong>:追踪最新研究进展



掌握 Agentic RL 技术，你就能构建出真正"能干活"的智能体系统——不只是聊天，而是推理、规划、使用工具、持续进化。



## 参考文献

[1] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint arXiv:1707.06347*.

[2] Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Zhang, M., ... & Guo, D. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. *arXiv preprint arXiv:2402.03300*.

[3] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., ... & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685*.

[4] Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., ... & Schulman, J. (2021). Training Verifiers to Solve Math Word Problems. *arXiv preprint arXiv:2110.14168*.

[5] Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... & Lowe, R. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems*, 35, 27730-27744.

[6] Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *arXiv preprint arXiv:2305.18290*.

[7] Lee, H., Phatale, S., Mansoor, H., Lu, K., Mesnard, T., Bishop, C., ... & Rastogi, A. (2023). RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback. *arXiv preprint arXiv:2309.00267*.

[8] Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., ... & Zhou, D. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *Advances in Neural Information Processing Systems*, 35, 24824-24837.

[9] von Werra, L., Belkada, Y., Tunstall, L., Beeching, E., Thrush, T., Lambert, N., & Huang, S. (2020). TRL: Transformer Reinforcement Learning. *GitHub repository*. https://github.com/huggingface/trl

[10] Qwen Team. (2025). Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388*.

[11] Bai, Y., Jones, A., Ndousse, K., Askell, A., Chen, A., DasSarma, N., ... & Kaplan, J. (2022). Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. *arXiv preprint arXiv:2204.05862*.

[12] Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., ... & Zhou, D. (2022). Self-Consistency Improves Chain of Thought Reasoning in Language Models. *arXiv preprint arXiv:2203.11171*.

[13] Christiano, P. F., Leike, J., Brown, T., Martic, M., Legg, S., & Amodei, D. (2017). Deep Reinforcement Learning from Human Preferences. *Advances in Neural Information Processing Systems*, 30.

[14] Stiennon, N., Ouyang, L., Wu, J., Ziegler, D., Lowe, R., Voss, C., ... & Christiano, P. F. (2020). Learning to summarize with human feedback. *Advances in Neural Information Processing Systems*, 33, 3008-3021.

[15] Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., ... & Irving, G. (2019). Fine-Tuning Language Models from Human Preferences. *arXiv preprint arXiv:1909.08593*.

## 习题

> <strong>提示</strong>：部分习题没有标准答案，重点在于培养学习者对 Agentic RL 和智能体训练的综合理解和实践能力。

1. 本章介绍了从 LLM 训练到 Agentic RL 的演进过程。请分析：

   - 在 11.1.3 节的表 11.1 中，对比了 PBRFT（基于偏好的强化微调）和 Agentic RL 在 MDP 框架下的差异。请深入解释：为什么 Agentic RL 的状态空间 $s_t = (\text{prompt}, o_1, o_2, ..., o_t)$ 包含历史观察，而 PBRFT 的状态 $s_0 = \text{prompt}$ 只包含初始提示？这种差异对训练过程和最终效果有什么影响？
   - 假设你要训练一个"智能代码调试助手"，它需要：（1）分析代码找出 bug；（2）查阅文档了解 API 用法；（3）修改代码；（4）运行测试验证修复效果。请将这个任务映射到强化学习框架，明确定义状态空间、行动空间、奖励函数和状态转移函数。
   - 在 11.1.1 节中提到，传统监督学习存在"难以优化长期目标"的局限。请设计一个具体的多步推理任务（如数学证明、复杂问题求解），展示为什么监督学习难以优化中间步骤，而强化学习可以通过延迟奖励来解决这个问题。

2. SFT（监督微调）和 GRPO（群组相对策略优化）是本章的两个核心训练方法。基于 11.2 节和 11.3 节的内容，请深入思考：

   > <strong>提示</strong>：这是一道动手实践题，建议实际操作

   - 在 11.2.4 节的 SFT 训练代码中，我们使用了 LoRA（低秩适配）技术来减少训练参数。请分析：LoRA 的核心思想是什么？为什么它能够用少量参数（如 0.16%）实现接近全参数微调的效果？在什么情况下应该选择 LoRA 而不是全参数微调？
   - GRPO 算法（11.3 节）相比传统的 PPO 算法有什么优势？请对比两者的训练流程，分析 GRPO 如何通过"群组相对奖励"来简化训练过程并提升稳定性。如果要将 GRPO 应用到其他任务（如代码生成、对话优化），需要做哪些调整？
   - 请基于 11.2.5 节的代码，扩展 SFT 训练流程，添加以下功能：（1）支持多轮对话数据的训练；（2）添加数据增强策略（如同义改写、难度调整）；（3）实现训练过程的可视化监控（如 loss 曲线、样本质量评估）。

3. 奖励函数设计是 Agentic RL 的核心挑战。基于 11.3.3 节的内容，请完成以下扩展实践：

   > <strong>提示</strong>：这是一道动手实践题，建议实际操作

   - 在 11.3.3 节中，我们为 GSM8K 数学问题设计了简单的二元奖励（正确+1，错误 0）。请设计一个更精细的奖励函数，能够：（1）对部分正确的答案给予部分奖励；（2）对推理过程的合理性进行评分；（3）惩罚过于冗长或低效的解题路径。这个奖励函数应该如何实现？
   - 奖励函数的设计往往需要领域知识。请为以下三个不同的智能体任务设计奖励函数：（1）代码生成助手（需要考虑代码正确性、可读性、效率）；（2）客服对话智能体（需要考虑问题解决率、用户满意度、响应时间）；（3）游戏 AI（需要考虑胜率、策略多样性、对抗鲁棒性）。
   - 在实际应用中，奖励函数可能存在"奖励黑客"（reward hacking）问题：智能体找到了获得高奖励的捷径，但并没有真正完成任务。请举例说明这种现象，并设计防御机制来避免奖励黑客。

4. 在 11.4 节的"数学推理智能体训练"案例中，我们看到了完整的训练流程。请深入分析：

   - 案例中使用了 GSM8K 数据集进行训练和评估。请分析：这个数据集的特点是什么？它适合训练什么类型的推理能力？如果要训练一个能够处理更复杂数学问题（如高等数学、数学证明）的智能体，应该如何扩展数据集和训练方法？
   - 在 11.4.3 节的训练结果中，我们观察到模型在训练集上的准确率提升，但可能存在过拟合风险。请设计一个"泛化能力评估"方案：如何测试模型是否真正学会了数学推理，而不是记住了训练数据？如何通过正则化、数据增强等技术提升泛化能力？
   - 案例中的训练是离线的（使用预先收集的数据集）。请设计一个"在线学习"方案：智能体在实际使用过程中持续收集用户反馈，并自动更新模型。这个方案需要考虑哪些技术挑战（如数据质量控制、灾难性遗忘、安全性保障）？

5. Agentic RL 的一个重要应用是让智能体学会使用工具。请思考：

   - 在 11.1.3 节中提到，Agentic RL 适合优化"需要多步推理、工具使用、长期规划"的任务。请设计一个"工具学习"训练方案：给定一组工具（如搜索引擎、计算器、代码执行器），如何训练智能体学会在合适的时机选择合适的工具？奖励函数应该如何设计？
   - 工具使用往往涉及复杂的依赖关系（如"必须先调用工具 A 获取信息，才能调用工具 B"）。请设计一个"分层强化学习"方案：高层策略负责任务规划，低层策略负责工具调用。这种分层结构如何训练？如何协调高层和低层的优化目标？
   - 在实际应用中，工具的数量可能非常多（如 50+个 API），直接训练可能面临"探索效率低"的问题。请设计一个"课程学习"（curriculum learning）方案：从简单任务（使用少量工具）开始训练，逐步增加任务难度和工具数量。这个方案应该如何设计课程顺序？如何评估智能体是否准备好进入下一阶段？

