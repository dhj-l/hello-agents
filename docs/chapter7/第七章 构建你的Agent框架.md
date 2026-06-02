# 第七章 构建你的智能体框架

你可能用过不少现成的Agent框架——LangChain、AutoGen、CrewAI，开箱即用确实方便。但有没有想过，这些框架内部到底是怎么运转的？就像开自动挡的车，方便归方便，可如果哪天变速箱出了问题，你连问题出在哪儿都不知道。

从本章开始，我们要做一件更有挑战的事：<strong>从零开始，逐步构建一个属于自己的智能体框架——HelloAgents</strong>。

你可能会问：市面上框架那么多，为什么还要自己造一个？

答案很简单——<strong>理解一个东西最好的方式，就是亲手把它造出来</strong>。

HelloAgents 采用"版本迭代"的方式推进。每一章都在前一章基础上增加新功能，就像搭积木一样，一块一块往上垒。最终，我们将利用这个自建框架，高效实现本书后续章节中的高级应用案例。

## 7.1 框架整体架构设计

### 7.1.1 为何需要自建Agent框架

问题来了：市面上已经有LangChain、AutoGen这样的成熟框架，功能强大、社区活跃，为什么还要"重新造轮子"？

（1）市面框架的局限性——用过的人都懂

智能体领域发展太快，几乎每个月都有新概念冒出来。每个框架对智能体都有自己的理解，但核心知识点其实是一致的。问题在于，现有框架普遍存在四个让人头疼的地方：

- <strong>过度抽象的复杂性</strong>：你只想写个"问天气"的小程序，结果发现要先理解Chain、Agent、Tool、Memory、Retriever等十几个概念。以LangChain为例，链式调用机制确实灵活，但对初学者来说，光搞懂这些概念就要花好几天。
- <strong>快速迭代带来的不稳定性</strong>：今天写的代码，下个月框架一升级可能就跑不了了。你有没有经历过`pip install --upgrade`之后项目直接报错的崩溃时刻？这就是商业化框架为了抢市场、频繁改API接口的代价。
- <strong>黑盒化的实现逻辑</strong>：框架把核心逻辑封装得太严实，Agent内部到底怎么"思考"的，你看不到也改不了。出了bug只能去翻文档、发issue，如果社区不够活跃，一个问题可能挂几个月没人理。
- <strong>依赖关系的复杂性</strong>：装一个框架，顺带拉下来几十个依赖包，跟自己项目的其他库冲突了怎么办？这种"依赖地狱"，经历过的人都不想再来第二次。

（2）从使用者到构建者——换一个视角看问题

造自己的框架，本质上是从"开车的人"变成"造车的人"。这个过程虽然辛苦，但收获是深远的：

- <strong>真正理解Agent的工作原理</strong>：亲手写过工具调用的代码，你才知道Agent为什么有时候会"乱调工具"；亲手实现过推理循环，你才能理解不同范式各自的优劣。
- <strong>获得完全的控制权</strong>：每一行代码都是你写的，想改哪里改哪里，不用受制于别人的抽象设计。
- <strong>培养系统设计能力</strong>：框架构建涉及模块化设计、接口抽象、错误处理等软件工程核心技能——这些本事，写一辈子业务代码也未必能练到。

（3）定制化需求——通用框架解决不了所有问题

实际项目中，不同场景对智能体的需求差异巨大。一个医院的问诊Agent和一个外卖点餐Agent，底层逻辑可能完全不同。

- <strong>特定领域的优化需求</strong>：金融风控需要严格的安全策略，医疗问诊需要特殊的提示词模板，教育辅导需要定制化的交互流程——这些都得在通用框架上做深度改造。
- <strong>性能与资源的精确控制</strong>：生产环境对响应时间、内存占用、并发能力都有硬性要求，通用框架的"一刀切"方案往往够不着。
- <strong>学习场景的透明性要求</strong>：对于本书的学习者来说，更需要的是看清楚智能体每一步在干什么，而不是被封装成一个"黑盒函数"。

### 7.1.2 HelloAgents框架的设计理念

一个框架能不能用好，关键看设计理念。HelloAgents只围绕一个核心问题：<strong>怎么让学习者既能快速上手，又能深入理解Agent的工作原理？</strong>

你可以想象一个场景：你第一次打开一个成熟框架的文档，发现要完成一个简单的”问答机器人”，需要先搞懂Chain、Agent、Tool、Memory、Retriever等十几个概念，每个概念背后还有一层抽象。很多初学者就在这一步被劝退了。HelloAgents试图在”功能强大”和”容易上手”之间找到平衡点，围绕四个核心理念展开设计：

（1）轻量级与教学友好的平衡

HelloAgents把核心代码按章节拆开，每一章对应一个独立的功能模块。这样做的原则很简单：任何有Python基础的开发者，都应该能在合理时间内完全读懂框架的代码。依赖方面也走极简路线——除了OpenAI官方SDK和几个必要的基础库，不引入任何重型依赖。出了问题，直接定位到框架代码本身就行。

（2）基于标准API的务实选择

OpenAI的API已经成了事实上的行业标准，几乎所有主流LLM服务商都在兼容这套接口。HelloAgents直接站在这个标准上构建，而不是另起炉灶。好处是什么？你学会了HelloAgents，将来换到其他框架或者集成到现有项目里，底层API调用逻辑完全一致，零迁移成本。

（3）渐进式学习路径

每一章的学习代码都会保存为一个可以`pip install`的历史版本。你不需要从头抄代码，每个核心功能都可以自己选择”用现成的”还是”自己写”。每一步的升级都是自然过渡，不会出现”上一章还在讲小学数学，这一章突然跳到微积分”的断层感。

（4）统一的”工具”抽象——万物皆为工具

这是HelloAgents最关键的架构简化：<strong>除了核心的Agent类，一切皆为Tools</strong>。

在别的框架里，Memory（记忆）、RAG（检索增强生成）、RL（强化学习）、MCP（协议）都是独立模块，各有各的抽象层。但在HelloAgents中，它们统统被当成”工具”来对待。说白了就是——智能体的脑子里只有一件事：需要什么能力，就去调什么工具。这种设计消除了不必要的抽象层，让学习者回归到最直观的”调用工具”这一核心逻辑上。

### 7.1.3 本章学习目标

先看看第七章的"施工图纸"——我们要搭建的HelloAgents框架长这样：

```
hello-agents/
├── hello_agents/
│   │
│   ├── core/                     # 核心框架层
│   │   ├── agent.py              # Agent基类
│   │   ├── llm.py                # HelloAgentsLLM统一接口
│   │   ├── message.py            # 消息系统
│   │   ├── config.py             # 配置管理
│   │   └── exceptions.py         # 异常体系
│   │
│   ├── agents/                   # Agent实现层
│   │   ├── simple_agent.py       # SimpleAgent实现
│   │   ├── react_agent.py        # ReActAgent实现
│   │   ├── reflection_agent.py   # ReflectionAgent实现
│   │   └── plan_solve_agent.py   # PlanAndSolveAgent实现
│   │
│   ├── tools/                    # 工具系统层
│   │   ├── base.py               # 工具基类
│   │   ├── registry.py           # 工具注册机制
│   │   ├── chain.py              # 工具链管理系统
│   │   ├── async_executor.py     # 异步工具执行器
│   │   └── builtin/              # 内置工具集
│   │       ├── calculator.py     # 计算工具
│   │       └── search.py         # 搜索工具
└──
```

画完"施工图纸"，我们来聊聊整体思路。HelloAgents的架构遵循三个原则：<strong>分层解耦、职责单一、接口统一</strong>。你可以把它想象成一栋楼的结构设计——核心层是地基（LLM接口、消息系统），Agent层是各楼层（不同范式的实现），工具系统是水电煤（为Agent提供外部能力）。

<strong>快速开始：安装HelloAgents框架</strong>

先动手体验一下，比什么都直观。用pip一行命令就能装好：

```bash
# hello-agents 框架代码可见链接：https://github.com/jjyaoao/HelloAgents
# Python 版本需要>=3.10
pip install "hello-agents==0.1.1"
```

本章的学习有两种姿势，你可以根据自己的节奏来选：

1. <strong>体验式学习</strong>：直接`pip install`装好框架，跑跑示例代码，先感受一下各种功能
2. <strong>深度学习</strong>：跟着本章内容，从零把每个组件自己写一遍，彻底搞懂框架的设计思想

建议路线是<strong>"先体验，后实现"</strong>——先把车开起来，再拆开发动机看原理。本章提供了完整的测试文件，你可以重写核心函数再跑测试，验证自己的实现是否正确。想深入了解或参与开发，可以访问[GitHub仓库](https://github.com/jjyaoao/helloagents)。

先用30秒体验一下用HelloAgents构建智能体是什么感觉：

```python
# 配置好同级文件夹下.env中的大模型API, 可参考code文件夹配套的.env.example，也可以拿前几章的案例的.env文件复用。
from hello_agents import SimpleAgent, HelloAgentsLLM
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 创建LLM实例 - 框架自动检测provider
llm = HelloAgentsLLM()

# 或手动指定provider（可选）
# llm = HelloAgentsLLM(provider="modelscope")

# 创建SimpleAgent
agent = SimpleAgent(
    name="AI助手",
    llm=llm,
    system_prompt="你是一个有用的AI助手"
)

# 基础对话
response = agent.run("你好！请介绍一下自己")
print(response)

# 添加工具功能（可选）
from hello_agents.tools import CalculatorTool
calculator = CalculatorTool()
# 需要实现7.4.1的MySimpleAgent进行调用，后续章节会支持此类调用方式
# agent.add_tool(calculator)

# 现在可以使用工具了
response = agent.run("请帮我计算 2 + 3 * 4")
print(response)

# 查看对话历史
print(f"历史消息数: {len(agent.get_history())}")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 依赖: npm install openai dotenv
// Node.js 18+ 原生支持 fetch
import 'dotenv/config';
import OpenAI from 'openai';

// 模拟 HelloAgentsLLM — 使用 OpenAI 兼容接口
class HelloAgentsLLM {
    constructor({ model, apiKey, baseUrl } = {}) {
        this.model = model || process.env.LLM_MODEL_ID || 'gpt-3.5-turbo';
        this.apiKey = apiKey || process.env.LLM_API_KEY;
        this.baseUrl = baseUrl || process.env.LLM_BASE_URL || 'https://api.openai.com/v1';
        this.client = new OpenAI({ apiKey: this.apiKey, baseURL: this.baseUrl });
    }

    async invoke(messages) {
        const response = await this.client.chat.completions.create({
            model: this.model,
            messages,
        });
        return response.choices[0].message.content;
    }

    async *think(messages) {
        const stream = await this.client.chat.completions.create({
            model: this.model,
            messages,
            stream: true,
        });
        for await (const chunk of stream) {
            const content = chunk.choices[0]?.delta?.content || '';
            if (content) yield content;
        }
    }
}

// 模拟 SimpleAgent
class SimpleAgent {
    constructor({ name, llm, systemPrompt }) {
        this.name = name;
        this.llm = llm;
        this.systemPrompt = systemPrompt;
        this._history = [];
    }

    async run(inputText) {
        const messages = [];
        if (this.systemPrompt) {
            messages.push({ role: 'system', content: this.systemPrompt });
        }
        for (const msg of this._history) {
            messages.push({ role: msg.role, content: msg.content });
        }
        messages.push({ role: 'user', content: inputText });

        const response = await this.llm.invoke(messages);
        this._history.push({ role: 'user', content: inputText });
        this._history.push({ role: 'assistant', content: response });
        return response;
    }

    getHistory() {
        return [...this._history];
    }
}

// 主程序
const llm = new HelloAgentsLLM();

const agent = new SimpleAgent({
    name: 'AI助手',
    llm,
    systemPrompt: '你是一个有用的AI助手',
});

// 基础对话
const response = await agent.run('你好！请介绍一下自己');
console.log(response);

// 工具功能（需要实现 7.4.1 的 MySimpleAgent 进行调用）
// import { CalculatorTool } from 'hello-agents/tools';
// const calculator = new CalculatorTool();
// agent.addTool(calculator);

// 使用工具
const response2 = await agent.run('请帮我计算 2 + 3 * 4');
console.log(response2);

// 查看对话历史
console.log(`历史消息数: ${agent.getHistory().length}`);
```


</details>


## 7.2 HelloAgentsLLM扩展

上一章我们建了一个基础的LLM客户端，能用但不够灵活——就像一部只能打电话的老年机。本节我们要把它升级成一个"万能遥控器"：不管你用的是OpenAI、ModelScope还是本地跑的模型，都能自动识别、无缝切换。

本次升级围绕三个目标：

1. <strong>多提供商支持</strong>：OpenAI、ModelScope、智谱AI随意切换，不被任何一家"绑架"
2. <strong>本地模型集成</strong>：接入VLLM和Ollama这两种高性能本地部署方案，满足数据隐私和成本控制的需求
3. <strong>自动检测机制</strong>：框架能根据环境信息"猜"出你用的是哪个服务商，省去手动配置的麻烦

### 7.2.1 支持多提供商

之前我们的`HelloAgentsLLM`已经能通过`api_key`和`base_url`连接任何兼容OpenAI接口的服务。理论上够用了，但实际开发中，不同服务商的环境变量命名、默认API地址、推荐模型都不一样。每次切换都要手动查文档改配置，谁用谁烦。

怎么解决？引入`<strong>provider</strong>`（服务商）这个概念。你可以把它理解为”一键切换模式”——告诉框架”我要用ModelScope”，它就自动帮你搞定所有配置细节。

下面演示怎么通过<strong>继承</strong>`HelloAgentsLLM`来扩展对ModelScope的支持。为什么用继承而不是直接改库源码？因为直接改源码会导致后续升级困难，这是软件工程的基本原则。

（1）创建自定义LLM类并继承

假设你的项目目录里有一个`my_llm.py`。先导入基类，再创建子类：

```python
# my_llm.py
import os
from typing import Optional
from openai import OpenAI
from hello_agents import HelloAgentsLLM

class MyLLM(HelloAgentsLLM):
    """
    一个自定义的LLM客户端，通过继承增加了对ModelScope的支持。
    """
    pass # 暂时留空
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_llm.js
// 依赖: npm install openai
import OpenAI from 'openai';
// 假设 HelloAgentsLLM 从 hello_agents 框架导入
import { HelloAgentsLLM } from 'hello_agents';

class MyLLM extends HelloAgentsLLM {
    /**
     * 一个自定义的LLM客户端，通过继承增加了对ModelScope的支持
     */
}
```


</details>

（2）重写 `__init__` 方法——拦截特定服务商的请求

接下来是关键一步：在子类里重写`__init__`方法。思路很简单——如果用户指定的是"modelscope"，走我们自己的逻辑；其他情况，统统交给父类处理。

```python
class MyLLM(HelloAgentsLLM):
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = "auto",
        **kwargs
    ):
        # 检查provider是否为我们想处理的'modelscope'
        if provider == "modelscope":
            print("正在使用自定义的 ModelScope Provider")
            self.provider = "modelscope"
            
            # 解析 ModelScope 的凭证
            self.api_key = api_key or os.getenv("MODELSCOPE_API_KEY")
            self.base_url = base_url or "https://api-inference.modelscope.cn/v1/"
            
            # 验证凭证是否存在
            if not self.api_key:
                raise ValueError("ModelScope API key not found. Please set MODELSCOPE_API_KEY environment variable.")

            # 设置默认模型和其他参数
            self.model = model or os.getenv("LLM_MODEL_ID") or "Qwen/Qwen2.5-VL-72B-Instruct"
            self.temperature = kwargs.get('temperature', 0.7)
            self.max_tokens = kwargs.get('max_tokens')
            self.timeout = kwargs.get('timeout', 60)
            
            # 使用获取的参数创建OpenAI客户端实例
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

        else:
            # 如果不是 modelscope, 则完全使用父类的原始逻辑来处理
            super().__init__(model=model, api_key=api_key, base_url=base_url, provider=provider, **kwargs)

```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_llm.js（续）
// 依赖: npm install openai
import 'dotenv/config';
import OpenAI from 'openai';
import { HelloAgentsLLM } from 'hello_agents';

class MyLLM extends HelloAgentsLLM {
    /**
     * 重写构造函数，拦截 ModelScope 的请求
     */
    constructor({ model, apiKey, baseUrl, provider = 'auto', ...kwargs } = {}) {
        if (provider === 'modelscope') {
            console.log('正在使用自定义的 ModelScope Provider');
            // 不能调用 super()（避免触发父类的 provider 检测），手动设置属性
            this.provider = 'modelscope';

            this.apiKey = apiKey || process.env.MODELSCOPE_API_KEY;
            this.baseUrl = baseUrl || 'https://api-inference.modelscope.cn/v1/';

            if (!this.apiKey) {
                throw new Error('ModelScope API key not found. Please set MODELSCOPE_API_KEY environment variable.');
            }

            this.model = model || process.env.LLM_MODEL_ID || 'Qwen/Qwen2.5-VL-72B-Instruct';
            this.temperature = kwargs.temperature ?? 0.7;
            this.maxTokens = kwargs.maxTokens ?? null;
            this.timeout = kwargs.timeout ?? 60;

            this.client = new OpenAI({
                apiKey: this.apiKey,
                baseURL: this.baseUrl,
                timeout: this.timeout,
            });
        } else {
            // 如果不是 modelscope，则完全使用父类的原始逻辑来处理
            super({ model, apiKey, baseUrl, provider, ...kwargs });
        }
    }
}
```


</details>

这段代码的核心思想就是”重写”：我们只拦截了`provider=”modelscope”`的情况，其他所有情况通过`super().__init__(...)`原样交给父类。这样既扩展了功能，又没破坏原有逻辑。

（3）用起来——跟原生一样简单

现在，你可以在项目里像使用原生`HelloAgentsLLM`一样使用自己的`MyLLM`，用法完全一致。

先在`.env`文件里配好ModelScope的API密钥：

```bash
# .env file
MODELSCOPE_API_KEY="your-modelscope-api-key"
```

然后在主程序中导入使用：

```python
# my_main.py
from dotenv import load_dotenv
from my_llm import MyLLM # 注意:这里导入我们自己的类

# 加载环境变量
load_dotenv()

# 实例化我们重写的客户端，并指定provider
llm = MyLLM(provider="modelscope") 

# 准备消息
messages = [{"role": "user", "content": "你好，请介绍一下你自己。"}]

# 发起调用，think等方法都已从父类继承，无需重写
response_stream = llm.think(messages)

# 打印响应
print("ModelScope Response:")
for chunk in response_stream:
    # chunk在my_llm库中已经打印过一遍，这里只需要pass即可
    # print(chunk, end="", flush=True)
    pass
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_main.js
// 依赖: npm install dotenv openai
import 'dotenv/config';
import { MyLLM } from './my_llm.js';

// 实例化我们重写的客户端，并指定 provider
const llm = new MyLLM({ provider: 'modelscope' });

// 准备消息
const messages = [{ role: 'user', content: '你好，请介绍一下你自己。' }];

// 发起调用，think 等方法都已从父类继承，无需重写
const responseStream = llm.think(messages);

// 打印响应
console.log('ModelScope Response:');
for await (const chunk of responseStream) {
    process.stdout.write(chunk);
}
console.log();
```


</details>

三步完成——没有动框架源码一行代码，却成功给HelloAgents加上了ModelScope的支持。未来框架升级了，你这个扩展照样能用。

### 7.2.2 本地模型调用

还记得第3.2.3节用Hugging Face Transformers在本地跑模型吗？那个方案适合入门学习和功能验证，但性能有限，不太适合生产环境。

要真正实现高性能的本地模型推理，社区里有两个"明星选手"：<strong>VLLM</strong>和<strong>Ollama</strong>。它们通过连续批处理、PagedAttention等技术，把模型推理速度拉满，并且自动封装成兼容OpenAI标准的API——这意味着，接入HelloAgentsLLM只需要改几行配置。

<strong>VLLM</strong>

VLLM是一个专为LLM推理设计的高性能Python库。你可以把它想象成"模型推理的涡轮增压器"，通过PagedAttention等技术，吞吐量比标准实现高出数倍。先安装：

```python
pip install vllm
```

> 注意：VLLM对CUDA版本有要求，建议参照[官方文档](https://docs.vllm.ai/en/latest/getting_started/installation.html)安装，避免版本不匹配。

装好后，一条命令就能启动兼容OpenAI的API服务。VLLM会自动从Hugging Face下载模型（本地没有的话）。以Qwen1.5-0.5B-Chat为例：

```
# 启动 VLLM 服务，并加载 Qwen1.5-0.5B-Chat 模型
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen1.5-0.5B-Chat \
    --host 0.0.0.0 \
    --port 8000
```

服务启动后，在`http://localhost:8000/v1`地址上就能调用了。

<strong>Ollama</strong>

如果说VLLM是"涡轮增压器"，那Ollama就是"一键启动按钮"。它把模型下载、配置、启动全部打包成一条命令，对新手极其友好。先去Ollama[官网](https://ollama.com)下载安装客户端。

安装后，打开终端，一条命令搞定模型下载和启动（以Llama 3为例）：

```
# 首次运行会自动下载模型，之后会直接启动服务
ollama run llama3
```

看到终端出现交互提示，说明服务已经在后台跑起来了。Ollama默认在`http://localhost:11434/v1`暴露OpenAI兼容接口。

<strong>接入HelloAgentsLLM</strong>

VLLM和Ollama都遵守了行业标准API，所以接入HelloAgentsLLM非常简单——把它们当成一个新的`provider`就好。

连接本地VLLM服务：

```python
llm_client = HelloAgentsLLM(
    provider="vllm",
    model="Qwen/Qwen1.5-0.5B-Chat", # 需与服务启动时指定的模型一致
    base_url="http://localhost:8000/v1",
    api_key="vllm" # 本地服务通常不需要真实API Key，可填任意非空字符串
)
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 依赖: npm install openai dotenv
import 'dotenv/config';
import OpenAI from 'openai';

const llmClient = new OpenAI({
    model: 'Qwen/Qwen1.5-0.5B-Chat', // 需与服务启动时指定的模型一致
    apiKey: 'vllm', // 本地服务通常不需要真实 API Key，可填任意非空字符串
    baseURL: 'http://localhost:8000/v1',
});
```


</details>

也可以通过环境变量实现"零代码修改"——设置好环境变量后，框架自动检测：

```bash
# 在 .env 文件中设置
LLM_BASE_URL="http://localhost:8000/v1"
LLM_API_KEY="vllm"

# Python 代码中直接实例化即可
llm_client = HelloAgentsLLM() # 将自动检测为 vllm
```

连接Ollama也一样简单：

```python
llm_client = HelloAgentsLLM(
    provider="ollama",
    model="llama3", # 需与 `ollama run` 指定的模型一致
    base_url="http://localhost:11434/v1",
    api_key="ollama" # 本地服务同样不需要真实 Key
)
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 依赖: npm install openai dotenv
import 'dotenv/config';
import OpenAI from 'openai';

const llmClient = new OpenAI({
    model: 'llama3', // 需与 `ollama run` 指定的模型一致
    apiKey: 'ollama', // 本地服务同样不需要真实 Key
    baseURL: 'http://localhost:11434/v1',
});
```


</details>

看到没？无论是云端API还是本地模型，核心代码一行不用改，只改配置就行。这种灵活性在实际项目中非常实用——开发时用云端API快速迭代，上线时切到本地模型保护隐私和控制成本。

### 7.2.3 自动检测机制

手动指定provider太麻烦了。`HelloAgentsLLM`内部设计了两个”侦探”方法来帮你自动搞定：<strong>`_auto_detect_provider`</strong>（负责判断你用的是哪个服务商）和<strong>`_resolve_credentials`</strong>（负责根据判断结果配置好所有参数）。

`_auto_detect_provider`的推理逻辑有三层优先级，跟侦探破案一样，先查最明显的线索：

1. <strong>最高优先级：检查环境变量</strong>——最直接的证据。框架依次检查`MODELSCOPE_API_KEY`、`OPENAI_API_KEY`、`ZHIPU_API_KEY`等，发现哪个就认定哪个。

2. <strong>次高优先级：解析base_url</strong>——如果没找到特定环境变量，就去解析通用的`LLM_BASE_URL`：
   - 域名匹配：URL里包含`”api-inference.modelscope.cn”`就是ModelScope，包含`”api.openai.com”`就是OpenAI
   - 端口匹配：包含`:11434`就是Ollama，包含`:8000`大概率是VLLM

3. <strong>辅助判断：分析API Key格式</strong>——某些服务商的Key有固定前缀（比如ModelScope的Key以`”ms-”`开头），可以作为辅助线索。不过这种方法不够可靠，只能当”辅证”用。

核心检测逻辑的代码如下：

```python
def _auto_detect_provider(self, api_key: Optional[str], base_url: Optional[str]) -> str:
    """
    自动检测LLM提供商
    """
    # 1. 检查特定提供商的环境变量 (最高优先级)
    if os.getenv("MODELSCOPE_API_KEY"): return "modelscope"
    if os.getenv("OPENAI_API_KEY"): return "openai"
    if os.getenv("ZHIPU_API_KEY"): return "zhipu"
    # ... 其他服务商的环境变量检查

    # 获取通用的环境变量
    actual_api_key = api_key or os.getenv("LLM_API_KEY")
    actual_base_url = base_url or os.getenv("LLM_BASE_URL")

    # 2. 根据 base_url 判断
    if actual_base_url:
        base_url_lower = actual_base_url.lower()
        if "api-inference.modelscope.cn" in base_url_lower: return "modelscope"
        if "open.bigmodel.cn" in base_url_lower: return "zhipu"
        if "localhost" in base_url_lower or "127.0.0.1" in base_url_lower:
            if ":11434" in base_url_lower: return "ollama"
            if ":8000" in base_url_lower: return "vllm"
            return "local" # 其他本地端口

    # 3. 根据 API 密钥格式辅助判断
    if actual_api_key:
        if actual_api_key.startswith("ms-"): return "modelscope"
        # ... 其他密钥格式判断

    # 4. 默认返回 'auto'，使用通用配置
    return "auto"
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// HelloAgentsLLM 自动检测 LLM 提供商
_autoDetectProvider(apiKey, baseUrl) {
    // 1. 检查特定提供商的环境变量（最高优先级）
    if (process.env.MODELSCOPE_API_KEY) return 'modelscope';
    if (process.env.OPENAI_API_KEY) return 'openai';
    if (process.env.ZHIPU_API_KEY) return 'zhipu';
    // ... 其他服务商的环境变量检查

    const actualApiKey = apiKey || process.env.LLM_API_KEY;
    const actualBaseUrl = baseUrl || process.env.LLM_BASE_URL;

    // 2. 根据 base_url 判断
    if (actualBaseUrl) {
        const baseUrlLower = actualBaseUrl.toLowerCase();
        if (baseUrlLower.includes('api-inference.modelscope.cn')) return 'modelscope';
        if (baseUrlLower.includes('open.bigmodel.cn')) return 'zhipu';
        if (baseUrlLower.includes('localhost') || baseUrlLower.includes('127.0.0.1')) {
            if (baseUrlLower.includes(':11434')) return 'ollama';
            if (baseUrlLower.includes(':8000')) return 'vllm';
            return 'local'; // 其他本地端口
        }
    }

    // 3. 根据 API 密钥格式辅助判断
    if (actualApiKey) {
        if (actualApiKey.startsWith('ms-')) return 'modelscope';
        // ... 其他密钥格式判断
    }

    // 4. 默认返回 'auto'，使用通用配置
    return 'auto';
}
```


</details>

"侦探"确定了服务商之后，"管家"`_resolve_credentials`就登场了——它根据检测结果去查找对应的环境变量，补全默认的`base_url`，让你什么都不用配就能直接用：

```python
def _resolve_credentials(self, api_key: Optional[str], base_url: Optional[str]) -> tuple[str, str]:
    """根据provider解析API密钥和base_url"""
    if self.provider == "openai":
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
        return resolved_api_key, resolved_base_url

    elif self.provider == "modelscope":
        resolved_api_key = api_key or os.getenv("MODELSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
        resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api-inference.modelscope.cn/v1/"
        return resolved_api_key, resolved_base_url
    
    # ... 其他服务商的逻辑
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// HelloAgentsLLM 根据 provider 解析 API 密钥和 base_url
_resolveCredentials(apiKey, baseUrl) {
    if (this.provider === 'openai') {
        const resolvedApiKey = apiKey || process.env.OPENAI_API_KEY || process.env.LLM_API_KEY;
        const resolvedBaseUrl = baseUrl || process.env.LLM_BASE_URL || 'https://api.openai.com/v1';
        return [resolvedApiKey, resolvedBaseUrl];
    }

    if (this.provider === 'modelscope') {
        const resolvedApiKey = apiKey || process.env.MODELSCOPE_API_KEY || process.env.LLM_API_KEY;
        const resolvedBaseUrl = baseUrl || process.env.LLM_BASE_URL || 'https://api-inference.modelscope.cn/v1/';
        return [resolvedApiKey, resolvedBaseUrl];
    }

    // ... 其他服务商的逻辑
}
```


</details>

来看一个实际例子，感受一下自动检测有多省心。假设你想用本地的Ollama服务，只需在`.env`里写两行：

```bash
LLM_BASE_URL="http://localhost:11434/v1"
LLM_MODEL_ID="llama3"
```

不需要配`LLM_API_KEY`，不需要在代码里指定`provider`，Python代码里一行搞定：

```python
from dotenv import load_dotenv
from hello_agents import HelloAgentsLLM

load_dotenv()

# 无需传入 provider，框架会自动检测
llm = HelloAgentsLLM() 
# 框架内部日志会显示检测到 provider 为 'ollama'

# 后续调用方式完全不变
messages = [{"role": "user", "content": "你好！"}]
for chunk in llm.think(messages):
    print(chunk, end="")

```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 依赖: npm install openai dotenv
import 'dotenv/config';
import OpenAI from 'openai';

// 模拟 HelloAgentsLLM 的自动检测行为
class HelloAgentsLLM {
    constructor({ provider = 'auto' } = {}) {
        if (provider === 'auto') {
            this.provider = this._autoDetectProvider();
        } else {
            this.provider = provider;
        }
        // 根据检测结果初始化 OpenAI 客户端 ...
        console.log(`检测到 provider: ${this.provider}`);
    }

    _autoDetectProvider() {
        // 自动检测逻辑参见上文 ...
        return 'auto';
    }

    async *think(messages) {
        // 流式调用 LLM ...
        yield '（流式响应示例）';
    }
}

const llm = new HelloAgentsLLM(); // 将自动检测为 ollama

// 后续调用方式完全不变
const messages = [{ role: 'user', content: '你好！' }];
for await (const chunk of llm.think(messages)) {
    process.stdout.write(chunk);
}
```


</details>

背后发生了什么？`_auto_detect_provider`解析`LLM_BASE_URL`，发现了`"localhost"`和`:11434`，判定为Ollama；然后`_resolve_credentials`自动补全了Ollama的默认参数。整个过程，用户只需要关心两行环境变量配置。

跟第四章的基础版本比，升级后的HelloAgentsLLM强在哪里？看下面这张对比表：

<div align="center">
  <p>表 7.1 HelloAgentLLM不同版本特性对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/7-figures/table-01.png" alt="" width="90%"/>
</div>

如表7.1所示，这条演进路径体现了一个重要的设计原则：<strong>从简单开始，逐步完善</strong>。接口保持简洁，功能逐步增强。



## 7.3 框架接口实现

上一节我们搞定了"跟大模型通信"的问题，但光有通信还不够——就像有了电话，还得有通讯录、有通话记录、有号码归属管理。本节要搭建三个基础组件，帮HelloAgents"管好家"：

- <strong>`message.py`</strong>：定义统一的消息格式，确保智能体与模型之间的"对话记录"标准化
- <strong>`config.py`</strong>：集中管理配置参数，一处修改，全局生效
- <strong>`agent.py`</strong>：定义所有智能体的抽象基类，相当于给后续的Agent们立了一个"标准模板"

### 7.3.1 Message 类

智能体跟大模型对话，就像两个人微信聊天——需要一个统一的消息格式来记录每一条消息的"谁说的""说了什么""什么时候说的"。`Message`类就是干这个的。后续在上下文工程章节中，我们还会对它做扩展。

```python
"""消息系统"""
from typing import Optional, Dict, Any, Literal
from datetime import datetime
from pydantic import BaseModel

# 定义消息角色的类型，限制其取值
MessageRole = Literal["user", "assistant", "system", "tool"]

class Message(BaseModel):
    """消息类"""
    
    content: str
    role: MessageRole
    timestamp: datetime = None
    metadata: Optional[Dict[str, Any]] = None
    
    def __init__(self, content: str, role: MessageRole, **kwargs):
        super().__init__(
            content=content,
            role=role,
            timestamp=kwargs.get('timestamp', datetime.now()),
            metadata=kwargs.get('metadata', {})
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式（OpenAI API格式）"""
        return {
            "role": self.role,
            "content": self.content
        }
    
    def __str__(self) -> str:
        return f"[{self.role}] {self.content}"
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// message.js - 消息系统
// 无额外依赖, Node.js 18+ 原生支持

// 定义消息角色的类型
// 'user' | 'assistant' | 'system' | 'tool'

class Message {
    /**
     * @param {string} content - 消息内容
     * @param {'user'|'assistant'|'system'|'tool'} role - 消息角色
     * @param {Object} [options] - 可选参数
     * @param {Date} [options.timestamp] - 时间戳
     * @param {Object} [options.metadata] - 元数据
     */
    constructor(content, role, { timestamp, metadata } = {}) {
        this.content = content;
        this.role = role;
        this.timestamp = timestamp || new Date();
        this.metadata = metadata || {};
    }

    /** 转换为字典格式（OpenAI API格式） */
    toDict() {
        return {
            role: this.role,
            content: this.content,
        };
    }

    toString() {
        return `[${this.role}] ${this.content}`;
    }
}

export { Message };
```


</details>

这个类有三个设计亮点。第一，`role`字段用`typing.Literal`严格限制为`”user”`, `”assistant”`, `”system”`, `”tool”`四种角色——跟OpenAI API的规范完全对齐，传错了类型直接报错。第二，除了核心的`content`和`role`，还预留了`timestamp`（时间戳）和`metadata`（元数据），给日志记录和未来扩展留了口子。第三，`to_dict()`方法负责把内部的`Message`对象转成OpenAI API兼容的字典格式——对内丰富信息，对外保持兼容。

### 7.3.2 Config 类

`Config`类的作用相当于"控制面板"——把散落在代码各处的配置参数集中管理，还可以从环境变量中读取，不用改代码就能调整行为。

```python
"""配置管理"""
import os
from typing import Optional, Dict, Any
from pydantic import BaseModel

class Config(BaseModel):
    """HelloAgents配置类"""
    
    # LLM配置
    default_model: str = "gpt-3.5-turbo"
    default_provider: str = "openai"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    
    # 系统配置
    debug: bool = False
    log_level: str = "INFO"
    
    # 其他配置
    max_history_length: int = 100
    
    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量创建配置"""
        return cls(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self.dict()
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// config.js - 配置管理
// 无额外依赖, Node.js 18+ 原生支持

import { env } from 'process';

class Config {
    /** HelloAgents 配置类 */

    /**
     * @param {Object} [options] - 配置项
     * @param {string} [options.defaultModel='gpt-3.5-turbo'] - 默认模型
     * @param {string} [options.defaultProvider='openai'] - 默认提供商
     * @param {number} [options.temperature=0.7] - 温度
     * @param {number|null} [options.maxTokens=null] - 最大token数
     * @param {boolean} [options.debug=false] - 调试模式
     * @param {string} [options.logLevel='INFO'] - 日志级别
     * @param {number} [options.maxHistoryLength=100] - 最大历史长度
     */
    constructor({
        defaultModel = 'gpt-3.5-turbo',
        defaultProvider = 'openai',
        temperature = 0.7,
        maxTokens = null,
        debug = false,
        logLevel = 'INFO',
        maxHistoryLength = 100,
    } = {}) {
        this.defaultModel = defaultModel;
        this.defaultProvider = defaultProvider;
        this.temperature = temperature;
        this.maxTokens = maxTokens;
        this.debug = debug;
        this.logLevel = logLevel;
        this.maxHistoryLength = maxHistoryLength;
    }

    /** 从环境变量创建配置 */
    static fromEnv() {
        return new Config({
            debug: (env.DEBUG || 'false').toLowerCase() === 'true',
            logLevel: env.LOG_LEVEL || 'INFO',
            temperature: parseFloat(env.TEMPERATURE || '0.7'),
            maxTokens: env.MAX_TOKENS ? parseInt(env.MAX_TOKENS, 10) : null,
        });
    }

    /** 转换为字典 */
    toDict() {
        return { ...this };
    }
}

export { Config };
```


</details>

几个要点：配置项按逻辑分成"LLM配置""系统配置"等组，一目了然。每个配置都有合理默认值，零配置也能跑起来。最关键的是`from_env()`方法——通过设置环境变量就能覆盖默认值，在部署到不同环境（开发、测试、生产）时特别好用，不用改一行代码。

### 7.3.3 Agent 抽象基类

`Agent`类是整个框架的”顶层模板”。它定义了一个智能体应该具备哪些通用能力，但不管具体怎么实现。你可以把它想象成”智能体的接口合同”——所有的Agent都必须遵守这份合同。

我们用Python的`abc`（Abstract Base Classes）模块来实现它。这就像一份”必须遵守的条款”：所有后续的具体Agent（比如`SimpleAgent`、`ReActAgent`等）都必须实现`run`方法，否则直接报错。

```python
"""Agent基类"""
from abc import ABC, abstractmethod
from typing import Optional, Any
from .message import Message
from .llm import HelloAgentsLLM
from .config import Config

class Agent(ABC):
    """Agent基类"""
    
    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history: list[Message] = []
    
    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        """运行Agent"""
        pass
    
    def add_message(self, message: Message):
        """添加消息到历史记录"""
        self._history.append(message)
    
    def clear_history(self):
        """清空历史记录"""
        self._history.clear()
    
    def get_history(self) -> list[Message]:
        """获取历史记录"""
        return self._history.copy()
    
    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// agent.js - Agent 抽象基类
// 无额外依赖, Node.js 18+ 原生支持

import { Message } from './message.js';
import { Config } from './config.js';

class Agent {
    /**
     * @param {string} name - Agent 名称
     * @param {Object} llm - HelloAgentsLLM 实例
     * @param {string} [systemPrompt] - 系统提示词
     * @param {Config} [config] - 配置对象
     */
    constructor(name, llm, systemPrompt = null, config = null) {
        this.name = name;
        this.llm = llm;
        this.systemPrompt = systemPrompt;
        this.config = config || new Config();
        this._history = [];
    }

    /** 运行 Agent（子类必须实现） */
    run(inputText, ...args) {
        throw new Error('Not implemented: run() must be implemented by subclass');
    }

    /** 添加消息到历史记录 */
    addMessage(message) {
        this._history.push(message);
    }

    /** 清空历史记录 */
    clearHistory() {
        this._history = [];
    }

    /** 获取历史记录 */
    getHistory() {
        return [...this._history];
    }

    toString() {
        return `Agent(name=${this.name}, provider=${this.llm.provider})`;
    }
}

export { Agent };
```


</details>

这个基类有几个关键设计。首先，构造函数`__init__`明确了Agent的四个核心依赖：名称、LLM实例、系统提示词、配置。其次，用`@abstractmethod`装饰的`run`方法是"强制条款"——子类不实现就无法实例化。最后，基类还贴心地提供了历史记录管理方法（添加消息、清空历史、查看历史），这些方法跟前面的`Message`类配合使用，构成了框架的基础数据流。

至此，HelloAgents的"地基"就打好了。

## 7.4 Agent范式的框架化实现

还记得第四章吗？我们从零写了ReAct、Plan-and-Solve、Reflection三种经典Agent范式。那些代码能跑，但各写各的，缺乏统一规范。本节要把它们"穿上制服"——基于框架统一重构，同时新增一个SimpleAgent作为基础对话范式。

这次重构的核心目标有三个：

1. <strong>提示词工程升级</strong>：把第四章针对特定任务的提示词，升级为通用化设计，同时增强格式约束和角色定义
2. <strong>接口标准化</strong>：所有Agent共享同一套初始化参数、方法签名和历史管理机制——"换一个Agent不用换一套调用方式"
3. <strong>高度可配置</strong>：支持用户自定义提示词模板、配置参数和执行策略

### 7.4.1 SimpleAgent

SimpleAgent是最基础的Agent——你可以把它想象成一个"会聊天的智能体"，能正常对话，也支持调用工具。它就像一个刚入职的实习生：能接活、能回话、需要的时候还会用工具查资料。

我们通过继承框架里的`SimpleAgent`类并重写核心方法，来实现一个可扩展的版本。先在项目目录里创建`my_simple_agent.py`：

```python
# my_simple_agent.py
from typing import Optional, Iterator
from hello_agents import SimpleAgent, HelloAgentsLLM, Config, Message

class MySimpleAgent(SimpleAgent):
    """
    重写的简单对话Agent
    展示如何基于框架基类构建自定义Agent
    """

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        tool_registry: Optional['ToolRegistry'] = None,
        enable_tool_calling: bool = True
    ):
        super().__init__(name, llm, system_prompt, config)
        self.tool_registry = tool_registry
        self.enable_tool_calling = enable_tool_calling and tool_registry is not None
        print(f"✅ {name} 初始化完成，工具调用: {'启用' if self.enable_tool_calling else '禁用'}")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_simple_agent.js
// 无额外依赖, Node.js 18+ 原生支持
import { SimpleAgent } from 'hello_agents';

class MySimpleAgent extends SimpleAgent {
    /**
     * 重写的简单对话 Agent，展示如何基于框架基类构建自定义 Agent
     */
    constructor({ name, llm, systemPrompt = null, config = null, toolRegistry = null, enableToolCalling = true }) {
        super(name, llm, systemPrompt, config);
        this.toolRegistry = toolRegistry;
        this.enableToolCalling = enableToolCalling && toolRegistry !== null;
        console.log(`✅ ${name} 初始化完成，工具调用: ${this.enableToolCalling ? '启用' : '禁用'}`);
    }
}
```


</details>

接下来重写`run`方法。SimpleAgent支持可选的工具调用功能——不用工具时就是个纯粹的聊天机器人，挂上工具后就变成了"能查资料的助手"：

```python
# 继续在 my_simple_agent.py 中添加
import re

class MySimpleAgent(SimpleAgent):
    # ... 前面的 __init__ 方法

    def run(self, input_text: str, max_tool_iterations: int = 3, **kwargs) -> str:
        """
        重写的运行方法 - 实现简单对话逻辑，支持可选工具调用
        """
        print(f"🤖 {self.name} 正在处理: {input_text}")

        # 构建消息列表
        messages = []

        # 添加系统消息（可能包含工具信息）
        enhanced_system_prompt = self._get_enhanced_system_prompt()
        messages.append({"role": "system", "content": enhanced_system_prompt})

        # 添加历史消息
        for msg in self._history:
            messages.append({"role": msg.role, "content": msg.content})

        # 添加当前用户消息
        messages.append({"role": "user", "content": input_text})

        # 如果没有启用工具调用，使用简单对话逻辑
        if not self.enable_tool_calling:
            response = self.llm.invoke(messages, **kwargs)
            self.add_message(Message(input_text, "user"))
            self.add_message(Message(response, "assistant"))
            print(f"✅ {self.name} 响应完成")
            return response

        # 支持多轮工具调用的逻辑
        return self._run_with_tools(messages, input_text, max_tool_iterations, **kwargs)

    def _get_enhanced_system_prompt(self) -> str:
        """构建增强的系统提示词，包含工具信息"""
        base_prompt = self.system_prompt or "你是一个有用的AI助手。"

        if not self.enable_tool_calling or not self.tool_registry:
            return base_prompt

        # 获取工具描述
        tools_description = self.tool_registry.get_tools_description()
        if not tools_description or tools_description == "暂无可用工具":
            return base_prompt

        tools_section = "\n\n## 可用工具\n"
        tools_section += "你可以使用以下工具来帮助回答问题:\n"
        tools_section += tools_description + "\n"

        tools_section += "\n## 工具调用格式\n"
        tools_section += "当需要使用工具时，请使用以下格式:\n"
        tools_section += "`[TOOL_CALL:{tool_name}:{parameters}]`\n"
        tools_section += "例如:`[TOOL_CALL:search:Python编程]` 或 `[TOOL_CALL:memory:recall=用户信息]`\n\n"
        tools_section += "工具调用结果会自动插入到对话中，然后你可以基于结果继续回答。\n"

        return base_prompt + tools_section
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_simple_agent.js（续）
// 无额外依赖, Node.js 18+ 原生支持

import { Message } from 'hello_agents';

class MySimpleAgent extends SimpleAgent {
    // ... 前面的 constructor 方法

    /**
     * 重写的运行方法 - 实现简单对话逻辑，支持可选工具调用
     */
    async run(inputText, { maxToolIterations = 3 } = {}) {
        console.log(`🤖 ${this.name} 正在处理: ${inputText}`);

        // 构建消息列表
        const messages = [];

        // 添加系统消息（可能包含工具信息）
        const enhancedSystemPrompt = this._getEnhancedSystemPrompt();
        messages.push({ role: 'system', content: enhancedSystemPrompt });

        // 添加历史消息
        for (const msg of this._history) {
            messages.push({ role: msg.role, content: msg.content });
        }

        // 添加当前用户消息
        messages.push({ role: 'user', content: inputText });

        // 如果没有启用工具调用，使用简单对话逻辑
        if (!this.enableToolCalling) {
            const response = await this.llm.invoke(messages);
            this.addMessage(new Message(inputText, 'user'));
            this.addMessage(new Message(response, 'assistant'));
            console.log(`✅ ${this.name} 响应完成`);
            return response;
        }

        // 支持多轮工具调用的逻辑
        return this._runWithTools(messages, inputText, maxToolIterations);
    }

    /** 构建增强的系统提示词，包含工具信息 */
    _getEnhancedSystemPrompt() {
        const basePrompt = this.systemPrompt || '你是一个有用的AI助手。';

        if (!this.enableToolCalling || !this.toolRegistry) {
            return basePrompt;
        }

        // 获取工具描述
        const toolsDescription = this.toolRegistry.getToolsDescription();
        if (!toolsDescription || toolsDescription === '暂无可用工具') {
            return basePrompt;
        }

        let toolsSection = '\n\n## 可用工具\n';
        toolsSection += '你可以使用以下工具来帮助回答问题:\n';
        toolsSection += toolsDescription + '\n';
        toolsSection += '\n## 工具调用格式\n';
        toolsSection += '当需要使用工具时，请使用以下格式:\n';
        toolsSection += '`[TOOL_CALL:{tool_name}:{parameters}]`\n';
        toolsSection += '例如:`[TOOL_CALL:search:Python编程]` 或 `[TOOL_CALL:memory:recall=用户信息]`\n\n';
        toolsSection += '工具调用结果会自动插入到对话中，然后你可以基于结果继续回答。\n';

        return basePrompt + toolsSection;
    }
}
```


</details>

下面是工具调用的核心逻辑——当模型的回复中包含工具调用标记时，自动解析、执行、把结果喂回给模型：

```python
# 继续在 my_simple_agent.py 中添加
class MySimpleAgent(SimpleAgent):
    # ... 前面的方法

    def _run_with_tools(self, messages: list, input_text: str, max_tool_iterations: int, **kwargs) -> str:
        """支持工具调用的运行逻辑"""
        current_iteration = 0
        final_response = ""

        while current_iteration < max_tool_iterations:
            # 调用LLM
            response = self.llm.invoke(messages, **kwargs)

            # 检查是否有工具调用
            tool_calls = self._parse_tool_calls(response)

            if tool_calls:
                print(f"🔧 检测到 {len(tool_calls)} 个工具调用")
                # 执行所有工具调用并收集结果
                tool_results = []
                clean_response = response

                for call in tool_calls:
                    result = self._execute_tool_call(call['tool_name'], call['parameters'])
                    tool_results.append(result)
                    # 从响应中移除工具调用标记
                    clean_response = clean_response.replace(call['original'], "")

                # 构建包含工具结果的消息
                messages.append({"role": "assistant", "content": clean_response})

                # 添加工具结果
                tool_results_text = "\n\n".join(tool_results)
                messages.append({"role": "user", "content": f"工具执行结果:\n{tool_results_text}\n\n请基于这些结果给出完整的回答。"})

                current_iteration += 1
                continue

            # 没有工具调用，这是最终回答
            final_response = response
            break

        # 如果超过最大迭代次数，获取最后一次回答
        if current_iteration >= max_tool_iterations and not final_response:
            final_response = self.llm.invoke(messages, **kwargs)

        # 保存到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_response, "assistant"))
        print(f"✅ {self.name} 响应完成")

        return final_response

    def _parse_tool_calls(self, text: str) -> list:
        """解析文本中的工具调用"""
        pattern = r'\[TOOL_CALL:([^:]+):([^\]]+)\]'
        matches = re.findall(pattern, text)

        tool_calls = []
        for tool_name, parameters in matches:
            tool_calls.append({
                'tool_name': tool_name.strip(),
                'parameters': parameters.strip(),
                'original': f'[TOOL_CALL:{tool_name}:{parameters}]'
            })

        return tool_calls

    def _execute_tool_call(self, tool_name: str, parameters: str) -> str:
        """执行工具调用"""
        if not self.tool_registry:
            return f"❌ 错误:未配置工具注册表"

        try:
            # 智能参数解析
            if tool_name == 'calculator':
                # 计算器工具直接传入表达式
                result = self.tool_registry.execute_tool(tool_name, parameters)
            else:
                # 其他工具使用智能参数解析
                param_dict = self._parse_tool_parameters(tool_name, parameters)
                tool = self.tool_registry.get_tool(tool_name)
                if not tool:
                    return f"❌ 错误:未找到工具 '{tool_name}'"
                result = tool.run(param_dict)

            return f"🔧 工具 {tool_name} 执行结果:\n{result}"

        except Exception as e:
            return f"❌ 工具调用失败:{str(e)}"

    def _parse_tool_parameters(self, tool_name: str, parameters: str) -> dict:
        """智能解析工具参数"""
        param_dict = {}

        if '=' in parameters:
            # 格式: key=value 或 action=search,query=Python
            if ',' in parameters:
                # 多个参数:action=search,query=Python,limit=3
                pairs = parameters.split(',')
                for pair in pairs:
                    if '=' in pair:
                        key, value = pair.split('=', 1)
                        param_dict[key.strip()] = value.strip()
            else:
                # 单个参数:key=value
                key, value = parameters.split('=', 1)
                param_dict[key.strip()] = value.strip()
        else:
            # 直接传入参数，根据工具类型智能推断
            if tool_name == 'search':
                param_dict = {'query': parameters}
            elif tool_name == 'memory':
                param_dict = {'action': 'search', 'query': parameters}
            else:
                param_dict = {'input': parameters}

        return param_dict
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_simple_agent.js（续）
// 无额外依赖, Node.js 18+ 原生支持

class MySimpleAgent extends SimpleAgent {
    // ... 前面的方法

    /** 支持工具调用的运行逻辑 */
    async _runWithTools(messages, inputText, maxToolIterations) {
        let currentIteration = 0;
        let finalResponse = '';

        while (currentIteration < maxToolIterations) {
            // 调用 LLM
            const response = await this.llm.invoke(messages);

            // 检查是否有工具调用
            const toolCalls = this._parseToolCalls(response);

            if (toolCalls.length > 0) {
                console.log(`🔧 检测到 ${toolCalls.length} 个工具调用`);
                const toolResults = [];
                let cleanResponse = response;

                for (const call of toolCalls) {
                    const result = await this._executeToolCall(call.toolName, call.parameters);
                    toolResults.push(result);
                    cleanResponse = cleanResponse.replace(call.original, '');
                }

                // 构建包含工具结果的消息
                messages.push({ role: 'assistant', content: cleanResponse });
                const toolResultsText = toolResults.join('\n\n');
                messages.push({
                    role: 'user',
                    content: `工具执行结果:\n${toolResultsText}\n\n请基于这些结果给出完整的回答。`,
                });

                currentIteration++;
                continue;
            }

            // 没有工具调用，这是最终回答
            finalResponse = response;
            break;
        }

        // 如果超过最大迭代次数，获取最后一次回答
        if (currentIteration >= maxToolIterations && !finalResponse) {
            finalResponse = await this.llm.invoke(messages);
        }

        // 保存到历史记录
        this.addMessage(new Message(inputText, 'user'));
        this.addMessage(new Message(finalResponse, 'assistant'));
        console.log(`✅ ${this.name} 响应完成`);

        return finalResponse;
    }

    /** 解析文本中的工具调用 */
    _parseToolCalls(text) {
        const pattern = /\[TOOL_CALL:([^:]+):([^\]]+)\]/g;
        const toolCalls = [];
        let match;

        while ((match = pattern.exec(text)) !== null) {
            toolCalls.push({
                toolName: match[1].trim(),
                parameters: match[2].trim(),
                original: match[0],
            });
        }

        return toolCalls;
    }

    /** 执行工具调用 */
    async _executeToolCall(toolName, parameters) {
        if (!this.toolRegistry) {
            return '❌ 错误:未配置工具注册表';
        }

        try {
            let result;
            if (toolName === 'calculator') {
                result = await this.toolRegistry.executeTool(toolName, parameters);
            } else {
                const paramDict = this._parseToolParameters(toolName, parameters);
                const tool = this.toolRegistry.getTool(toolName);
                if (!tool) {
                    return `❌ 错误:未找到工具 '${toolName}'`;
                }
                result = await tool.run(paramDict);
            }

            return `🔧 工具 ${toolName} 执行结果:\n${result}`;
        } catch (e) {
            return `❌ 工具调用失败:${e.message}`;
        }
    }

    /** 智能解析工具参数 */
    _parseToolParameters(toolName, parameters) {
        let paramDict = {};

        if (parameters.includes('=')) {
            if (parameters.includes(',')) {
                // 多个参数: action=search,query=Python,limit=3
                for (const pair of parameters.split(',')) {
                    if (pair.includes('=')) {
                        const [key, value] = pair.split('=', 2);
                        paramDict[key.trim()] = value.trim();
                    }
                }
            } else {
                // 单个参数: key=value
                const [key, value] = parameters.split('=', 2);
                paramDict[key.trim()] = value.trim();
            }
        } else {
            // 直接传入参数，根据工具类型智能推断
            if (toolName === 'search') {
                paramDict = { query: parameters };
            } else if (toolName === 'memory') {
                paramDict = { action: 'search', query: parameters };
            } else {
                paramDict = { input: parameters };
            }
        }

        return paramDict;
    }
}
```


</details>

还可以给Agent加上流式响应（类似ChatGPT的"打字机效果"）和一些便利方法：

```python
# 继续在 my_simple_agent.py 中添加
class MySimpleAgent(SimpleAgent):
    # ... 前面的方法

    def stream_run(self, input_text: str, **kwargs) -> Iterator[str]:
        """
        自定义的流式运行方法
        """
        print(f"🌊 {self.name} 开始流式处理: {input_text}")

        messages = []

        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        for msg in self._history:
            messages.append({"role": msg.role, "content": msg.content})

        messages.append({"role": "user", "content": input_text})

        # 流式调用LLM
        full_response = ""
        print("📝 实时响应: ", end="")
        for chunk in self.llm.stream_invoke(messages, **kwargs):
            full_response += chunk
            print(chunk, end="", flush=True)
            yield chunk

        print()  # 换行

        # 保存完整对话到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(full_response, "assistant"))
        print(f"✅ {self.name} 流式响应完成")

    def add_tool(self, tool) -> None:
        """添加工具到Agent（便利方法）"""
        if not self.tool_registry:
            from hello_agents import ToolRegistry
            self.tool_registry = ToolRegistry()
            self.enable_tool_calling = True

        self.tool_registry.register_tool(tool)
        print(f"🔧 工具 '{tool.name}' 已添加")

    def has_tools(self) -> bool:
        """检查是否有可用工具"""
        return self.enable_tool_calling and self.tool_registry is not None
    
    def remove_tool(self, tool_name: str) -> bool:
        """移除工具（便利方法）"""
        if self.tool_registry:
            self.tool_registry.unregister(tool_name)
            return True
        return False
    
    def list_tools(self) -> list:
        """列出所有可用工具"""
        if self.tool_registry:
            return self.tool_registry.list_tools()
        return []
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_simple_agent.js（续）
// 无额外依赖, Node.js 18+ 原生支持

import { Message, ToolRegistry } from 'hello_agents';

class MySimpleAgent extends SimpleAgent {
    // ... 前面的方法

    /** 自定义的流式运行方法 */
    async *streamRun(inputText) {
        console.log(`🌊 ${this.name} 开始流式处理: ${inputText}`);

        const messages = [];

        if (this.systemPrompt) {
            messages.push({ role: 'system', content: this.systemPrompt });
        }

        for (const msg of this._history) {
            messages.push({ role: msg.role, content: msg.content });
        }

        messages.push({ role: 'user', content: inputText });

        // 流式调用 LLM
        let fullResponse = '';
        process.stdout.write('📝 实时响应: ');
        for await (const chunk of this.llm.streamInvoke(messages)) {
            fullResponse += chunk;
            process.stdout.write(chunk);
            yield chunk;
        }

        console.log(); // 换行

        // 保存完整对话到历史记录
        this.addMessage(new Message(inputText, 'user'));
        this.addMessage(new Message(fullResponse, 'assistant'));
        console.log(`✅ ${this.name} 流式响应完成`);
    }

    /** 添加工具到 Agent（便利方法） */
    addTool(tool) {
        if (!this.toolRegistry) {
            this.toolRegistry = new ToolRegistry();
            this.enableToolCalling = true;
        }
        this.toolRegistry.registerTool(tool);
        console.log(`🔧 工具 '${tool.name}' 已添加`);
    }

    /** 检查是否有可用工具 */
    hasTools() {
        return this.enableToolCalling && this.toolRegistry !== null;
    }

    /** 移除工具（便利方法） */
    removeTool(toolName) {
        if (this.toolRegistry) {
            this.toolRegistry.unregister(toolName);
            return true;
        }
        return false;
    }

    /** 列出所有可用工具 */
    listTools() {
        if (this.toolRegistry) {
            return this.toolRegistry.listTools();
        }
        return [];
    }
}
```


</details>

来测试一下这个Agent，创建`test_simple_agent.py`：

```python
# test_simple_agent.py
from dotenv import load_dotenv
from hello_agents import HelloAgentsLLM, ToolRegistry
from hello_agents.tools import CalculatorTool
from my_simple_agent import MySimpleAgent

# 加载环境变量
load_dotenv()

# 创建LLM实例
llm = HelloAgentsLLM()

# 测试1:基础对话Agent（无工具）
print("=== 测试1:基础对话 ===")
basic_agent = MySimpleAgent(
    name="基础助手",
    llm=llm,
    system_prompt="你是一个友好的AI助手，请用简洁明了的方式回答问题。"
)

response1 = basic_agent.run("你好，请介绍一下自己")
print(f"基础对话响应: {response1}\n")

# 测试2:带工具的Agent
print("=== 测试2:工具增强对话 ===")
tool_registry = ToolRegistry()
calculator = CalculatorTool()
tool_registry.register_tool(calculator)

enhanced_agent = MySimpleAgent(
    name="增强助手",
    llm=llm,
    system_prompt="你是一个智能助手，可以使用工具来帮助用户。",
    tool_registry=tool_registry,
    enable_tool_calling=True
)

response2 = enhanced_agent.run("请帮我计算 15 * 8 + 32")
print(f"工具增强响应: {response2}\n")

# 测试3:流式响应
print("=== 测试3:流式响应 ===")
print("流式响应: ", end="")
for chunk in basic_agent.stream_run("请解释什么是人工智能"):
    pass  # 内容已在stream_run中实时打印

# 测试4:动态添加工具
print("\n=== 测试4:动态工具管理 ===")
print(f"添加工具前: {basic_agent.has_tools()}")
basic_agent.add_tool(calculator)
print(f"添加工具后: {basic_agent.has_tools()}")
print(f"可用工具: {basic_agent.list_tools()}")

# 查看对话历史
print(f"\n对话历史: {len(basic_agent.get_history())} 条消息")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// test_simple_agent.js
// 依赖: npm install dotenv
import 'dotenv/config';
import { HelloAgentsLLM, ToolRegistry } from 'hello_agents';
import { CalculatorTool } from 'hello-agents/tools';
import { MySimpleAgent } from './my_simple_agent.js';

// 创建 LLM 实例
const llm = new HelloAgentsLLM();

// 测试1: 基础对话 Agent（无工具）
console.log('=== 测试1:基础对话 ===');
const basicAgent = new MySimpleAgent({
    name: '基础助手',
    llm,
    systemPrompt: '你是一个友好的AI助手，请用简洁明了的方式回答问题。',
});

const response1 = await basicAgent.run('你好，请介绍一下自己');
console.log(`基础对话响应: ${response1}\n`);

// 测试2: 带工具的 Agent
console.log('=== 测试2:工具增强对话 ===');
const toolRegistry = new ToolRegistry();
const calculator = new CalculatorTool();
toolRegistry.registerTool(calculator);

const enhancedAgent = new MySimpleAgent({
    name: '增强助手',
    llm,
    systemPrompt: '你是一个智能助手，可以使用工具来帮助用户。',
    toolRegistry,
    enableToolCalling: true,
});

const response2 = await enhancedAgent.run('请帮我计算 15 * 8 + 32');
console.log(`工具增强响应: ${response2}\n`);

// 测试3: 流式响应
console.log('=== 测试3:流式响应 ===');
process.stdout.write('流式响应: ');
for await (const chunk of basicAgent.streamRun('请解释什么是人工智能')) {
    // 内容已在 streamRun 中实时打印
}

// 测试4: 动态添加工具
console.log('\n=== 测试4:动态工具管理 ===');
console.log(`添加工具前: ${basicAgent.hasTools()}`);
basicAgent.addTool(calculator);
console.log(`添加工具后: ${basicAgent.hasTools()}`);
console.log(`可用工具: ${basicAgent.listTools()}`);

// 查看对话历史
console.log(`\n对话历史: ${basicAgent.getHistory().length} 条消息`);
```


</details>

通过继承Agent基类，我们搭出了一个功能完备的基础对话智能体：能聊天、能调工具、支持流式输出、工具可动态增删。这就是"框架化"的好处——标准模板在手，扩展起来毫不费力。

### 7.4.2 ReActAgent

ReAct范式我们在第四章已经详细讲过——"想一下，做一下，看结果，再想一下"的循环。框架化版本的核心逻辑没变，但代码组织更清晰了，提示词也做了优化，并且跟框架的工具系统无缝集成。

（1）提示词模板的改进

跟第四章相比，新版提示词更强调格式约束："每次只能执行一个步骤"，避免模型一次输出多步导致混乱；同时明确了`Action`的两种使用场景——调用工具或者给出最终答案。

```python
MY_REACT_PROMPT = """你是一个具备推理和行动能力的AI助手。你可以通过思考分析问题，然后调用合适的工具来获取信息，最终给出准确的答案。

## 可用工具
{tools}

## 工作流程
请严格按照以下格式进行回应，每次只能执行一个步骤:

Thought: 分析当前问题，思考需要什么信息或采取什么行动。
Action: 选择一个行动，格式必须是以下之一:
- `{{tool_name}}[{{tool_input}}]` - 调用指定工具
- `Finish[最终答案]` - 当你有足够信息给出最终答案时

## 重要提醒
1. 每次回应必须包含Thought和Action两部分
2. 工具调用的格式必须严格遵循:工具名[参数]
3. 只有当你确信有足够信息回答问题时，才使用Finish
4. 如果工具返回的信息不够，继续使用其他工具或相同工具的不同参数

## 当前任务
**Question:** {question}

## 执行历史
{history}

现在开始你的推理和行动:
"""
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// React 提示词模板（运行时由 ReActAgent.run() 填充占位符）
const MY_REACT_PROMPT = [
    '你是一个具备推理和行动能力的AI助手。你可以通过思考分析问题，然后调用合适的工具来获取信息，最终给出准确的答案。',
    '',
    '## 可用工具',
    '{tools}',
    '',
    '## 工作流程',
    '请严格按照以下格式进行回应，每次只能执行一个步骤:',
    '',
    'Thought: 分析当前问题，思考需要什么信息或采取什么行动。',
    'Action: 选择一个行动，格式必须是以下之一:',
    '- `tool_name[tool_input]` - 调用指定工具',
    '- `Finish[最终答案]` - 当你有足够信息给出最终答案时',
    '',
    '## 重要提醒',
    '1. 每次回应必须包含Thought和Action两部分',
    '2. 工具调用的格式必须严格遵循:工具名[参数]',
    '3. 只有当你确信有足够信息回答问题时，才使用Finish',
    '4. 如果工具返回的信息不够，继续使用其他工具或相同工具的不同参数',
    '',
    '## 当前任务',
    '**Question:** {question}',
    '',
    '## 执行历史',
    '{history}',
    '',
    '现在开始你的推理和行动:',
].join('\n');
```


</details>

（2）重写ReActAgent的完整实现

创建`my_react_agent.py`：

```python
# my_react_agent.py
import re
from typing import Optional, List, Tuple
from hello_agents import ReActAgent, HelloAgentsLLM, Config, Message, ToolRegistry

class MyReActAgent(ReActAgent):
    """
    重写的ReAct Agent - 推理与行动结合的智能体
    """

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        tool_registry: ToolRegistry,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_steps: int = 5,
        custom_prompt: Optional[str] = None
    ):
        super().__init__(name, llm, system_prompt, config)
        self.tool_registry = tool_registry
        self.max_steps = max_steps
        self.current_history: List[str] = []
        self.prompt_template = custom_prompt if custom_prompt else MY_REACT_PROMPT
        print(f"✅ {name} 初始化完成，最大步数: {max_steps}")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_react_agent.js
// 无额外依赖, Node.js 18+ 原生支持
import { ReActAgent, HelloAgentsLLM, Config, Message, ToolRegistry } from 'hello_agents';
import { MY_REACT_PROMPT } from './react_prompt.js'; // 上文定义的提示词模板

class MyReActAgent extends ReActAgent {
    /**
     * 重写的 ReAct Agent - 推理与行动结合的智能体
     */
    constructor({ name, llm, toolRegistry, systemPrompt = null, config = null, maxSteps = 5, customPrompt = null }) {
        super(name, llm, systemPrompt, config);
        this.toolRegistry = toolRegistry;
        this.maxSteps = maxSteps;
        this.currentHistory = [];
        this.promptTemplate = customPrompt || MY_REACT_PROMPT;
        console.log(`✅ ${name} 初始化完成，最大步数: ${maxSteps}`);
    }
}
```


</details>

这些参数一眼就能看懂，挑几个关键的说一下：

- `name`：Agent的名字，方便日志里区分不同的Agent
- `llm`：大模型客户端实例
- `tool_registry`：工具注册表，管理Agent能用的所有工具
- `system_prompt`：系统提示词，设定Agent的"人设"
- `config`：框架级配置
- `max_steps`：<strong>最大执行步数</strong>——防止Agent陷入"想个没完"的死循环
- `custom_prompt`：自定义提示词模板，不传就用默认的

框架化的ReActAgent把执行流程拆成了清晰的五步：

```python
def run(self, input_text: str, **kwargs) -> str:
    """运行ReAct Agent"""
    self.current_history = []
    current_step = 0

    print(f"\n🤖 {self.name} 开始处理问题: {input_text}")

    while current_step < self.max_steps:
        current_step += 1
        print(f"\n--- 第 {current_step} 步 ---")

        # 1. 构建提示词
        tools_desc = self.tool_registry.get_tools_description()
        history_str = "\n".join(self.current_history)
        prompt = self.prompt_template.format(
            tools=tools_desc,
            question=input_text,
            history=history_str
        )

        # 2. 调用LLM
        messages = [{"role": "user", "content": prompt}]
        response_text = self.llm.invoke(messages, **kwargs)

        # 3. 解析输出
        thought, action = self._parse_output(response_text)

        # 4. 检查完成条件
        if action and action.startswith("Finish"):
            final_answer = self._parse_action_input(action)
            self.add_message(Message(input_text, "user"))
            self.add_message(Message(final_answer, "assistant"))
            return final_answer

        # 5. 执行工具调用
        if action:
            tool_name, tool_input = self._parse_action(action)
            observation = self.tool_registry.execute_tool(tool_name, tool_input)
            self.current_history.append(f"Action: {action}")
            self.current_history.append(f"Observation: {observation}")

    # 达到最大步数
    final_answer = "抱歉，我无法在限定步数内完成这个任务。"
    self.add_message(Message(input_text, "user"))
    self.add_message(Message(final_answer, "assistant"))
    return final_answer
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_react_agent.js（续）
// 无额外依赖, Node.js 18+ 原生支持

import { Message } from 'hello_agents';

class MyReActAgent extends ReActAgent {
    // ... 前面的 constructor 方法

    /** 运行 ReAct Agent */
    async run(inputText) {
        this.currentHistory = [];
        let currentStep = 0;

        console.log(`\n🤖 ${this.name} 开始处理问题: ${inputText}`);

        while (currentStep < this.maxSteps) {
            currentStep++;
            console.log(`\n--- 第 ${currentStep} 步 ---`);

            // 1. 构建提示词
            const toolsDesc = this.toolRegistry.getToolsDescription();
            const historyStr = this.currentHistory.join('\n');
            const prompt = this.promptTemplate
                .replace('{tools}', toolsDesc)
                .replace('{question}', inputText)
                .replace('{history}', historyStr);

            // 2. 调用 LLM
            const messages = [{ role: 'user', content: prompt }];
            const responseText = await this.llm.invoke(messages);

            // 3. 解析输出
            const [thought, action] = this._parseOutput(responseText);

            // 4. 检查完成条件
            if (action && action.startsWith('Finish')) {
                const finalAnswer = this._parseActionInput(action);
                this.addMessage(new Message(inputText, 'user'));
                this.addMessage(new Message(finalAnswer, 'assistant'));
                return finalAnswer;
            }

            // 5. 执行工具调用
            if (action) {
                const [toolName, toolInput] = this._parseAction(action);
                const observation = await this.toolRegistry.executeTool(toolName, toolInput);
                this.currentHistory.push(`Action: ${action}`);
                this.currentHistory.push(`Observation: ${observation}`);
            }
        }

        // 达到最大步数
        const finalAnswer = '抱歉，我无法在限定步数内完成这个任务。';
        this.addMessage(new Message(inputText, 'user'));
        this.addMessage(new Message(finalAnswer, 'assistant'));
        return finalAnswer;
    }
}
```


</details>

重构后的ReActAgent，核心改进在于两点：一是利用了统一的`ToolRegistry`接口来执行工具调用，不再需要自己手写工具分发逻辑；二是提示词模板变成了可配置的，格式更严谨，"思考-行动"循环的稳定性大大提升。由于测试需要调用工具，统一放在文末提供测试代码。

### 7.4.3 ReflectionAgent

ReflectionAgent的核心机制是"写一遍、审一遍、改一遍"——就像写作文时的"初稿-批改-修改"过程。第四章的版本是专门针对代码生成的，这里升级为通用设计，不管是写文章、做分析还是创作，都能用。你还可以通过`custom_prompts`参数注入自己的提示词模板，让它变成"代码审查专家""文案优化师"等任何角色。

下面给出默认的三阶段提示词模板：

```python
DEFAULT_PROMPTS = {
    "initial": """
请根据以下要求完成任务:

任务: {task}

请提供一个完整、准确的回答。
""",
    "reflect": """
请仔细审查以下回答，并找出可能的问题或改进空间:

# 原始任务:
{task}

# 当前回答:
{content}

请分析这个回答的质量，指出不足之处，并提出具体的改进建议。
如果回答已经很好，请回答"无需改进"。
""",
    "refine": """
请根据反馈意见改进你的回答:

# 原始任务:
{task}

# 上一轮回答:
{last_attempt}

# 反馈意见:
{feedback}

请提供一个改进后的回答。
"""
}
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// ReflectionAgent 默认提示词模板（运行时用 .replace() 填充占位符）
const DEFAULT_PROMPTS = {
    initial:
        '请根据以下要求完成任务:\n\n' +
        '任务: {task}\n\n' +
        '请提供一个完整、准确的回答。\n',
    reflect:
        '请仔细审查以下回答，并找出可能的问题或改进空间:\n\n' +
        '# 原始任务:\n' +
        '{task}\n\n' +
        '# 当前回答:\n' +
        '{content}\n\n' +
        '请分析这个回答的质量，指出不足之处，并提出具体的改进建议。\n' +
        '如果回答已经很好，请回答"无需改进"。\n',
    refine:
        '请根据反馈意见改进你的回答:\n\n' +
        '# 原始任务:\n' +
        '{task}\n\n' +
        '# 上一轮回答:\n' +
        '{last_attempt}\n\n' +
        '# 反馈意见:\n' +
        '{feedback}\n\n' +
        '请提供一个改进后的回答。\n',
};
```


</details>

你可以试着参考第四章的代码和上面ReAct的实现，自己搭一个`MyReflectionAgent`。下面的测试代码帮你验证想法：

```python
# test_reflection_agent.py
from dotenv import load_dotenv
from hello_agents import HelloAgentsLLM
from my_reflection_agent import MyReflectionAgent

load_dotenv()
llm = HelloAgentsLLM()

# 使用默认通用提示词
general_agent = MyReflectionAgent(name="我的反思助手", llm=llm)

# 使用自定义代码生成提示词（类似第四章）
code_prompts = {
    "initial": "你是Python专家，请编写函数:{task}",
    "reflect": "请审查代码的算法效率:\n任务:{task}\n代码:{content}",
    "refine": "请根据反馈优化代码:\n任务:{task}\n反馈:{feedback}"
}
code_agent = MyReflectionAgent(
    name="我的代码生成助手",
    llm=llm,
    custom_prompts=code_prompts
)

# 测试使用
result = general_agent.run("写一篇关于人工智能发展历程的简短文章")
print(f"最终结果: {result}")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// test_reflection_agent.js
// 依赖: npm install dotenv
import 'dotenv/config';
import { HelloAgentsLLM } from 'hello_agents';
import { MyReflectionAgent } from './my_reflection_agent.js';

const llm = new HelloAgentsLLM();

// 使用默认通用提示词
const generalAgent = new MyReflectionAgent({ name: '我的反思助手', llm });

// 使用自定义代码生成提示词（类似第四章）
const codePrompts = {
    initial: '你是Python专家，请编写函数:{task}',
    reflect: '请审查代码的算法效率:\n任务:{task}\n代码:{content}',
    refine: '请根据反馈优化代码:\n任务:{task}\n反馈:{feedback}',
};
const codeAgent = new MyReflectionAgent({
    name: '我的代码生成助手',
    llm,
    customPrompts: codePrompts,
});

// 测试使用
const result = await generalAgent.run('写一篇关于人工智能发展历程的简短文章');
console.log(`最终结果: ${result}`);
```


</details>

### 7.4.4 PlanAndSolveAgent

PlanAndSolve的思路很直觉：遇到复杂问题，先列个计划，再一步一步执行。就像装修房子——先画设计图，再拆墙、再刷漆、再装家具，不能乱来。

跟第四章不同的是，框架化版本<strong>强制要求Planner用Python列表格式输出计划</strong>，而不是自由文本。这有什么好处？程序可以直接解析执行，不会因为模型输出格式千奇百怪而崩溃。同时还有完整的异常处理机制兜底。

框架化的提示词模板如下：

````bash
# 默认规划器提示词模板
DEFAULT_PLANNER_PROMPT = """
你是一个顶级的AI规划专家。你的任务是将用户提出的复杂问题分解成一个由多个简单步骤组成的行动计划。
请确保计划中的每个步骤都是一个独立的、可执行的子任务，并且严格按照逻辑顺序排列。
你的输出必须是一个Python列表，其中每个元素都是一个描述子任务的字符串。

问题: {question}

请严格按照以下格式输出你的计划:
```python
["步骤1", "步骤2", "步骤3", ...]
```
"""

# 默认执行器提示词模板
DEFAULT_EXECUTOR_PROMPT = """
你是一位顶级的AI执行专家。你的任务是严格按照给定的计划，一步步地解决问题。
你将收到原始问题、完整的计划、以及到目前为止已经完成的步骤和结果。
请你专注于解决"当前步骤"，并仅输出该步骤的最终答案，不要输出任何额外的解释或对话。

# 原始问题:
{question}

# 完整计划:
{plan}

# 历史步骤与结果:
{history}

# 当前步骤:
{current_step}

请仅输出针对"当前步骤"的回答:
"""
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// PlanAndSolve 提示词模板（运行时用 .replace() 填充占位符）
const DEFAULT_PLANNER_PROMPT =
    '你是一个顶级的AI规划专家。你的任务是将用户提出的复杂问题分解成一个由多个简单步骤组成的行动计划。\n' +
    '请确保计划中的每个步骤都是一个独立的、可执行的子任务，并且严格按照逻辑顺序排列。\n' +
    '你的输出必须是一个JSON数组，其中每个元素都是一个描述子任务的字符串。\n\n' +
    '问题: {question}\n\n' +
    '请严格按照以下格式输出你的计划:\n' +
    '["步骤1", "步骤2", "步骤3", ...]\n';

const DEFAULT_EXECUTOR_PROMPT =
    '你是一位顶级的AI执行专家。你的任务是严格按照给定的计划，一步步地解决问题。\n' +
    '你将收到原始问题、完整的计划、以及到目前为止已经完成的步骤和结果。\n' +
    '请你专注于解决"当前步骤"，并仅输出该步骤的最终答案，不要输出任何额外的解释或对话。\n\n' +
    '# 原始问题:\n{question}\n\n' +
    '# 完整计划:\n{plan}\n\n' +
    '# 历史步骤与结果:\n{history}\n\n' +
    '# 当前步骤:\n{current_step}\n\n' +
    '请仅输出针对"当前步骤"的回答:\n';

请仅输出针对"当前步骤"的回答:
`;
```


</details>

下面给出综合测试文件`test_plan_solve_agent.py`，你可以根据提示自行实现：

```python
# test_plan_solve_agent.py
from dotenv import load_dotenv
from hello_agents.core.llm import HelloAgentsLLM
from my_plan_solve_agent import MyPlanAndSolveAgent

# 加载环境变量
load_dotenv()

# 创建LLM实例
llm = HelloAgentsLLM()

# 创建自定义PlanAndSolveAgent
agent = MyPlanAndSolveAgent(
    name="我的规划执行助手",
    llm=llm
)

# 测试复杂问题
question = "一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？"

result = agent.run(question)
print(f"\n最终结果: {result}")

# 查看对话历史
print(f"对话历史: {len(agent.get_history())} 条消息")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// test_plan_solve_agent.js
// 依赖: npm install dotenv
import 'dotenv/config';
import { HelloAgentsLLM } from 'hello_agents';
import { MyPlanAndSolveAgent } from './my_plan_solve_agent.js';

// 创建 LLM 实例
const llm = new HelloAgentsLLM();

// 创建自定义 PlanAndSolveAgent
const agent = new MyPlanAndSolveAgent({
    name: '我的规划执行助手',
    llm,
});

// 测试复杂问题
const question = '一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？';

const result = await agent.run(question);
console.log(`\n最终结果: ${result}`);

// 查看对话历史
console.log(`对话历史: ${agent.getHistory().length} 条消息`);
```


</details>

你还可以尝试设计`custom_prompt`参数来载入自定义提示词。比如下面是一个"数学专用版"的提示词：

```python
# 创建专门用于数学问题的自定义提示词
math_prompts = {
    "planner": """
你是数学问题规划专家。请将数学问题分解为计算步骤:

问题: {question}

输出格式:
python
["计算步骤1", "计算步骤2", "求总和"]

""",
    "executor": """
你是数学计算专家。请计算当前步骤:

问题: {question}
计划: {plan}
历史: {history}
当前步骤: {current_step}

请只输出数值结果:
"""
}

# 使用自定义提示词创建数学专用Agent
math_agent = MyPlanAndSolveAgent(
    name="数学计算助手",
    llm=llm,
    custom_prompts=math_prompts
)

# 测试数学问题
math_result = math_agent.run(question)
print(f"数学专用Agent结果: {math_result}")
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 创建专门用于数学问题的自定义提示词
const mathPrompts = {
    planner: `
你是数学问题规划专家。请将数学问题分解为计算步骤:

问题: {question}

输出格式:
["计算步骤1", "计算步骤2", "求总和"]
`,
    executor: `
你是数学计算专家。请计算当前步骤:

问题: {question}
计划: {plan}
历史: {history}
当前步骤: {current_step}

请只输出数值结果:
`,
};

// 使用自定义提示词创建数学专用 Agent
const mathAgent = new MyPlanAndSolveAgent({
    name: '数学计算助手',
    llm,
    customPrompts: mathPrompts,
});

// 测试数学问题
const mathResult = await mathAgent.run(question);
console.log(`数学专用Agent结果: ${mathResult}`);
```


</details>

如表7.2所示，经过框架化重构，第四章的三种Agent范式都"穿上了统一的制服"——共享相同的基础架构，同时保留各自的特色。

<div align="center">
  <p>表 7.2 Agent不同章节实现对比</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/7-figures/table-02.png" alt="" width="90%"/>
</div>

### 7.4.5 FunctionCallAgent

前面几种Agent范式都是通过"提示词约束"来实现工具调用的——说白了就是靠"跟模型说好规矩"。FunctionCallAgent则走了一条更"硬核"的路：<strong>直接调用OpenAI原生的函数调用机制</strong>。

你可以把这理解为两种路线的区别：提示词约束就像用"请""谢谢"来礼貌地请求模型配合，而Function Call就像给模型装了一个"标准接口"，模型必须按照规定的JSON格式返回工具调用参数。后者显然更稳定、更鲁棒。

FunctionCallAgent支持以下核心能力：

- `_build_tool_schemas`：把工具的描述自动转成OpenAI要求的function calling schema
- `_extract_message_content`：从OpenAI响应中提取文本内容
- `_parse_function_call_arguments`：解析模型返回的JSON格式参数
- `_convert_parameter_types`：自动转换参数类型
```python
def _invoke_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: Union[str, dict], **kwargs):
        """调用底层OpenAI客户端执行函数调用"""
        client = getattr(self.llm, "_client", None)
        if client is None:
            raise RuntimeError("HelloAgentsLLM 未正确初始化客户端，无法执行函数调用。")

        client_kwargs = dict(kwargs)
        client_kwargs.setdefault("temperature", self.llm.temperature)
        if self.llm.max_tokens is not None:
            client_kwargs.setdefault("max_tokens", self.llm.max_tokens)

        return client.chat.completions.create(
            model=self.llm.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            **client_kwargs,
        )

#内部逻辑是对Openai 原生的functioncall作再封装
#OpenAI 原生functioncall示例
from openai import OpenAI
client = OpenAI()

tools = [
  {
    "type": "function",
    "function": {
      "name": "get_current_weather",
      "description": "Get the current weather in a given location",
      "parameters": {
        "type": "object",
        "properties": {
          "location": {
            "type": "string",
            "description": "The city and state, e.g. San Francisco, CA",
          },
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["location"],
      },
    }
  }
]
messages = [{"role": "user", "content": "What's the weather like in Boston today?"}]
completion = client.chat.completions.create(
  model="gpt-5",
  messages=messages,
  tools=tools,
  tool_choice="auto"
)

print(completion)
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// FunctionCallAgent 内部逻辑 - 封装 OpenAI 原生 function calling
// 依赖: npm install openai
import OpenAI from 'openai';

class FunctionCallAgent extends Agent {
    // ... constructor 省略

    /** 调用底层 OpenAI 客户端执行函数调用 */
    async _invokeWithTools(messages, tools, toolChoice, kwargs = {}) {
        const client = this.llm?._client;
        if (!client) {
            throw new Error('HelloAgentsLLM 未正确初始化客户端，无法执行函数调用。');
        }

        const clientKwargs = { ...kwargs };
        clientKwargs.temperature = clientKwargs.temperature ?? this.llm.temperature;
        if (this.llm.maxTokens != null) {
            clientKwargs.max_tokens = clientKwargs.max_tokens ?? this.llm.maxTokens;
        }

        return client.chat.completions.create({
            model: this.llm.model,
            messages,
            tools,
            tool_choice: toolChoice,
            ...clientKwargs,
        });
    }
}

// OpenAI 原生 function call 示例
const client = new OpenAI();

const tools = [
    {
        type: 'function',
        function: {
            name: 'get_current_weather',
            description: 'Get the current weather in a given location',
            parameters: {
                type: 'object',
                properties: {
                    location: {
                        type: 'string',
                        description: 'The city and state, e.g. San Francisco, CA',
                    },
                    unit: { type: 'string', enum: ['celsius', 'fahrenheit'] },
                },
                required: ['location'],
            },
        },
    },
];

const messages = [{ role: 'user', content: "What's the weather like in Boston today?" }];
const completion = await client.chat.completions.create({
    model: 'gpt-5',
    messages,
    tools,
    tool_choice: 'auto',
});

console.log(completion);
```


</details>

## 7.5 工具系统

前面搭好了Agent的"身体"，现在要给它装"手和脚"——工具系统。本节从基础工具类开始，逐步深入到自定义工具开发，最后讲多源搜索和高级特性。三个核心目标：

1. <strong>统一的工具抽象与管理</strong>：建立标准化的Tool基类和ToolRegistry注册机制，所有工具"一个样"
2. <strong>实战驱动的工具开发</strong>：用数学计算工具做案例，手把手教你开发一个完整工具
3. <strong>高级整合与优化策略</strong>：通过多源搜索工具，展示如何整合多个外部服务、实现智能后端选择和容错处理

### 7.5.1 工具基类与注册机制设计

建工具系统，就像建一家公司——先要有"员工档案模板"（Tool基类），再有"人事部"（ToolRegistry注册表），然后才好招人（注册工具）。

（1）Tool基类——工具的"标准档案模板"

Tool基类定义了所有工具必须遵守的规范。不管是什么工具，都必须提供名字、描述，以及一个`run`方法来执行任务：

````python
class Tool(ABC):
    """工具基类"""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    def run(self, parameters: Dict[str, Any]) -> str:
        """执行工具"""
        pass

    @abstractmethod
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        pass
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 工具基类
class Tool {
    constructor(name, description) {
        this.name = name;
        this.description = description;
    }

    // 子类必须实现此方法
    run(parameters) {
        throw new Error('Not implemented: run() must be implemented by subclass');
    }

    // 子类必须实现此方法
    getParameters() {
        throw new Error('Not implemented: getParameters() must be implemented by subclass');
    }
}
```


</details>


为什么所有工具都要统一接口？想想USB接口——不管是键盘、鼠标还是U盘，插上去就能用。统一的`run`方法接口让Agent不需要关心工具的内部实现，只管调用就行。`get_parameters`方法让工具能"自报家门"：我需要什么参数、哪个是必填的、有没有默认值——这些信息可以自动生成文档，也可以做参数校验。

（2）ToolParameter——给参数"建档"

为了让工具能精确描述自己的参数需求，我们设计了ToolParameter类。就像填表时每个字段都有"字段名""类型""是否必填"一样：

````python
class ToolParameter(BaseModel):
    """工具参数定义"""
    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 工具参数定义
class ToolParameter {
    /**
     * @param {string} name - 参数名
     * @param {string} type - 参数类型 (如 'string', 'number', 'boolean', 'array')
     * @param {string} description - 参数描述
     * @param {boolean} [required=true] - 是否必填
     * @param {*} [defaultValue=null] - 默认值
     */
    constructor(name, type, description, required = true, defaultValue = null) {
        this.name = name;
        this.type = type;
        this.description = description;
        this.required = required;
        this.default = defaultValue;
    }
}
```


</details>


有了这个参数定义，工具就能支持类型检查、默认值设置和文档自动生成。

（3）ToolRegistry——工具的"人事部"

ToolRegistry是工具系统的管理中枢，负责工具的"入职"（注册）、"查找"（发现）和"调度"（执行）。本节主要用到以下功能：

````python
class ToolRegistry:
    """HelloAgents工具注册表"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._functions: dict[str, dict[str, Any]] = {}

    def register_tool(self, tool: Tool):
        """注册Tool对象"""
        if tool.name in self._tools:
            print(f"⚠️ 警告:工具 '{tool.name}' 已存在，将被覆盖。")
        self._tools[tool.name] = tool
        print(f"✅ 工具 '{tool.name}' 已注册。")
        
    def register_function(self, name: str, description: str, func: Callable[[str], str]):
        """
        直接注册函数作为工具（简便方式）

        Args:
            name: 工具名称
            description: 工具描述
            func: 工具函数，接受字符串参数，返回字符串结果
        """
        if name in self._functions:
            print(f"⚠️ 警告:工具 '{name}' 已存在，将被覆盖。")

        self._functions[name] = {
            "description": description,
            "func": func
        }
        print(f"✅ 工具 '{name}' 已注册。")
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// HelloAgents工具注册表
class ToolRegistry {
    constructor() {
        this._tools = {};
        this._functions = {};
    }

    /** 注册Tool对象 */
    registerTool(tool) {
        if (tool.name in this._tools) {
            console.log(`⚠️ 警告:工具 '${tool.name}' 已存在，将被覆盖。`);
        }
        this._tools[tool.name] = tool;
        console.log(`✅ 工具 '${tool.name}' 已注册。`);
    }

    /**
     * 直接注册函数作为工具（简便方式）
     * @param {string} name - 工具名称
     * @param {string} description - 工具描述
     * @param {Function} func - 工具函数, 接受字符串参数, 返回字符串结果
     */
    registerFunction(name, description, func) {
        if (name in this._functions) {
            console.log(`⚠️ 警告:工具 '${name}' 已存在，将被覆盖。`);
        }
        this._functions[name] = { description, func };
        console.log(`✅ 工具 '${name}' 已注册。`);
    }
}
```


</details>


ToolRegistry支持两种"入职方式"：

1. <strong>Tool对象注册</strong>：适合复杂工具，有完整的参数定义和验证，就像正式员工签合同
2. <strong>函数直接注册</strong>：适合简单工具，快速集成现有函数，就像临时工直接上岗

（4）工具发现与管理

注册表还提供了"花名册"功能——生成工具描述字符串，直接塞进Agent的提示词里，让Agent知道自己有哪些工具可以用：

````python
def get_tools_description(self) -> str:
    """获取所有可用工具的格式化描述字符串"""
    descriptions = []

    # Tool对象描述
    for tool in self._tools.values():
        descriptions.append(f"- {tool.name}: {tool.description}")

    # 函数工具描述
    for name, info in self._functions.items():
        descriptions.append(f"- {name}: {info['description']}")

    joined = "\n".join(descriptions)
    return joined if descriptions else "暂无可用工具"
````
此外，每个工具还提供了一个`to_openai_schema()`方法，可以把工具的参数定义转成OpenAI原生function calling要求的JSON格式。这个功能是FunctionCallAgent的基础：

<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// getToolsDescription - 获取所有可用工具的格式化描述字符串
// 无额外依赖, Node.js 18+ 原生支持

// 在 ToolRegistry 类中添加此方法:
// getToolsDescription() {
//     const descriptions = [];
//     // Tool 对象描述
//     for (const tool of Object.values(this._tools)) {
//         descriptions.push(`- ${tool.name}: ${tool.description}`);
//     }
//     // 函数工具描述
//     for (const [name, info] of Object.entries(this._functions)) {
//         descriptions.push(`- ${name}: ${info.description}`);
//     }
//     return descriptions.length > 0 ? descriptions.join('\n') : '暂无可用工具';
// }
```

</details>

````python
def to_openai_schema(self) -> Dict[str, Any]:
        """转换为 OpenAI function calling schema 格式

        用于 FunctionCallAgent，使工具能够被 OpenAI 原生 function calling 使用

        Returns:
            符合 OpenAI function calling 标准的 schema
        """
        parameters = self.get_parameters()

        # 构建 properties
        properties = {}
        required = []

        for param in parameters:
            # 基础属性定义
            prop = {
                "type": param.type,
                "description": param.description
            }

            # 如果有默认值，添加到描述中（OpenAI schema 不支持 default 字段）
            if param.default is not None:
                prop["description"] = f"{param.description} (默认: {param.default})"

            # 如果是数组类型，添加 items 定义
            if param.type == "array":
                prop["items"] = {"type": "string"}  # 默认字符串数组

            properties[param.name] = prop

            # 收集必需参数
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }
````
生成的schema可以直接交给OpenAI SDK使用，完全兼容原生的函数调用机制。


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// toOpenaiSchema - 转换为 OpenAI function calling schema 格式
// 无额外依赖, Node.js 18+ 原生支持

// 在 Tool 基类中添加此方法:
// toOpenaiSchema() {
//     const parameters = this.getParameters();
//     const properties = {};
//     const required = [];
//
//     for (const param of parameters) {
//         const prop = {
//             type: param.type,
//             description: param.description,
//         };
//
//         // 如果有默认值，添加到描述中（OpenAI schema 不支持 default 字段）
//         if (param.default != null) {
//             prop.description = `${param.description} (默认: ${param.default})`;
//         }
//
//         // 如果是数组类型，添加 items 定义
//         if (param.type === 'array') {
//             prop.items = { type: 'string' }; // 默认字符串数组
//         }
//
//         properties[param.name] = prop;
//
//         // 收集必需参数
//         if (param.required) {
//             required.push(param.name);
//         }
//     }
//
//     return {
//         type: 'function',
//         function: {
//             name: this.name,
//             description: this.description,
//             parameters: {
//                 type: 'object',
//                 properties,
//                 required,
//             },
//         },
//     };
// }
```


</details>

### 7.5.2 自定义工具开发

基础设施搭好了，现在来看看怎么动手做一个工具。我们用"数学计算器"做案例——这个例子够简单，但涵盖了工具开发的完整流程。

最直接的方式是用ToolRegistry的函数注册功能：写一个函数，注册一下，就能被Agent调用。

在项目目录里创建`my_calculator_tool.py`：

```python
# my_calculator_tool.py
import ast
import operator
import math
from hello_agents import ToolRegistry

def my_calculate(expression: str) -> str:
    """简单的数学计算函数"""
    if not expression.strip():
        return "计算表达式不能为空"

    # 支持的基本运算
    operators = {
        ast.Add: operator.add,      # +
        ast.Sub: operator.sub,      # -
        ast.Mult: operator.mul,     # *
        ast.Div: operator.truediv,  # /
    }

    # 支持的基本函数
    functions = {
        'sqrt': math.sqrt,
        'pi': math.pi,
    }

    try:
        node = ast.parse(expression, mode='eval')
        result = _eval_node(node.body, operators, functions)
        return str(result)
    except:
        return "计算失败，请检查表达式格式"

def _eval_node(node, operators, functions):
    """简化的表达式求值"""
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        left = _eval_node(node.left, operators, functions)
        right = _eval_node(node.right, operators, functions)
        op = operators.get(type(node.op))
        return op(left, right)
    elif isinstance(node, ast.Call):
        func_name = node.func.id
        if func_name in functions:
            args = [_eval_node(arg, operators, functions) for arg in node.args]
            return functions[func_name](*args)
    elif isinstance(node, ast.Name):
        if node.id in functions:
            return functions[node.id]

def create_calculator_registry():
    """创建包含计算器的工具注册表"""
    registry = ToolRegistry()

    # 注册计算器函数
    registry.register_function(
        name="my_calculator",
        description="简单的数学计算工具，支持基本运算(+,-,*,/)和sqrt函数",
        func=my_calculate
    )

    return registry
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_calculator_tool.js
// 依赖: npm install mathjs
// 说明: Python 版使用 ast.parse 进行安全的表达式求值，Node.js 版使用 mathjs 库实现相同功能
import { evaluate } from 'mathjs';

function myCalculate(expression) {
    /** 简单的数学计算函数 */
    if (!expression.trim()) {
        return '计算表达式不能为空';
    }

    try {
        const result = evaluate(expression);
        return String(result);
    } catch {
        return '计算失败，请检查表达式格式';
    }
}

function createCalculatorRegistry() {
    /** 创建包含计算器的工具注册表 */
    const registry = new ToolRegistry();

    // 注册计算器函数
    registry.registerFunction(
        'my_calculator',
        '简单的数学计算工具，支持基本运算(+,-,*,/)、sqrt及更多数学函数',
        myCalculate
    );

    return registry;
}

export { myCalculate, createCalculatorRegistry };
```


</details>

这个计算器不光能做四则运算，还支持`sqrt`等常用数学函数。你可以在此基础上继续扩展，比如加上三角函数、对数运算等。下面是测试文件`test_my_calculator.py`：

```python
# test_my_calculator.py
from dotenv import load_dotenv
from my_calculator_tool import create_calculator_registry

# 加载环境变量
load_dotenv()

def test_calculator_tool():
    """测试自定义计算器工具"""

    # 创建包含计算器的注册表
    registry = create_calculator_registry()

    print("🧪 测试自定义计算器工具\n")

    # 简单测试用例
    test_cases = [
        "2 + 3",           # 基本加法
        "10 - 4",          # 基本减法
        "5 * 6",           # 基本乘法
        "15 / 3",          # 基本除法
        "sqrt(16)",        # 平方根
    ]

    for i, expression in enumerate(test_cases, 1):
        print(f"测试 {i}: {expression}")
        result = registry.execute_tool("my_calculator", expression)
        print(f"结果: {result}\n")

def test_with_simple_agent():
    """测试与SimpleAgent的集成"""
    from hello_agents import HelloAgentsLLM

    # 创建LLM客户端
    llm = HelloAgentsLLM()

    # 创建包含计算器的注册表
    registry = create_calculator_registry()

    print("🤖 与SimpleAgent集成测试:")

    # 模拟SimpleAgent使用工具的场景
    user_question = "请帮我计算 sqrt(16) + 2 * 3"

    print(f"用户问题: {user_question}")

    # 使用工具计算
    calc_result = registry.execute_tool("my_calculator", "sqrt(16) + 2 * 3")
    print(f"计算结果: {calc_result}")

    # 构建最终回答
    final_messages = [
        {"role": "user", "content": f"计算结果是 {calc_result}，请用自然语言回答用户的问题:{user_question}"}
    ]

    print("\n🎯 SimpleAgent的回答:")
    response = llm.think(final_messages)
    for chunk in response:
        print(chunk, end="", flush=True)
    print("\n")

if __name__ == "__main__":
    test_calculator_tool()
    test_with_simple_agent()
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// test_my_calculator.js
// 依赖: npm install dotenv mathjs
import 'dotenv/config';
import { createCalculatorRegistry } from './my_calculator_tool.js';

function testCalculatorTool() {
    /** 测试自定义计算器工具 */
    const registry = createCalculatorRegistry();

    console.log('🧪 测试自定义计算器工具\n');

    const testCases = [
        '2 + 3',      // 基本加法
        '10 - 4',     // 基本减法
        '5 * 6',      // 基本乘法
        '15 / 3',     // 基本除法
        'sqrt(16)',   // 平方根
    ];

    for (let i = 0; i < testCases.length; i++) {
        const expression = testCases[i];
        console.log(`测试 ${i + 1}: ${expression}`);
        const result = registry.executeTool('my_calculator', expression);
        console.log(`结果: ${result}\n`);
    }
}

async function testWithSimpleAgent() {
    /** 测试与 SimpleAgent 的集成 */
    const { HelloAgentsLLM } = await import('hello_agents');
    const llm = new HelloAgentsLLM();
    const registry = createCalculatorRegistry();

    console.log('🤖 与SimpleAgent集成测试:');

    const userQuestion = '请帮我计算 sqrt(16) + 2 * 3';
    console.log(`用户问题: ${userQuestion}`);

    const calcResult = registry.executeTool('my_calculator', 'sqrt(16) + 2 * 3');
    console.log(`计算结果: ${calcResult}`);

    const finalMessages = [
        { role: 'user', content: `计算结果是 ${calcResult}，请用自然语言回答用户的问题:${userQuestion}` },
    ];

    console.log('\n🎯 SimpleAgent的回答:');
    const response = await llm.think(finalMessages);
    for await (const chunk of response) {
        process.stdout.write(chunk);
    }
    console.log('\n');
}

// 运行测试
testCalculatorTool();
await testWithSimpleAgent();
```


</details>

通过这个计算器工具，我们走通了完整的工具开发流程：写一个计算函数 → 通过ToolRegistry注册 → 配合Agent使用。图7.1展示了SimpleAgent使用工具的完整工作流：

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/Hello-Agents/main/docs/images/7-figures/01.png" alt="" width="90%"/>
  <p>图 7.1 基于Helloagents的SimpleAgent运行工作流</p>
</div>

### 7.5.3 多源搜索工具

现实中的搜索场景，往往不能只靠一个搜索引擎。就像你查东西时，百度搜不到就换Google，Google搜不到就去知乎——这叫"多源搜索"。本节就来做一个整合了Tavily和SerpApi两个搜索源的智能搜索工具。第一章用过Tavily，第四章用过SerpApi，这次把它们合到一起。

先装好依赖（如果之前没装的话）：

```bash
pip install "hello-agents[search]==0.1.1"
```

（1）搜索工具的统一接口设计

HelloAgents内置的SearchTool是一个"多引擎搜索工具"——根据你配置了哪些API Key，自动选择最佳搜索源：

````python
class SearchTool(Tool):
    """
    智能混合搜索工具

    支持多种搜索引擎后端，智能选择最佳搜索源:
    1. 混合模式 (hybrid) - 智能选择TAVILY或SERPAPI
    2. Tavily API (tavily) - 专业AI搜索
    3. SerpApi (serpapi) - 传统Google搜索
    """

    def __init__(self, backend: str = "hybrid", tavily_key: Optional[str] = None, serpapi_key: Optional[str] = None):
        super().__init__(
            name="search",
            description="一个智能网页搜索引擎。支持混合搜索模式，自动选择最佳搜索源。"
        )
        self.backend = backend
        self.tavily_key = tavily_key or os.getenv("TAVILY_API_KEY")
        self.serpapi_key = serpapi_key or os.getenv("SERPAPI_API_KEY")
        self.available_backends = []
        self._setup_backends()
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// SearchTool 搜索工具初始化
// 依赖: npm install @tavilyai/node (可选) google-search-results-nodejs (可选)
import { Tool } from './base.js';

class SearchTool extends Tool {
    /**
     * 智能混合搜索工具
     * 支持多种搜索引擎后端，智能选择最佳搜索源
     */
    constructor({ backend = 'hybrid', tavilyKey, serpapiKey } = {}) {
        super('search', '一个智能网页搜索引擎。支持混合搜索模式，自动选择最佳搜索源。');
        this.backend = backend;
        this.tavilyKey = tavilyKey || process.env.TAVILY_API_KEY;
        this.serpapiKey = serpapiKey || process.env.SERPAPI_API_KEY;
        this.availableBackends = [];
        this._setupBackends();
    }

    _setupBackends() {
        // 根据配置的 API Key 初始化可用后端
        if (this.tavilyKey) this.availableBackends.push('tavily');
        if (this.serpapiKey) this.availableBackends.push('serpapi');
    }
}
```


</details>


核心思想很简单：你配了哪个Key就用哪个，两个都配了就智能选择。

（2）智能降级策略——搜索失败了怎么办？

多源搜索的关键不是"怎么搜"，而是"搜不到怎么办"。框架实现了一个降级机制：优先用Tavily（AI优化的搜索），挂了就自动切SerpApi，都挂了就告诉你配置API Key。就像你的手机导航：主路堵了自动切辅路，辅路也堵了就提醒你换路线。

````python
def _search_hybrid(self, query: str) -> str:
    """混合搜索 - 智能选择最佳搜索源"""
    # 优先使用Tavily（AI优化的搜索）
    if "tavily" in self.available_backends:
        try:
            return self._search_tavily(query)
        except Exception as e:
            print(f"⚠️ Tavily搜索失败: {e}")
            # 如果Tavily失败，尝试SerpApi
            if "serpapi" in self.available_backends:
                print("🔄 切换到SerpApi搜索")
                return self._search_serpapi(query)

    # 如果Tavily不可用，使用SerpApi
    elif "serpapi" in self.available_backends:
        try:
            return self._search_serpapi(query)
        except Exception as e:
            print(f"⚠️ SerpApi搜索失败: {e}")

    # 如果都不可用，提示用户配置API
    return "❌ 没有可用的搜索源，请配置TAVILY_API_KEY或SERPAPI_API_KEY环境变量"
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 混合搜索 - 智能选择最佳搜索源
async _searchHybrid(query) {
    // 优先使用Tavily（AI优化的搜索）
    if (this.availableBackends.includes('tavily')) {
        try {
            return await this._searchTavily(query);
        } catch (e) {
            console.log(`⚠️ Tavily搜索失败: ${e.message}`);
            if (this.availableBackends.includes('serpapi')) {
                console.log('🔄 切换到SerpApi搜索');
                return await this._searchSerpapi(query);
            }
        }
    } else if (this.availableBackends.includes('serpapi')) {
        try {
            return await this._searchSerpapi(query);
        } catch (e) {
            console.log(`⚠️ SerpApi搜索失败: ${e.message}`);
        }
    }
    return '❌ 没有可用的搜索源，请配置TAVILY_API_KEY或SERPAPI_API_KEY环境变量';
}
```


</details>


这种设计体现了高可用系统的核心思想：通过降级机制，从最优方案逐步退到可用的备选方案。当所有方案都失败时，给用户一个清晰的错误提示，而不是默默报错。

（3）搜索结果的统一格式化

不同搜索引擎返回的数据格式不一样——就像不同品牌的发票长的都不一样。框架通过统一的格式化方法把它们"翻译"成一致的格式：

````python
def _search_tavily(self, query: str) -> str:
    """使用Tavily搜索"""
    response = self.tavily_client.search(
        query=query,
        search_depth="basic",
        include_answer=True,
        max_results=3
    )

    result = f"🎯 Tavily AI搜索结果:{response.get('answer', '未找到直接答案')}\n\n"

    for i, item in enumerate(response.get('results', [])[:3], 1):
        result += f"[{i}] {item.get('title', '')}\n"
        result += f"    {item.get('content', '')[:200]}...\n"
        result += f"    来源: {item.get('url', '')}\n\n"

    return result
````


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// 使用Tavily搜索
async _searchTavily(query) {
    const response = await fetch('https://api.tavily.com/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            api_key: this.tavilyKey,
            query,
            search_depth: 'basic',
            include_answer: true,
            max_results: 3,
        }),
    });
    const data = await response.json();

    let result = `🎯 Tavily AI搜索结果:${data.answer || '未找到直接答案'}\n\n`;

    (data.results || []).slice(0, 3).forEach((item, i) => {
        result += `[${i + 1}] ${item.title || ''}\n`;
        result += `    ${(item.content || '').substring(0, 200)}...\n`;
        result += `    来源: ${item.url || ''}\n\n`;
    });

    return result;
}
```


</details>


基于这个思路，你可以动手做一个自己的高级搜索工具。这次用类的方式来实现——类方式更适合需要维护状态（如API客户端、配置信息）的场景。创建`my_advanced_search.py`：

```python
# my_advanced_search.py
import os
from typing import Optional, List, Dict, Any
from hello_agents import ToolRegistry

class MyAdvancedSearchTool:
    """
    自定义高级搜索工具类
    展示多源整合和智能选择的设计模式
    """

    def __init__(self):
        self.name = "my_advanced_search"
        self.description = "智能搜索工具，支持多个搜索源，自动选择最佳结果"
        self.search_sources = []
        self._setup_search_sources()

    def _setup_search_sources(self):
        """设置可用的搜索源"""
        # 检查Tavily可用性
        if os.getenv("TAVILY_API_KEY"):
            try:
                from tavily import TavilyClient
                self.tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
                self.search_sources.append("tavily")
                print("✅ Tavily搜索源已启用")
            except ImportError:
                print("⚠️ Tavily库未安装")

        # 检查SerpApi可用性
        if os.getenv("SERPAPI_API_KEY"):
            try:
                import serpapi
                self.search_sources.append("serpapi")
                print("✅ SerpApi搜索源已启用")
            except ImportError:
                print("⚠️ SerpApi库未安装")

        if self.search_sources:
            print(f"🔧 可用搜索源: {', '.join(self.search_sources)}")
        else:
            print("⚠️ 没有可用的搜索源，请配置API密钥")

    def search(self, query: str) -> str:
        """执行智能搜索"""
        if not query.strip():
            return "❌ 错误:搜索查询不能为空"

        # 检查是否有可用的搜索源
        if not self.search_sources:
            return """❌ 没有可用的搜索源，请配置以下API密钥之一:

1. Tavily API: 设置环境变量 TAVILY_API_KEY
   获取地址: https://tavily.com/

2. SerpAPI: 设置环境变量 SERPAPI_API_KEY
   获取地址: https://serpapi.com/

配置后重新运行程序。"""

        print(f"🔍 开始智能搜索: {query}")

        # 尝试多个搜索源，返回最佳结果
        for source in self.search_sources:
            try:
                if source == "tavily":
                    result = self._search_with_tavily(query)
                    if result and "未找到" not in result:
                        return f"📊 Tavily AI搜索结果:\n\n{result}"

                elif source == "serpapi":
                    result = self._search_with_serpapi(query)
                    if result and "未找到" not in result:
                        return f"🌐 SerpApi Google搜索结果:\n\n{result}"

            except Exception as e:
                print(f"⚠️ {source} 搜索失败: {e}")
                continue

        return "❌ 所有搜索源都失败了，请检查网络连接和API密钥配置"

    def _search_with_tavily(self, query: str) -> str:
        """使用Tavily搜索"""
        response = self.tavily_client.search(query=query, max_results=3)

        if response.get('answer'):
            result = f"💡 AI直接答案:{response['answer']}\n\n"
        else:
            result = ""

        result += "🔗 相关结果:\n"
        for i, item in enumerate(response.get('results', [])[:3], 1):
            result += f"[{i}] {item.get('title', '')}\n"
            result += f"    {item.get('content', '')[:150]}...\n\n"

        return result

    def _search_with_serpapi(self, query: str) -> str:
        """使用SerpApi搜索"""
        import serpapi

        search = serpapi.GoogleSearch({
            "q": query,
            "api_key": os.getenv("SERPAPI_API_KEY"),
            "num": 3
        })

        results = search.get_dict()

        result = "🔗 Google搜索结果:\n"
        if "organic_results" in results:
            for i, res in enumerate(results["organic_results"][:3], 1):
                result += f"[{i}] {res.get('title', '')}\n"
                result += f"    {res.get('snippet', '')}\n\n"

        return result

def create_advanced_search_registry():
    """创建包含高级搜索工具的注册表"""
    registry = ToolRegistry()

    # 创建搜索工具实例
    search_tool = MyAdvancedSearchTool()

    # 注册搜索工具的方法作为函数
    registry.register_function(
        name="advanced_search",
        description="高级搜索工具，整合Tavily和SerpAPI多个搜索源，提供更全面的搜索结果",
        func=search_tool.search
    )

    return registry
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// my_advanced_search.js
// 依赖: npm install dotenv @tavilyai/node (可选) google-search-results-nodejs (可选)
// Node.js 18+ 原生 fetch

import 'dotenv/config';

class MyAdvancedSearchTool {
    /** 自定义高级搜索工具类, 展示多源整合和智能选择的设计模式 */
    constructor() {
        this.name = 'my_advanced_search';
        this.description = '智能搜索工具，支持多个搜索源，自动选择最佳结果';
        this.searchSources = [];
        this._setupSearchSources();
    }

    _setupSearchSources() {
        /** 设置可用的搜索源 */
        // 检查Tavily可用性
        if (process.env.TAVILY_API_KEY) {
            try {
                // 动态导入可选依赖
                this.tavilyApiKey = process.env.TAVILY_API_KEY;
                this.searchSources.push('tavily');
                console.log('✅ Tavily搜索源已启用');
            } catch {
                console.log('⚠️ Tavily库未安装');
            }
        }

        // 检查SerpApi可用性
        if (process.env.SERPAPI_API_KEY) {
            try {
                this.serpapiKey = process.env.SERPAPI_API_KEY;
                this.searchSources.push('serpapi');
                console.log('✅ SerpApi搜索源已启用');
            } catch {
                console.log('⚠️ SerpApi库未安装');
            }
        }

        if (this.searchSources.length > 0) {
            console.log(`🔧 可用搜索源: ${this.searchSources.join(', ')}`);
        } else {
            console.log('⚠️ 没有可用的搜索源，请配置API密钥');
        }
    }

    async search(query) {
        /** 执行智能搜索 */
        if (!query.trim()) {
            return '❌ 错误:搜索查询不能为空';
        }

        if (this.searchSources.length === 0) {
            return `❌ 没有可用的搜索源，请配置以下API密钥之一:
1. Tavily API: 设置环境变量 TAVILY_API_KEY
2. SerpAPI: 设置环境变量 SERPAPI_API_KEY`;
        }

        console.log(`🔍 开始智能搜索: ${query}`);

        // 尝试多个搜索源，返回最佳结果
        for (const source of this.searchSources) {
            try {
                if (source === 'tavily') {
                    const result = await this._searchWithTavily(query);
                    if (result && !result.includes('未找到')) {
                        return `📊 Tavily AI搜索结果:\n\n${result}`;
                    }
                } else if (source === 'serpapi') {
                    const result = await this._searchWithSerpapi(query);
                    if (result && !result.includes('未找到')) {
                        return `🌐 SerpApi Google搜索结果:\n\n${result}`;
                    }
                }
            } catch (e) {
                console.log(`⚠️ ${source} 搜索失败: ${e.message}`);
                continue;
            }
        }

        return '❌ 所有搜索源都失败了，请检查网络连接和API密钥配置';
    }

    async _searchWithTavily(query) {
        /** 使用Tavily搜索 */
        const response = await fetch('https://api.tavily.com/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                api_key: this.tavilyApiKey,
                query,
                max_results: 3,
            }),
        });
        const data = await response.json();

        let result = data.answer ? `💡 AI直接答案:${data.answer}\n\n` : '';
        result += '🔗 相关结果:\n';
        (data.results || []).slice(0, 3).forEach((item, i) => {
            result += `[${i + 1}] ${item.title || ''}\n`;
            result += `    ${(item.content || '').substring(0, 150)}...\n\n`;
        });
        return result;
    }

    async _searchWithSerpapi(query) {
        /** 使用SerpApi搜索 */
        const url = `https://serpapi.com/search?q=${encodeURIComponent(query)}&api_key=${this.serpapiKey}&num=3`;
        const response = await fetch(url);
        const data = await response.json();

        let result = '🔗 Google搜索结果:\n';
        (data.organic_results || []).slice(0, 3).forEach((res, i) => {
            result += `[${i + 1}] ${res.title || ''}\n`;
            result += `    ${res.snippet || ''}\n\n`;
        });
        return result;
    }
}

function createAdvancedSearchRegistry() {
    /** 创建包含高级搜索工具的注册表 */
    const registry = new ToolRegistry();
    const searchTool = new MyAdvancedSearchTool();

    registry.registerFunction(
        'advanced_search',
        '高级搜索工具，整合Tavily和SerpAPI多个搜索源，提供更全面的搜索结果',
        searchTool.search.bind(searchTool)
    );

    return registry;
}

export { MyAdvancedSearchTool, createAdvancedSearchRegistry };
```


</details>


测试一下效果，创建`test_advanced_search.py`：

```python
# test_advanced_search.py
from dotenv import load_dotenv
from my_advanced_search import create_advanced_search_registry, MyAdvancedSearchTool

# 加载环境变量
load_dotenv()

def test_advanced_search():
    """测试高级搜索工具"""

    # 创建包含高级搜索工具的注册表
    registry = create_advanced_search_registry()

    print("🔍 测试高级搜索工具\n")

    # 测试查询
    test_queries = [
        "Python编程语言的历史",
        "人工智能的最新发展",
        "2024年科技趋势"
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"测试 {i}: {query}")
        result = registry.execute_tool("advanced_search", query)
        print(f"结果: {result}\n")
        print("-" * 60 + "\n")

def test_api_configuration():
    """测试API配置检查"""
    print("🔧 测试API配置检查:")

    # 直接创建搜索工具实例
    search_tool = MyAdvancedSearchTool()

    # 如果没有配置API，会显示配置提示
    result = search_tool.search("机器学习算法")
    print(f"搜索结果: {result}")

def test_with_agent():
    """测试与Agent的集成"""
    print("\n🤖 与Agent集成测试:")
    print("高级搜索工具已准备就绪，可以与Agent集成使用")

    # 显示工具描述
    registry = create_advanced_search_registry()
    tools_desc = registry.get_tools_description()
    print(f"工具描述:\n{tools_desc}")

if __name__ == "__main__":
    test_advanced_search()
    test_api_configuration()
    test_with_agent()
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// test_advanced_search.js
// 依赖: npm install dotenv
// 无额外依赖, Node.js 18+ 原生支持

import 'dotenv/config';
import { createAdvancedSearchRegistry, MyAdvancedSearchTool } from './my_advanced_search.js';

async function testAdvancedSearch() {
    /** 测试高级搜索工具 */
    const registry = createAdvancedSearchRegistry();

    console.log('🔍 测试高级搜索工具\n');

    const testQueries = [
        'Python编程语言的历史',
        '人工智能的最新发展',
        '2024年科技趋势',
    ];

    for (let i = 0; i < testQueries.length; i++) {
        const query = testQueries[i];
        console.log(`测试 ${i + 1}: ${query}`);
        const result = await registry.executeTool('advanced_search', query);
        console.log(`结果: ${result}\n`);
        console.log('-'.repeat(60) + '\n');
    }
}

function testApiConfiguration() {
    /** 测试API配置检查 */
    console.log('🔧 测试API配置检查:');
    const searchTool = new MyAdvancedSearchTool();
    const result = searchTool.search('机器学习算法');
    console.log(`搜索结果: ${result}`);
}

async function testWithAgent() {
    /** 测试与Agent的集成 */
    console.log('\n🤖 与Agent集成测试:');
    console.log('高级搜索工具已准备就绪，可以与Agent集成使用');

    const registry = createAdvancedSearchRegistry();
    const toolsDesc = registry.getToolsDescription();
    console.log(`工具描述:\n${toolsDesc}`);
}

// 运行测试
await testAdvancedSearch();
await testApiConfiguration();
await testWithAgent();
```


</details>


对比函数方式和类方式，选择标准很明确：简单工具用函数注册，三行搞定；需要维护状态（API客户端、配置、缓存）的复杂工具用类，更规范也更易扩展。

### 7.5.4 工具系统的高级特性

基础的工具开发和多源整合搞定了，现在来看两个"进阶技能"——让工具系统在复杂场景下也能稳稳地运行。

（1）工具链——像工厂流水线一样串联工具

实际项目中，经常需要多个工具"接力"完成一个任务。比如：先搜索信息 → 再做数据分析 → 最后生成报告。这就是<strong>工具链（ToolChain）</strong>的概念，借鉴了第六章中提到的图的思想：

```python
# tool_chain_manager.py
from typing import List, Dict, Any, Optional
from hello_agents import ToolRegistry

class ToolChain:
    """工具链 - 支持多个工具的顺序执行"""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.steps: List[Dict[str, Any]] = []

    def add_step(self, tool_name: str, input_template: str, output_key: str = None):
        """
        添加工具执行步骤

        Args:
            tool_name: 工具名称
            input_template: 输入模板，支持变量替换
            output_key: 输出结果的键名，用于后续步骤引用
        """
        self.steps.append({
            "tool_name": tool_name,
            "input_template": input_template,
            "output_key": output_key or f"step_{len(self.steps)}_result"
        })

    def execute(self, registry: ToolRegistry, initial_input: str, context: Dict[str, Any] = None) -> str:
        """执行工具链"""
        context = context or {}
        context["input"] = initial_input

        print(f"🔗 开始执行工具链: {self.name}")

        for i, step in enumerate(self.steps, 1):
            tool_name = step["tool_name"]
            input_template = step["input_template"]
            output_key = step["output_key"]

            # 替换模板中的变量
            try:
                tool_input = input_template.format(**context)
            except KeyError as e:
                return f"❌ 工具链执行失败:模板变量 {e} 未找到"

            print(f"  步骤 {i}: 使用 {tool_name} 处理 '{tool_input[:50]}...'")

            # 执行工具
            result = registry.execute_tool(tool_name, tool_input)
            context[output_key] = result

            print(f"  ✅ 步骤 {i} 完成，结果长度: {len(result)} 字符")

        # 返回最后一步的结果
        final_result = context[self.steps[-1]["output_key"]]
        print(f"🎉 工具链 '{self.name}' 执行完成")
        return final_result

class ToolChainManager:
    """工具链管理器"""

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.chains: Dict[str, ToolChain] = {}

    def register_chain(self, chain: ToolChain):
        """注册工具链"""
        self.chains[chain.name] = chain
        print(f"✅ 工具链 '{chain.name}' 已注册")

    def execute_chain(self, chain_name: str, input_data: str, context: Dict[str, Any] = None) -> str:
        """执行指定的工具链"""
        if chain_name not in self.chains:
            return f"❌ 工具链 '{chain_name}' 不存在"

        chain = self.chains[chain_name]
        return chain.execute(self.registry, input_data, context)

    def list_chains(self) -> List[str]:
        """列出所有工具链"""
        return list(self.chains.keys())

# 使用示例
def create_research_chain() -> ToolChain:
    """创建一个研究工具链:搜索 -> 计算 -> 总结"""
    chain = ToolChain(
        name="research_and_calculate",
        description="搜索信息并进行相关计算"
    )

    # 步骤1:搜索信息
    chain.add_step(
        tool_name="search",
        input_template="{input}",
        output_key="search_result"
    )

    # 步骤2:基于搜索结果进行计算（如果需要）
    chain.add_step(
        tool_name="my_calculator",
        input_template="根据以下信息计算相关数值:{search_result}",
        output_key="calculation_result"
    )

    return chain
```


<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// tool_chain_manager.js
// 无额外依赖, Node.js 18+ 原生支持

class ToolChain {
    /** 工具链 - 支持多个工具的顺序执行 */
    constructor(name, description) {
        this.name = name;
        this.description = description;
        this.steps = [];
    }

    /**
     * 添加工具执行步骤
     * @param {string} toolName - 工具名称
     * @param {string} inputTemplate - 输入模板，支持 ${variable} 变量替换
     * @param {string} [outputKey] - 输出结果的键名
     */
    addStep(toolName, inputTemplate, outputKey) {
        this.steps.push({
            toolName,
            inputTemplate,
            outputKey: outputKey || `step_${this.steps.length}_result`,
        });
    }

    async execute(registry, initialInput, context = {}) {
        /** 执行工具链 */
        context.input = initialInput;

        console.log(`🔗 开始执行工具链: ${this.name}`);

        for (let i = 0; i < this.steps.length; i++) {
            const step = this.steps[i];

            // 替换模板中的变量（使用模板字符串方式）
            let toolInput;
            try {
                toolInput = step.inputTemplate.replace(/\{(\w+)\}/g, (_, key) => {
                    if (!(key in context)) throw new Error(key);
                    return context[key];
                });
            } catch (e) {
                return `❌ 工具链执行失败:模板变量 ${e.message} 未找到`;
            }

            console.log(`  步骤 ${i + 1}: 使用 ${step.toolName} 处理 '${toolInput.substring(0, 50)}...'`);

            // 执行工具
            const result = await registry.executeTool(step.toolName, toolInput);
            context[step.outputKey] = result;

            console.log(`  ✅ 步骤 ${i + 1} 完成，结果长度: ${result.length} 字符`);
        }

        // 返回最后一步的结果
        const finalResult = context[this.steps[this.steps.length - 1].outputKey];
        console.log(`🎉 工具链 '${this.name}' 执行完成`);
        return finalResult;
    }
}

class ToolChainManager {
    /** 工具链管理器 */
    constructor(registry) {
        this.registry = registry;
        this.chains = {};
    }

    registerChain(chain) {
        this.chains[chain.name] = chain;
        console.log(`✅ 工具链 '${chain.name}' 已注册`);
    }

    async executeChain(chainName, inputData, context) {
        if (!(chainName in this.chains)) {
            return `❌ 工具链 '${chainName}' 不存在`;
        }
        return this.chains[chainName].execute(this.registry, inputData, context);
    }

    listChains() {
        return Object.keys(this.chains);
    }
}

// 使用示例
function createResearchChain() {
    /** 创建一个研究工具链:搜索 -> 计算 -> 总结 */
    const chain = new ToolChain('research_and_calculate', '搜索信息并进行相关计算');

    // 步骤1:搜索信息
    chain.addStep('search', '{input}', 'search_result');

    // 步骤2:基于搜索结果进行计算（如果需要）
    chain.addStep('my_calculator', '根据以下信息计算相关数值:{search_result}', 'calculation_result');

    return chain;
}
```


</details>


（2）异步工具执行——多件事同时干

有些工具操作很耗时，比如搜索网络、调用外部API。如果一个一个排队等，效率太低。异步执行器可以让多个工具同时跑，就像你一边等外卖、一边看视频、一边回消息——多线程并行，互不干扰：

```python
# async_tool_executor.py
import asyncio
import concurrent.futures
from typing import Dict, Any, List, Callable
from hello_agents import ToolRegistry

class AsyncToolExecutor:
    """异步工具执行器"""

    def __init__(self, registry: ToolRegistry, max_workers: int = 4):
        self.registry = registry
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

    async def execute_tool_async(self, tool_name: str, input_data: str) -> str:
        """异步执行单个工具"""
        loop = asyncio.get_event_loop()

        def _execute():
            return self.registry.execute_tool(tool_name, input_data)

        result = await loop.run_in_executor(self.executor, _execute)
        return result

    async def execute_tools_parallel(self, tasks: List[Dict[str, str]]) -> List[str]:
        """并行执行多个工具"""
        print(f"🚀 开始并行执行 {len(tasks)} 个工具任务")

        # 创建异步任务
        async_tasks = []
        for task in tasks:
            tool_name = task["tool_name"]
            input_data = task["input_data"]
            async_task = self.execute_tool_async(tool_name, input_data)
            async_tasks.append(async_task)

        # 等待所有任务完成
        results = await asyncio.gather(*async_tasks)

        print(f"✅ 所有工具任务执行完成")
        return results

    def __del__(self):
        """清理资源"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)

# 使用示例
async def test_parallel_execution():
    """测试并行工具执行"""
    from hello_agents import ToolRegistry

    registry = ToolRegistry()
    # 假设已经注册了搜索和计算工具

    executor = AsyncToolExecutor(registry)

    # 定义并行任务
    tasks = [
        {"tool_name": "search", "input_data": "Python编程"},
        {"tool_name": "search", "input_data": "机器学习"},
        {"tool_name": "my_calculator", "input_data": "2 + 2"},
        {"tool_name": "my_calculator", "input_data": "sqrt(16)"},
    ]

    # 并行执行
    results = await executor.execute_tools_parallel(tasks)

    for i, result in enumerate(results):
        print(f"任务 {i+1} 结果: {result[:100]}...")
```

<details>
<summary><strong>Node.js 版本</strong></summary>

```javascript
// async_tool_executor.js
// 依赖: npm install p-limit
// Node.js 18+ 原生 fetch, 使用 Promise.all + p-limit 实现并发控制

import pLimit from 'p-limit';

class AsyncToolExecutor {
    constructor(registry, maxWorkers = 4) {
        this.registry = registry;
        this.limit = pLimit(maxWorkers);
    }

    async executeToolAsync(toolName, inputData) {
        return this.limit(() => this.registry.executeTool(toolName, inputData));
    }

    async executeToolsParallel(tasks) {
        console.log(`开始并行执行 ${tasks.length} 个工具任务`);
        const asyncTasks = tasks.map((task) =>
            this.executeToolAsync(task.toolName, task.inputData)
        );
        const results = await Promise.all(asyncTasks);
        console.log('所有工具任务执行完成');
        return results;
    }
}

// 使用示例
async function testParallelExecution() {
    const registry = new ToolRegistry();
    const executor = new AsyncToolExecutor(registry);

    const tasks = [
        { toolName: 'search', inputData: 'Python编程' },
        { toolName: 'search', inputData: '机器学习' },
        { toolName: 'my_calculator', inputData: '2 + 2' },
        { toolName: 'my_calculator', inputData: 'sqrt(16)' },
    ];

    const results = await executor.executeToolsParallel(tasks);

    results.forEach((result, i) => {
        console.log(`任务 ${i + 1} 结果: ${result.substring(0, 100)}...`);
    });
}
```

</details>

到这里，工具系统的核心设计就讲完了。总结一下关键原则：每个工具只做一件事（单一职责），接口保持统一（Agent调用方式一致），异常处理要完善（不能让一个工具出错拖垮整个系统）。性能方面，善用异步执行提升并发能力，同时注意管理外部连接和系统资源。

## 7.6 本章小结

先告诉你一个好消息：本章实现的所有功能，都在GitHub仓库里有完整的测试案例。点[这个链接](https://github.com/jjyaoao/HelloAgents/blob/main/examples/chapter07_basic_setup.py)就能看到——包含四种Agent范式的演示、工具系统集成测试、高级功能示例，以及交互式体验。如果你不确定自己的实现是否正确，拿这些测试跑一下就知道了。

回顾本章，我们从零搭建了HelloAgents框架的完整骨架。整个过程始终围绕三个原则：<strong>分层解耦、职责单一、接口统一</strong>。

具体成果包括：
- <strong>四种Agent范式</strong>：SimpleAgent（基础对话）、ReActAgent（推理+行动）、ReflectionAgent（自我反思迭代）、PlanAndSolveAgent（拆解规划执行）
- <strong>完整的工具系统</strong>：从Tool基类到ToolRegistry注册表，从单工具开发到多源搜索整合，再到工具链和异步执行

第七章不是终点，而是后续所有高级主题的”地基”。我们建好的LLM统一接口、消息系统、工具注册机制，将成为后续章节的共同底座：
- 第八章的<strong>记忆与RAG系统</strong>将基于此扩展Agent的能力边界
- 第九章的<strong>上下文工程</strong>将在消息处理机制上深入
- 第十章的<strong>智能体协议</strong>将扩展新的工具类型

接下来，我们往框架里加入RAG系统与Memory机制——第八章见。


## 习题

1. 本章构建了 `HelloAgents` 框架，并阐述了"为何需要自建Agent框架"。请分析：

   - 在7.1.1节中提到了当前主流框架的四个主要局限性。结合你在[第六章习题](../chapter6/第六章%20框架开发实践.md#习题)或实际项目中使用过的某个框架的实际经验，说明这些问题是如何影响开发效率的。
   - `HelloAgents` 提出了"万物皆为工具"的设计理念，将 `Memory`、`RAG`、`MCP` 等模块都抽象为工具。这种设计有什么优势？是否存在局限性？请举例说明。
   - 对比第四章从零实现的智能体代码和本章的框架化实现，框架化带来了哪些具体的改进？如果让你设计一个框架，你会优先考虑哪些设计原则？

2. 在7.2节中，我们扩展了 `HelloAgentsLLM` 以支持多模型供应商和本地模型调用。

   > <strong>提示</strong>：这是一道实践题，建议实际操作

   - 参考7.2.1节的示例，尝试为 `HelloAgentsLLM` 添加一个新模型供应商的支持（如`Gemini`、`Anthropic`、`Kim`）。要求通过继承方式实现，并能够自动检测该提供商的环境变量。
   - 在7.2.3节中介绍了自动检测机制的三个优先级。请分析：如果同时设置了 `OPENAI_API_KEY` 和 `LLM_BASE_URL="http://localhost:11434/v1"`，框架最后会选择哪个提供商？这种优先级设计是否合理？
   - 除了本章介绍的 `VLLM` 和 `Ollama`，还有 `SGLang` 等其他本地模型部署方案。请先搜索并了解 `SGLang` 的基本信息和特点，然后对比 `VLLM`、`SGLang` 和 `Ollama` 这三者在易用性、资源占用、推理速度、推理精度等方面的优劣。

3. 在7.3节中，我们实现了 `Message` 类、`Config` 类和 `Agent` 基类。请分析：

   - `Message` 类使用了 `Pydantic` 的 `BaseModel` 进行数据验证。这种设计在实际应用中有哪些优势？
   - `Agent` 基类定义了 `run` 和 `_execute` 两个方法，其中 `run` 是公开接口，`_execute` 是抽象方法。这种设计模式叫什么？有什么好处？
   - 在 `Config` 类中，我们使用了单例模式。请解释什么是单例模式，为什么配置管理需要使用单例模式？如果不使用单例会导致什么问题？

4. 在7.4节中，我们动手进行了四种 `Agent` 范式的框架化实现。

   > <strong>提示</strong>：这是一道实践题，建议实际操作

   - 对比第四章从零实现的 `ReActAgent` 和本章框架化的 `ReActAgent`，列举3个具体的改进点，并说明这些改进如何提升了代码的可维护性和可扩展性。
   - `ReflectionAgent` 实现了"执行-反思-优化"循环。请扩展这个实现，添加一个"质量评分"机制：在每次反思后，让 `LLM` 对当前版本的输出打分，只有分数低于阈值时才继续优化，否则提前终止。
   - 请设计并实现一个新的 `Agent` 范式 `Tree-of-Thought Agent`，要求继承 `Agent` 基类，它能够在每一步生成多个可能的思考路径，然后选择最优路径继续。

5. 在7.5节中，我们构建了工具系统。请思考以下问题：

   - `BaseTool` 类定义了 `execute` 抽象方法，所有工具都必须实现这个方法。请解释为什么要强制所有工具实现统一的接口？如果某个工具需要返回多个值（如搜索工具返回标题、摘要、链接），应该如何设计？
   - 在7.5.3节中实现了工具链（`ToolChain`）。请设计一个实际的应用场景，需要串联至少3个工具，并画出工具链的执行流程图。
   - 异步工具执行器（`AsyncToolExecutor`）使用了线程池来并行执行工具。请分析：在什么情况下并行执行工具能带来性能提升？

6. 框架的可扩展性是设计的重要考量因素之一。你现在要扩展 `HelloAgents` 框架，为其实现一些有趣的新功能和特性。

   - 首先为 `HelloAgents` 添加一个"流式输出"功能，使得 `Agent` 在生成响应时能够实时返回中间结果（类似 `ChatGPT` 用户界面的打字效果）。请设计这个功能的实现方案，说明需要修改哪些类和方法。
   - 然后为框架添加"多轮对话管理"功能，能够自动管理对话历史、支持对话分支和回溯，你会如何设计？需要新增哪些类？如何与现有的 `Message` 系统集成？
   - 最后请为 `HelloAgents` 设计一个"插件系统"，允许第三方开发者通过插件的方式扩展框架功能（如添加新的 `Agent` 类型、新的工具类型等），而无需修改框架核心代码。要求画出插件系统的架构图并说明关键接口。
