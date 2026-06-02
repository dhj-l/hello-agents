# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

Hello-Agents 是 Datawhale 社区的**系统性智能体（Agent）学习教程**，目标是从零开始、理论与实战并重地讲解 AI Native Agent 的设计与实现。仓库同时包含教程文档和配套代码。

## 仓库结构

- `docs/` — 16 章 Markdown 教程内容，通过 Docsify 渲染为在线文档（`docs/index.html` + `docs/_sidebar.md`）
- `code/` — 每章配套的 Python 示例代码（`code/chapterN/`）
- `Extra-Chapter/` — 社区补充文章（面试题、上下文工程、GUI Agent、WebAgent 等）
- `Co-creation-projects/` — 社区共创毕业设计项目（每个子目录是一个独立 Agent 项目）
- `Additional-Chapter/` — 环境安装指南（N8N、Node.js）

## 关键代码模块

| 目录 | 内容 | 技术栈 |
|------|------|--------|
| `code/chapter4/` | ReAct、Plan-and-Solve、Reflection 经典范式实现 | Python + OpenAI SDK |
| `code/chapter7/` | HelloAgents 自研 Agent 框架（`hello_agents` 包） | Python 3.10+，继承 `SimpleAgent`/`HelloAgentsLLM` |
| `code/chapter8/` | 记忆系统与 RAG Pipeline 实现 | Python |
| `code/chapter9/` | 上下文工程（Context Builder、Note Tool） | Python |
| `code/chapter10/` | MCP/A2A/ANP 通信协议示例 + 天气 MCP Server | Python + MCP SDK |
| `code/chapter11/` | Agentic RL 训练（SFT → GRPO 全流程） | Python + Transformers + Accelerate |
| `code/chapter13/` | 智能旅行助手（全栈项目） | 后端 FastAPI + 前端 Vue |
| `code/chapter14/` | 自动化深度研究智能体 | Python |
| `code/chapter15/` | 赛博小镇（多智能体社会模拟） | 后端 FastAPI + 前端 Vue |

## 开发环境

**系统要求：Python 3.10+**

### 配置环境变量

每个需要 LLM 调用的代码目录都有 `.env.example`，复制为 `.env` 后填入 API 密钥：

```bash
cd code/chapterN
cp .env.example .env
# 编辑 .env，填入以下变量：
#   LLM_MODEL_ID=模型名称
#   LLM_API_KEY=API密钥
#   LLM_BASE_URL=API地址
```

所有章节的 LLM 客户端统一使用 OpenAI 兼容接口（`openai` Python SDK），通过 `LLM_BASE_URL` 适配不同服务商。

### 安装依赖并运行

```bash
# 安装依赖（各子项目独立管理依赖）
pip install -r code/chapterN/requirements.txt

# 运行单个示例
python code/chapter4/ReAct.py
python code/chapter7/my_main.py

# 运行测试（chapter7）
pytest code/chapter7/test_simple_agent.py
```

全栈项目（chapter13、chapter15）需分别启动后端和前端，详见各自 `README.md`。

## 文档编写规范

- 教程内容为中文 Markdown，存放于 `docs/` 下按章节目录组织
- 加粗使用 `<strong>文本</strong>` 而非 `**文本**`（Docsify 渲染兼容性需要），可用 `fix_bold_format.py` 批量转换
- 图片存放在 `docs/images/` 或各章节目录内
- 文件名和目录名使用中文（如 `第一章 初识智能体.md`）
- 文档通过 Docsify 部署到 GitHub Pages，入口为 `docs/index.html`

## 贡献流程

社区共创项目放在 `Co-creation-projects/` 下，以 `用户名-项目名` 格式命名。每个项目应包含独立的 `README.md` 和 `requirements.txt`。项目模板参见 `Co-creation-projects/EXAMPLE-ProjectTemplate/`。

## 注意事项

- `.gitignore` 排除了 `.env`、`test_*.py`、`AGENTS.md` 等文件
- 章节代码多为教学示例，每个文件可独立运行，无需全局安装
- 部分章节（chapter11 训练）需要 GPU 环境和较大显存
- 在线文档地址：国外 `datawhalechina.github.io/hello-agents/`，国内加速 `hello-agents.datawhale.cc`
