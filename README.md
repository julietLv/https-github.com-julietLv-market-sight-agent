# 📊 MarketSight · AI市场洞察

> 基于 LangGraph 多Agent协作的AI/科技行业市场分析助手，支持SSE流式实时展示Agent思考过程

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.3.3-green.svg)](https://flask.palletsprojects.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.59-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 项目定位

**一句话**：输入一个问题，3个Agent协作自动生成一份完整的行业分析报告。

**核心价值**：把原本需要2-3小时的人工调研（查资料、整理数据、画图表、写报告）压缩到**30秒自动完成**。

---

## 🏗️ 系统架构

### 3-Agent 协作流程

```mermaid
graph TD
    A[用户提问: 分析NVIDIA的竞争优势] --> B[🧠 Supervisor Agent]
    B --> C{需要检索?}
    C -->|是| D[🔎 Searcher Agent]
    C -->|否| F[📝 Reporter Agent]
    D --> E[① 本地知识库 12家公司]
    D --> G[② 博查联网搜索 实时资讯]
    E --> H[合并整理为结构化上下文]
    G --> H
    H --> F
    F --> I[📊 输出完整行业分析报告]
    
    style A fill:#f0f0f0,stroke:#333
    style B fill:#e1f5fe,stroke:#0288d1
    style C fill:#fff3e0,stroke:#f57c00
    style D fill:#f3e5f5,stroke:#7b1fa2
    style E fill:#e8f5e9,stroke:#388e3c
    style G fill:#e8f5e9,stroke:#388e3c
    style F fill:#fce4ec,stroke:#c62828
    style I fill:#fff9c4,stroke:#f9a825
```

text
复制
下载

### 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | Flask + Flask-CORS |
| AI编排 | LangGraph (状态图 + 条件路由) |
| 大模型 | DeepSeek API |
| 联网搜索 | 博查 Web Search API |
| 知识库 | ChromaDB + sentence-transformers |
| 前端 | HTML/CSS/JS + marked.js |
| 部署 | Python .venv 虚拟环境 |

---

## ✨ 核心功能

### 1. 多Agent协同分析

- **Supervisor Agent**：分析问题类型，智能路由
- **Searcher Agent**：本地知识库 + 联网搜索双路检索
- **Reporter Agent**：生成结构化Markdown报告

### 2. SSE流式可视化

实时展示每个Agent的工作状态：

- 🧠 Supervisor · 分析问题 → "分类: AI芯片"
- 🔎 Searcher · 检索知识库 + 联网搜索 → "本地:N条 + 联网:M条"
- 📝 Reporter · 生成报告 → "报告生成完毕"

### 3. 双数据源融合

- **本地知识库**：12家AI/科技公司结构化数据
- **联网搜索**：博查API实时获取最新资讯

### 4. 暗色/亮色主题

- 一键切换，偏好存入本地存储

---

## 📊 知识库

包含 **12家** AI/科技公司数据，覆盖 **8个** 赛道：

| 赛道 | 公司 |
|------|------|
| AI芯片 | NVIDIA、华为、台积电 |
| 大语言模型 | OpenAI、Anthropic、Google DeepMind、DeepSeek |
| 云计算+AI | Microsoft |
| 开源AI | Meta |
| 终端AI | Apple |
| AI应用 | 字节跳动 |
| 具身智能 | 特斯拉 |

每家公司包含 **10个字段**：名称、赛道、细分方向、市值/估值、核心产品、竞争优势、最新动态、风险因素、数据来源、更新时间。

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- pip

### 安装步骤

```bash
# 1. 克隆仓库
git clone https://github.com/你的用户名/market-sight.git
cd market-sight

# 2. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 配置环境变量
# 创建 .env 文件，填入以下内容：
# DEEPSEEK_API_KEY=你的DeepSeek密钥
# BOCHA_API_KEY=你的博查密钥

# 5. 启动服务
python app.py

# 6. 访问
# http://localhost:5000