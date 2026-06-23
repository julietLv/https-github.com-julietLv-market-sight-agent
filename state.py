"""Agent状态定义 - 市场分析场景"""

from typing import TypedDict, Optional, List, Dict, Any
from typing_extensions import Annotated
import operator
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """Agent间传递的状态 - 市场分析场景（旧版兼容）"""
    
    # === 输入 ===
    question: str  # 用户原始问题
    
    # === Supervisor 输出 ===
    task_plan: Optional[str]  # 任务计划（如搜索关键词）
    next_step: Optional[str]  # 下一步路由: "searcher" | "reporter"
    
    # === Searcher 输出 ===
    search_results: Optional[List[Dict[str, Any]]]  # 搜索结果列表
    
    # === Reporter 输出 ===
    report: Optional[str]  # 最终Markdown报告
    
    # === 对话 ===
    messages: Annotated[List[Dict[str, str]], operator.add]  # 消息历史
    
    # === 元信息 ===
    error: Optional[str]  # 错误信息
    step_trace: List[str]  # 执行步骤追踪


class AgentGraphState(TypedDict):
    """LangGraph 3-Agent 编排状态 — 市场分析版

    用于 supervisor → searcher → reporter 三节点状态图
    """

    # === 输入 ===
    question: str                        # 用户原始问题
    chat_history: List[BaseMessage]      # 对话历史（LangChain 消息格式）

    # === Supervisor（分类路由）输出 ===
    category: str                        # 问题分类（如 AI芯片、大语言模型等）
    search_keywords: str                 # 检索关键词
    need_retrieval: bool                 # 是否需要知识库检索

    # === Searcher（知识检索）输出 ===
    knowledge_context: str               # 整理后的知识上下文
    retrieval_sources: List[str]         # 检索来源列表

    # === Reporter（回答生成）输出 ===
    final_answer: str                    # 最终回答

    # === 元信息 ===
    error: Optional[str]                 # 错误信息
    step_trace: List[str]                # 执行步骤追踪