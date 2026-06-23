# agent_graph.py
"""
LangGraph 3 Agent 编排核心 — AI/科技行业市场分析版
=====================================================
三个 Agent 协作完成一次完整的市场分析问答：

  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
  │ Supervisor   │ ──▶ │ Searcher     │ ──▶ │ Reporter     │
  │ (分类路由)    │     │ (知识检索)    │     │ (回答生成)    │
  └──────────────┘     └──────────────┘     └──────────────┘
       START                                      END

流程说明：
  1. supervisor_node — 分析用户问题，判断行业分类、提取检索关键词
  2. searcher_node   — 根据分类结果，从知识库中检索相关公司/行业信息
  3. reporter_node   — 结合检索上下文和对话历史，生成最终分析回答
  4. router          — 路由函数，决定是否需要进入检索环节
"""

import os
import json
import logging
from typing import List, Optional, Generator
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, START, END

# 从拆分模块导入
from state import AgentState, AgentGraphState
from prompts import (
    CLASSIFIER_SYSTEM_PROMPT,
    RETRIEVER_SYSTEM_PROMPT,
    GENERATOR_SYSTEM_PROMPT,
)
from knowledge_base import MarketKnowledgeBase

# 从工具模块导入
from tools import (
    search_market_data,
    get_company_detail,
    get_companies_by_sector,
    compare_companies,
    get_competitive_advantage,
    get_risk_assessment,
    search_web,
)

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== 配置 ====================
DEEPSEEK_API_URL = "https://api.deepseek.com/v1"
DEFAULT_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")


# ==================== LLM 工厂 ====================
def create_llm(api_key: str, temperature: float = 0.7) -> ChatOpenAI:
    """创建 DeepSeek LLM 实例"""
    return ChatOpenAI(
        model="deepseek-chat",
        base_url=DEEPSEEK_API_URL,
        api_key=api_key,
        temperature=temperature,
        max_tokens=2000,
    )


# ==================== 节点函数 ====================

def supervisor_node(state: AgentGraphState, llm: ChatOpenAI) -> dict:
    """
    Agent 1: 分类路由节点（Supervisor）
    - 分析用户问题
    - 判断行业分类和检索关键词
    - 决定是否需要知识库检索
    """
    question = state["question"]
    logger.info(f"[Supervisor] 分析问题: {question[:50]}...")

    try:
        messages = [
            SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
            HumanMessage(content=f"请分析以下问题：\n{question}")
        ]
        response = llm.invoke(messages)
        content = response.content.strip()

        # 尝试解析 JSON
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        result = json.loads(content)

        category = result.get("category", "通用")
        search_keywords = result.get("search_keywords", question)
        need_retrieval = result.get("need_retrieval", True)

        logger.info(f"[Supervisor] 分类={category}, 关键词={search_keywords}, 需检索={need_retrieval}")

        return {
            "category": category,
            "search_keywords": search_keywords,
            "need_retrieval": need_retrieval,
            "step_trace": state.get("step_trace", []) + [f"supervisor: category={category}"]
        }

    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"[Supervisor] 解析失败: {e}，使用默认值")
        return {
            "category": "通用",
            "search_keywords": question,
            "need_retrieval": True,
            "step_trace": state.get("step_trace", []) + ["supervisor: fallback(default)"]
        }


def searcher_node(state: AgentGraphState, llm: ChatOpenAI, knowledge_base: MarketKnowledgeBase = None) -> dict:
    """
    Agent 2: 知识检索节点（Searcher）
    - 根据分类结果检索知识库
    - 整理和提炼检索到的知识
    - 输出结构化的知识上下文
    """
    step_trace = state.get("step_trace", [])

    if not state.get("need_retrieval", True):
        logger.info("[Searcher] 跳过检索（Supervisor 判断不需要）")
        return {
            "knowledge_context": "",
            "retrieval_sources": [],
            "step_trace": step_trace + ["searcher: skipped"]
        }

    search_keywords = state.get("search_keywords", state["question"])
    category = state.get("category", "通用")
    logger.info(f"[Searcher] 检索关键词: {search_keywords}, 分类: {category}")

    try:
        # ── 1. 本地知识库检索 ──
        raw_text = search_market_data(search_keywords)
        if raw_text.startswith("未在知识库中找到"):
            raw_results = []
        else:
            raw_results = [raw_text]

        # 如果主搜索无结果，尝试知识库向量搜索
        if not raw_results and knowledge_base:
            kb_results = knowledge_base.search(search_keywords, k=3)
            if kb_results and kb_results != ["知识库未初始化"]:
                raw_results = kb_results

        local_found = len(raw_results)
        logger.info(f"[Searcher] 本地知识库检索到 {local_found} 条结果")

        # ── 2. 博查联网搜索 ──
        web_text = search_web(search_keywords, count=5)
        web_found = 0 if web_text.startswith("[博查搜索]") else 1
        if web_found:
            logger.info(f"[Searcher] 联网搜索返回结果")
        else:
            logger.info(f"[Searcher] 联网搜索无结果或不可用: {web_text[:80]}")

        # ── 3. 合并来源 ──
        all_parts = []
        retrieval_sources = []

        if raw_results:
            all_parts.append("【本地知识库数据】\n" + "\n---\n".join(raw_results))
            retrieval_sources.append("market_data.json")

        if web_found:
            all_parts.append("【联网搜索结果】\n" + web_text)
            retrieval_sources.append("bocha_web_search")

        # 如果本地和联网都无结果
        if not all_parts:
            logger.info("[Searcher] 本地和联网均无结果，使用 LLM 通用知识")
            return {
                "knowledge_context": "",
                "retrieval_sources": ["llm_general_knowledge"],
                "step_trace": step_trace + ["searcher: no_result_fallback"]
            }

        # ── 4. 用 LLM 整理检索结果 ──
        combined_text = "\n\n".join(all_parts)
        messages = [
            SystemMessage(content=RETRIEVER_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"分类: {category}\n"
                f"检索关键词: {search_keywords}\n"
                f"用户问题: {state['question']}\n\n"
                f"以下是从知识库和互联网检索到的原始内容：\n\n{combined_text}\n\n"
                f"请整理出与用户问题最相关的信息要点。标注信息来源（本地知识库/联网搜索）。"
            ))
        ]
        response = llm.invoke(messages)
        organized_context = response.content.strip()

        logger.info(f"[Searcher] 整理后上下文长度: {len(organized_context)} 字符 (本地:{local_found} 联网:{web_found})")

        return {
            "knowledge_context": organized_context,
            "retrieval_sources": retrieval_sources,
            "step_trace": step_trace + [f"searcher: local={local_found} web={web_found}"]
        }

    except Exception as e:
        logger.error(f"[Searcher] 检索失败: {e}")
        return {
            "knowledge_context": "",
            "retrieval_sources": [],
            "error": f"知识检索异常: {str(e)}",
            "step_trace": step_trace + [f"searcher: error({str(e)})"]
        }


def reporter_node(state: AgentGraphState, llm: ChatOpenAI) -> dict:
    """
    Agent 3: 回答生成节点（Reporter）
    - 综合知识库上下文和对话历史
    - 生成最终的用户回答
    """
    question = state["question"]
    knowledge_context = state.get("knowledge_context", "")
    chat_history = state.get("chat_history", [])
    step_trace = state.get("step_trace", [])

    logger.info(f"[Reporter] 生成回答，知识上下文长度: {len(knowledge_context)}")

    try:
        context_parts = []

        if knowledge_context:
            context_parts.append(f"【知识库参考信息】\n{knowledge_context}")

        context_text = "\n\n".join(context_parts) if context_parts else "（知识库中未找到直接相关信息，请使用你的通用知识回答，但要保持客观和数据支撑）"

        # 构建消息列表
        messages = [SystemMessage(content=GENERATOR_SYSTEM_PROMPT)]

        # 添加对话历史（最近 5 轮）
        recent_history = chat_history[-10:] if chat_history else []
        messages.extend(recent_history)

        # 添加当前问题 + 上下文
        user_content = f"用户问题：{question}\n\n参考信息：\n{context_text}"
        messages.append(HumanMessage(content=user_content))

        response = llm.invoke(messages)
        final_answer = response.content.strip()

        logger.info(f"[Reporter] 回答长度: {len(final_answer)} 字符")

        return {
            "final_answer": final_answer,
            "step_trace": step_trace + [f"reporter: answer_len={len(final_answer)}"]
        }

    except Exception as e:
        logger.error(f"[Reporter] 生成失败: {e}")
        return {
            "final_answer": f"抱歉，生成回答时出现错误：{str(e)}",
            "error": str(e),
            "step_trace": step_trace + [f"reporter: error({str(e)})"]
        }


# ==================== 路由函数 ====================

def router(state: AgentGraphState) -> str:
    """
    路由函数：根据 Supervisor 的判断结果决定下一步走向
    - 需要检索 → 进入 searcher 节点
    - 不需要检索 → 直接进入 reporter 节点
    """
    if state.get("need_retrieval", True):
        logger.info("[Router] → searcher（需要知识库检索）")
        return "searcher"
    else:
        logger.info("[Router] → reporter（跳过检索，直接生成回答）")
        return "reporter"


# ==================== 图构建 ====================

def build_agent(api_key: str = None, knowledge_base: MarketKnowledgeBase = None):
    """
    构建 LangGraph 3-Agent 编排图

    Args:
        api_key: DeepSeek API 密钥
        knowledge_base: 市场知识库实例

    Returns:
        (compiled_graph, api_key, llm) 元组
    """
    api_key = api_key or DEFAULT_API_KEY
    llm = create_llm(api_key)
    kb = knowledge_base

    # 闭包绑定 llm 和 kb
    def _supervisor(state: AgentGraphState) -> dict:
        return supervisor_node(state, llm)

    def _searcher(state: AgentGraphState) -> dict:
        return searcher_node(state, llm, kb)

    def _reporter(state: AgentGraphState) -> dict:
        return reporter_node(state, llm)

    # 构建状态图
    builder = StateGraph(AgentGraphState)

    # 添加节点
    builder.add_node("supervisor", _supervisor)
    builder.add_node("searcher", _searcher)
    builder.add_node("reporter", _reporter)

    # 定义边（流转关系）
    #   START → supervisor
    builder.add_edge(START, "supervisor")

    #   supervisor → router → searcher 或 reporter（条件路由）
    builder.add_conditional_edges(
        "supervisor",
        router,
        {"searcher": "searcher", "reporter": "reporter"}
    )

    #   searcher → reporter
    builder.add_edge("searcher", "reporter")

    #   reporter → END
    builder.add_edge("reporter", END)

    # 编译图
    compiled = builder.compile()

    logger.info("[Graph] LangGraph 编排完成: START → supervisor → router → searcher/reporter → END")
    print("[INFO] [OK] LangGraph 3-Agent 编排图构建成功")
    print("[INFO]    流程: Supervisor → Router → Searcher → Reporter → END")

    if api_key:
        print(f"[INFO] [OK] API 密钥已加载（长度: {len(api_key)} 字符）")
    else:
        print("[WARNING] [X] 未检测到 API 密钥")

    return compiled, api_key, llm


# ==================== 运行接口 ====================

def run_agent(question: str, chat_history: List[BaseMessage] = None,
              api_key: str = None, knowledge_base: MarketKnowledgeBase = None) -> dict:
    """
    运行 Agent 编排图 — 便捷入口函数

    Args:
        question: 用户问题
        chat_history: 对话历史消息列表
        api_key: DeepSeek API 密钥（可选，默认从环境变量读取）
        knowledge_base: 市场知识库实例（可选）

    Returns:
        包含 final_answer 等信息的字典
    """
    api_key = api_key or DEFAULT_API_KEY

    if not api_key:
        return {
            "final_answer": "请先设置 DeepSeek API 密钥",
            "error": "API key not set",
            "step_trace": ["error: no_api_key"]
        }

    # 构建图
    compiled, _, _ = build_agent(api_key=api_key, knowledge_base=knowledge_base)

    # 初始状态
    initial_state: AgentGraphState = {
        "question": question,
        "chat_history": chat_history or [],
        "category": "",
        "search_keywords": "",
        "need_retrieval": True,
        "knowledge_context": "",
        "retrieval_sources": [],
        "final_answer": "",
        "error": None,
        "step_trace": []
    }

    try:
        logger.info(f"[run_agent] 开始执行，问题: {question[:50]}...")
        start_time = datetime.now()

        result = compiled.invoke(initial_state)

        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info(f"[run_agent] 执行完成，耗时: {elapsed:.2f}s, 步骤: {result.get('step_trace', [])}")

        return result

    except Exception as e:
        logger.error(f"[run_agent] 执行失败: {e}")
        import traceback
        traceback.print_exc()
        return {
            "final_answer": f"系统执行出错：{str(e)}",
            "error": str(e),
            "step_trace": [f"graph_error: {str(e)}"]
        }


# ==================== SSE 流式运行接口 ====================

def run_agent_stream(
    question: str,
    chat_history: List[BaseMessage] = None,
    api_key: str = None,
    knowledge_base: MarketKnowledgeBase = None
) -> Generator[dict, None, None]:
    """
    SSE 流式运行 Agent 编排图。
    在每个节点执行前后 yield 状态事件，供前端实时展示。

    事件格式：
        {"event": "node_start",  "node": "supervisor|searcher|reporter", ...}
        {"event": "node_done",   "node": "supervisor|searcher|reporter", ...}
        {"event": "answer",      "content": "最终回答内容"}
        {"event": "error",       "content": "错误信息"}
        {"event": "done"}
    """
    api_key = api_key or DEFAULT_API_KEY

    if not api_key:
        yield {"event": "error", "content": "请先设置 DeepSeek API 密钥"}
        yield {"event": "done"}
        return

    llm = create_llm(api_key)
    kb = knowledge_base

    # 初始状态
    state: AgentGraphState = {
        "question": question,
        "chat_history": chat_history or [],
        "category": "",
        "search_keywords": "",
        "need_retrieval": True,
        "knowledge_context": "",
        "retrieval_sources": [],
        "final_answer": "",
        "error": None,
        "step_trace": []
    }

    try:
        # ── Stage 1: Supervisor（分类路由） ──
        yield {"event": "node_start", "node": "supervisor", "label": "正在分析问题..."}
        try:
            result = supervisor_node(state, llm)
            state.update(result)
            category = state.get("category", "通用")
            need_retrieval = state.get("need_retrieval", True)
            yield {
                "event": "node_done",
                "node": "supervisor",
                "label": "任务拆解完成",
                "detail": f"分类: {category}",
                "need_retrieval": need_retrieval
            }
        except Exception as e:
            logger.error(f"[Stream] Supervisor 失败: {e}")
            yield {"event": "node_done", "node": "supervisor", "label": "分析完成（降级）"}
            state.update({"category": "通用", "search_keywords": question, "need_retrieval": True})

        # ── Stage 2: Searcher（知识检索 + 联网搜索） ──
        if state.get("need_retrieval", True):
            yield {"event": "node_start", "node": "searcher", "label": "正在检索知识库..."}
            # 先进行本地知识库检索
            try:
                # ── 2a. 本地知识库检索 ──
                raw_text = search_market_data(state.get("search_keywords", question))
                raw_results = [] if raw_text.startswith("未在知识库中找到") else [raw_text]
                if not raw_results and kb:
                    kb_results = kb.search(state.get("search_keywords", question), k=3)
                    if kb_results and kb_results != ["知识库未初始化"]:
                        raw_results = kb_results
                local_found = len(raw_results)

                # 通知前端：本地检索完成，开始联网搜索
                yield {
                    "event": "node_progress",
                    "node": "searcher",
                    "label": "正在联网搜索最新信息...",
                    "detail": f"本地知识库: {local_found} 条"
                }

                # ── 2b. 博查联网搜索 ──
                web_text = search_web(state.get("search_keywords", question), count=5)
                web_found = 0 if web_text.startswith("[博查搜索]") else 1

                # ── 2c. 合并并整理 ──
                if raw_results or web_found:
                    all_parts = []
                    retrieval_sources = []
                    if raw_results:
                        all_parts.append("【本地知识库数据】\n" + "\n---\n".join(raw_results))
                        retrieval_sources.append("market_data.json")
                    if web_found:
                        all_parts.append("【联网搜索结果】\n" + web_text)
                        retrieval_sources.append("bocha_web_search")

                    combined_text = "\n\n".join(all_parts)
                    messages = [
                        SystemMessage(content=RETRIEVER_SYSTEM_PROMPT),
                        HumanMessage(content=(
                            f"分类: {state.get('category', '通用')}\n"
                            f"检索关键词: {state.get('search_keywords', question)}\n"
                            f"用户问题: {question}\n\n"
                            f"以下是从知识库和互联网检索到的原始内容：\n\n{combined_text}\n\n"
                            f"请整理出与用户问题最相关的信息要点。标注信息来源（本地知识库/联网搜索）。"
                        ))
                    ]
                    response = llm.invoke(messages)
                    organized_context = response.content.strip()

                    state.update({
                        "knowledge_context": organized_context,
                        "retrieval_sources": retrieval_sources,
                        "step_trace": state.get("step_trace", []) + [f"searcher: local={local_found} web={web_found}"]
                    })

                    sources_str = ' + '.join(retrieval_sources)
                    yield {
                        "event": "node_done",
                        "node": "searcher",
                        "label": f"检索完成 (本地:{local_found} + 联网:{web_found})",
                        "detail": f"来源: {sources_str}"
                    }
                else:
                    state.update({
                        "knowledge_context": "",
                        "retrieval_sources": ["llm_general_knowledge"],
                        "step_trace": state.get("step_trace", []) + ["searcher: no_result_fallback"]
                    })
                    yield {
                        "event": "node_done",
                        "node": "searcher",
                        "label": "未找到相关数据，使用通用知识",
                        "detail": ""
                    }

            except Exception as e:
                logger.error(f"[Stream] Searcher 失败: {e}")
                yield {"event": "node_done", "node": "searcher", "label": "检索完成（降级）"}
        else:
            yield {"event": "node_start", "node": "searcher", "label": "跳过检索"}
            yield {"event": "node_done", "node": "searcher", "label": "无需检索，直接生成"}

        # ── Stage 3: Reporter（回答生成） ──
        yield {"event": "node_start", "node": "reporter", "label": "正在生成报告..."}
        try:
            result = reporter_node(state, llm)
            state.update(result)
            final_answer = state.get("final_answer", "")
            yield {"event": "node_done", "node": "reporter", "label": "报告生成完毕"}
            yield {"event": "answer", "content": final_answer}
        except Exception as e:
            logger.error(f"[Stream] Reporter 失败: {e}")
            yield {"event": "node_done", "node": "reporter", "label": "生成完成（异常）"}
            yield {"event": "answer", "content": f"抱歉，生成回答时出现错误：{str(e)}"}

    except Exception as e:
        logger.error(f"[Stream] 整体执行失败: {e}")
        yield {"event": "error", "content": f"系统执行出错：{str(e)}"}

    yield {"event": "done"}


# ==================== LangGraph 图类（保留兼容性） ====================
class MarketAnalystGraph:
    """
    LangGraph 3 Agent 编排图 — 市场分析版（类封装，保持向后兼容）

    使用方式：
        graph = MarketAnalystGraph(api_key="sk-xxx")
        result = graph.run(question="NVIDIA的护城河是什么？", chat_history=[])
        print(result["final_answer"])
    """

    def __init__(self, api_key: str = None, knowledge_base: MarketKnowledgeBase = None):
        self.api_key = api_key or DEFAULT_API_KEY
        self.knowledge_base = knowledge_base
        self.graph, _, self._llm = build_agent(
            api_key=self.api_key,
            knowledge_base=self.knowledge_base
        )

    def run(self, question: str, chat_history: List[BaseMessage] = None) -> dict:
        """运行 Agent 编排图"""
        if not self.api_key:
            return {
                "final_answer": "请先设置 DeepSeek API 密钥",
                "error": "API key not set",
                "step_trace": ["error: no_api_key"]
            }

        initial_state: AgentGraphState = {
            "question": question,
            "chat_history": chat_history or [],
            "category": "",
            "search_keywords": "",
            "need_retrieval": True,
            "knowledge_context": "",
            "retrieval_sources": [],
            "final_answer": "",
            "error": None,
            "step_trace": []
        }

        try:
            logger.info(f"[Graph] 开始执行，问题: {question[:50]}...")
            start_time = datetime.now()

            result = self.graph.invoke(initial_state)

            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(f"[Graph] 执行完成，耗时: {elapsed:.2f}s, 步骤: {result.get('step_trace', [])}")

            return result

        except Exception as e:
            logger.error(f"[Graph] 执行失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                "final_answer": f"系统执行出错：{str(e)}",
                "error": str(e),
                "step_trace": [f"graph_error: {str(e)}"]
            }

    def get_graph_structure(self) -> dict:
        """获取图的结构信息（用于调试/可视化）"""
        return {
            "nodes": ["supervisor", "searcher", "reporter"],
            "edges": [
                "START → supervisor",
                "supervisor → router → searcher / reporter",
                "searcher → reporter",
                "reporter → END"
            ],
            "description": "LangGraph 3-Agent 市场分析问答编排",
            "state_fields": list(AgentGraphState.__annotations__.keys())
        }


# ==================== 便捷函数 ====================
def create_analyst_graph(api_key: str = None, knowledge_base: MarketKnowledgeBase = None) -> MarketAnalystGraph:
    """创建市场分析 Agent 编排图的便捷工厂函数"""
    return MarketAnalystGraph(api_key=api_key, knowledge_base=knowledge_base)


# ==================== 独立测试 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("  LangGraph 3-Agent 编排 - 独立测试（市场分析版）")
    print("=" * 60)

    print("\n[1] 初始化知识库...")
    kb = MarketKnowledgeBase(skip_embeddings=True)

    print("\n[2] 构建 LangGraph...")
    graph = create_analyst_graph(knowledge_base=kb)

    structure = graph.get_graph_structure()
    print(f"\n图结构: {structure['nodes']}")
    print(f"边: {structure['edges']}")

    # 测试 run_agent 接口
    print("\n[3] 测试 run_agent() 接口...")
    result = run_agent("你好", knowledge_base=kb)
    print(f"回答: {result['final_answer'][:200]}...")
    print(f"步骤: {result.get('step_trace', [])}")

    # 测试类接口
    test_questions = [
        "NVIDIA的护城河是什么？",
        "OpenAI和Anthropic相比，各有什么优劣势？",
        "你好，请介绍一下自己",
    ]

    for i, q in enumerate(test_questions, 1):
        print(f"\n{'='*50}")
        print(f"测试 {i}: {q}")
        print("-" * 50)
        result = graph.run(q)
        print(f"回答: {result['final_answer'][:300]}...")
        print(f"步骤: {result.get('step_trace', [])}")
