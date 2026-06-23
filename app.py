# app.py
"""
统一入口 — Flask Web + LangGraph 3-Agent 市场分析助手
========================================================
整合：
  - Flask Web 服务（前端页面 + REST API）
  - LangGraph 3-Agent 编排（分类 → 检索 → 生成）
  - 市场知识库（market_data.json + 关键词/向量搜索）

启动方式：
    python app.py
    访问 http://localhost:5000
"""

import os
import json
import uuid
import logging
from datetime import datetime
from typing import List

from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

# 导入核心模块
from state import AgentState
from agent_graph import run_agent, build_agent, MarketAnalystGraph, create_analyst_graph, run_agent_stream
from knowledge_base import MarketKnowledgeBase
from tools import (
    search_market_data,
    get_company_detail,
    get_companies_by_sector,
    compare_companies,
    get_competitive_advantage,
    get_risk_assessment,
)

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== Flask 应用 ====================
app = Flask(__name__)
CORS(app)

# ==================== 配置 ====================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "")

# 行业/赛道分类
INDUSTRY_SECTORS = {
    "ai_chip": ["AI芯片", "NVIDIA", "GPU", "加速计算", "AI算力"],
    "llm": ["大语言模型", "OpenAI", "Anthropic", "DeepSeek", "Google", "GPT", "Claude"],
    "cloud_ai": ["云计算+AI", "微软", "Azure", "AWS", "GCP", "AI基础设施"],
    "open_source_ai": ["开源AI", "Meta", "Llama", "开源模型", "AI社区"],
    "device_ai": ["终端AI", "苹果", "Apple Intelligence", "端侧智能", "NPU"],
    "embodied_ai": ["具身智能", "特斯拉", "机器人", "自动驾驶", "FSD"],
    "semiconductor": ["半导体制造", "台积电", "先进制程", "CoWoS", "芯片"],
    "ai_app": ["AI应用", "字节跳动", "豆包", "扣子", "Agent平台"],
}


# ==================== 市场分析助手核心类 ====================
class MarketAnalyst:
    """市场分析助手 — 整合 LangGraph + 知识库"""

    def __init__(self):
        self.conversations = {}  # 用户会话存储
        self.api_key = DEEPSEEK_API_KEY or os.getenv("DEEPSEEK_API_KEY", "")
        self.analyst_graph = None  # 保留兼容性

        logger.info("[Init] 初始化知识库...")
        try:
            self.knowledge_base = MarketKnowledgeBase(skip_embeddings=True)
            logger.info("[Init] ✅ 知识库初始化成功")
        except Exception as e:
            logger.warning(f"[Init] 知识库初始化失败: {e}")
            self.knowledge_base = None

        if self.api_key:
            try:
                self.analyst_graph = create_analyst_graph(
                    api_key=self.api_key,
                    knowledge_base=self.knowledge_base
                )
                logger.info("[Init] ✅ LangGraph 编排图初始化成功")
            except Exception as e:
                logger.error(f"[Init] LangGraph 初始化失败: {e}")
                self.analyst_graph = None
        else:
            logger.warning("[Init] ⚠️ 未设置 API key，将通过 run_agent 按需构建")

    def set_api_key(self, api_key: str):
        """动态设置 API Key"""
        self.api_key = api_key
        self.analyst_graph = create_analyst_graph(
            api_key=api_key,
            knowledge_base=self.knowledge_base
        )

    def get_conversation(self, user_id: str) -> dict:
        """获取或创建用户对话"""
        if user_id not in self.conversations:
            self.conversations[user_id] = {
                "history": [],
                "created_at": datetime.now().isoformat(),
                "question_count": 0
            }
        return self.conversations[user_id]

    def ask_question(self, user_id: str, question: str) -> dict:
        """使用 run_agent 处理问题"""
        conversation = self.get_conversation(user_id)

        if not self.analyst_graph and not self.api_key:
            return {
                "success": False,
                "error": "请先设置 DeepSeek API 密钥",
                "suggestion": "在页面顶部设置 API 密钥后重试"
            }

        try:
            logger.info(f"[Ask] 用户 {user_id[:8]} 提问: {question[:50]}...")

            # 构建对话历史消息
            chat_history = _build_chat_history(conversation["history"][-10:])

            # 调用 run_agent 处理问题
            result = run_agent(
                question=question,
                chat_history=chat_history,
                api_key=self.api_key,
                knowledge_base=self.knowledge_base
            )

            final_answer = result.get("final_answer", "抱歉，无法生成回答")
            step_trace = result.get("step_trace", [])

            # 保存历史
            conversation["history"].append({"role": "user", "content": question})
            conversation["history"].append({"role": "assistant", "content": final_answer})
            conversation["question_count"] += 1

            # 限制历史长度
            if len(conversation["history"]) > 40:
                conversation["history"] = conversation["history"][-40:]

            logger.info(f"[Ask] 回答长度: {len(final_answer)} 字符, 步骤: {step_trace}")

            return {
                "success": True,
                "answer": final_answer,
                "question_count": conversation["question_count"],
                "step_trace": step_trace,
            }

        except Exception as e:
            logger.error(f"[Ask] 处理失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                "success": False,
                "error": f"处理失败: {str(e)}"
            }

    def clear_history(self, user_id: str) -> bool:
        """清除用户对话历史"""
        if user_id in self.conversations:
            self.conversations[user_id] = {
                "history": [],
                "created_at": datetime.now().isoformat(),
                "question_count": 0
            }
            return True
        return False

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_users": len(self.conversations),
            "total_questions": sum(c["question_count"] for c in self.conversations.values()),
            "active_users": len([c for c in self.conversations.values() if c["question_count"] > 0])
        }


def _build_chat_history(raw_history: List[dict]) -> List[BaseMessage]:
    """将原始历史字典列表转换为 LangChain 消息格式"""
    messages = []
    for h in raw_history:
        if h["role"] == "user":
            messages.append(HumanMessage(content=h["content"]))
        elif h["role"] == "assistant":
            messages.append(AIMessage(content=h["content"]))
    return messages


# 创建全局助手实例
analyst = MarketAnalyst()


# ==================== API 路由 ====================
@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/ask', methods=['POST'])
def ask_question():
    """核心问答接口 — LangGraph 3-Agent 编排"""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        user_id = data.get('user_id', 'default')

        if not question:
            return jsonify({"success": False, "error": "问题不能为空"}), 400

        # 动态 API Key 支持
        custom_api_key = request.headers.get('X-API-Key')
        if custom_api_key and not analyst.api_key:
            analyst.set_api_key(custom_api_key)

        result = analyst.ask_question(user_id, question)
        return jsonify(result)

    except Exception as e:
        logger.error(f"[API] 请求处理错误: {e}")
        return jsonify({"success": False, "error": f"服务器错误: {str(e)}"}), 500


@app.route('/api/ask-stream', methods=['POST'])
def ask_question_stream():
    """SSE 流式问答接口 — 实时展示 3 个 Agent 的工作状态"""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        user_id = data.get('user_id', 'default')

        if not question:
            return jsonify({"success": False, "error": "问题不能为空"}), 400

        # 动态 API Key 支持
        custom_api_key = request.headers.get('X-API-Key')
        active_api_key = custom_api_key or analyst.api_key
        if custom_api_key and not analyst.api_key:
            analyst.set_api_key(custom_api_key)

        if not active_api_key:
            return jsonify({"success": False, "error": "请先设置 DeepSeek API 密钥"}), 400

        # 构建对话历史
        conversation = analyst.get_conversation(user_id)
        chat_history = _build_chat_history(conversation["history"][-10:])

        def event_stream():
            final_answer = ""
            try:
                for event in run_agent_stream(
                    question=question,
                    chat_history=chat_history,
                    api_key=active_api_key,
                    knowledge_base=analyst.knowledge_base
                ):
                    # 记录最终回答用于保存历史
                    if event.get("event") == "answer":
                        final_answer = event.get("content", "")

                    # 格式化为 SSE 格式
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

                # 保存对话历史
                if final_answer:
                    conversation["history"].append({"role": "user", "content": question})
                    conversation["history"].append({"role": "assistant", "content": final_answer})
                    conversation["question_count"] += 1
                    if len(conversation["history"]) > 40:
                        conversation["history"] = conversation["history"][-40:]

            except GeneratorExit:
                logger.info("[SSE] 客户端断开连接")
            except Exception as e:
                logger.error(f"[SSE] 流式执行异常: {e}")
                err_event = {"event": "error", "content": str(e)}
                yield f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n"

        return Response(
            event_stream(),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no',
                'Connection': 'keep-alive',
            }
        )

    except Exception as e:
        logger.error(f"[SSE] 请求处理错误: {e}")
        return jsonify({"success": False, "error": f"服务器错误: {str(e)}"}), 500


@app.route('/api/tools/search', methods=['POST'])
def tool_search():
    """工具API — 搜索市场数据"""
    try:
        data = request.get_json()
        query = data.get('query', '')
        result = search_market_data(query)
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/tools/company/<name>', methods=['GET'])
def tool_company_detail(name):
    """工具API — 公司详情"""
    try:
        result = get_company_detail(name)
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/tools/sector/<sector>', methods=['GET'])
def tool_sector(sector):
    """工具API — 赛道列表"""
    try:
        result = get_companies_by_sector(sector)
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/tools/compare', methods=['POST'])
def tool_compare():
    """工具API — 公司对比"""
    try:
        data = request.get_json()
        c1 = data.get('company1', '')
        c2 = data.get('company2', '')
        result = compare_companies(c1, c2)
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/clear', methods=['POST'])
def clear_history():
    """清除历史"""
    try:
        data = request.get_json()
        user_id = data.get('user_id', 'default')
        analyst.clear_history(user_id)
        return jsonify({"success": True, "message": "对话历史已清除"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/stats')
def get_stats():
    """统计信息"""
    try:
        stats = analyst.get_stats()
        return jsonify({"success": True, "stats": stats})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/sectors')
def get_sectors():
    """获取行业分类"""
    return jsonify({"success": True, "sectors": INDUSTRY_SECTORS})


@app.route('/api/example-questions')
def get_example_questions():
    """获取示例问题"""
    examples = [
        "NVIDIA的护城河是什么？为什么它在AI芯片领域无人能敌？",
        "OpenAI和Anthropic相比，各有什么优势和劣势？",
        "华为昇腾芯片能替代NVIDIA吗？差距还有多大？",
        "DeepSeek靠什么做到极致性价比？它的MoE架构有什么特别之处？",
        "特斯拉的Optimus人形机器人走到哪一步了？什么时候量产？",
        "台积电的先进制程优势有多大？为什么只有它能做2nm？",
        "苹果的Apple Intelligence和OpenAI的ChatGPT是什么关系？",
        "大语言模型领域，开源（Llama）和闭源（GPT）谁会赢？",
        "Meta为什么坚持开源AI？这对它的商业模式有什么好处？",
        "国内AI赛道有哪些值得关注的公司和技术方向？",
    ]
    return jsonify({"success": True, "examples": examples})


@app.route('/api/health')
def health_check():
    """健康检查"""
    return jsonify({
        "status": "healthy",
        "service": "AI Market Analyst API",
        "timestamp": datetime.now().isoformat(),
        "version": "3.0.0",
        "has_api_key": bool(DEEPSEEK_API_KEY),
        "has_bocha_key": bool(BOCHA_API_KEY),
        "knowledge_base_ready": analyst.knowledge_base is not None,
    })


# ==================== 错误处理 ====================
@app.errorhandler(404)
def not_found(error):
    return jsonify({"success": False, "error": "请求的资源不存在"}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({"success": False, "error": "服务器内部错误"}), 500


# ==================== 启动 ====================
if __name__ == '__main__':
    print("=" * 60)
    print("  [APP] AI/科技行业市场分析助手 v3.0")
    print("=" * 60)
    print(f"  API Key: {'[OK] 已设置' if DEEPSEEK_API_KEY else '[X] 未设置'}")
    print(f"  博查 Key: {'[OK] 已设置' if BOCHA_API_KEY else '[!] 未设置（联网搜索不可用）'}")
    print(f"  知识库: {'[OK] 已加载' if analyst.knowledge_base else '[X] 未加载'}")
    print(f"  LangGraph: {'[OK] 已构建' if analyst.analyst_graph else '[!] 等待 API Key'}")
    print("=" * 60)
    print("  访问: http://localhost:5000")
    print("=" * 60)

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )
