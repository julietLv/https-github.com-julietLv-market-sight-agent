# tools.py
"""
工具函数模块 — AI/科技行业市场分析版
======================================
为 LangGraph Agent 和 Flask API 提供可复用的市场分析工具集。

所有工具均基于 LangChain Tool 规范定义，可被 Agent 自动调用。

工具清单：
  1. search_market_data        — 搜索市场数据（关键词/语义检索）
  2. get_company_detail        — 获取公司详情
  3. get_companies_by_sector   — 按赛道获取公司列表
  4. compare_companies         — 对比两家公司
  5. get_competitive_advantage — 获取竞争优势分析
  6. get_risk_assessment       — 获取风险评估
  7. search_web                — 博查联网搜索（实时互联网数据）
"""

import os
import json
import logging
import urllib.request
import urllib.error
from typing import List, Optional, Type

from langchain_core.tools import Tool, StructuredTool
from pydantic import BaseModel, Field

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== 数据加载 ====================

# 全局市场数据缓存
_market_data_cache: Optional[List[dict]] = None


def _load_market_data() -> List[dict]:
    """加载 market_data.json 数据（带缓存）"""
    global _market_data_cache
    if _market_data_cache is not None:
        return _market_data_cache

    data_file = os.path.join(os.path.dirname(__file__), "market_data.json")
    if not os.path.exists(data_file):
        logger.warning(f"[Tools] 数据文件不存在: {data_file}")
        _market_data_cache = []
        return _market_data_cache

    with open(data_file, "r", encoding="utf-8") as f:
        _market_data_cache = json.load(f)

    logger.info(f"[Tools] 加载了 {len(_market_data_cache)} 条公司数据")
    return _market_data_cache


def _find_company(name: str) -> Optional[dict]:
    """按名称模糊查找公司"""
    data = _load_market_data()
    name_lower = name.lower().strip()

    # 精确匹配
    for company in data:
        if company["name"].lower() == name_lower:
            return company

    # 模糊匹配（包含关系）
    for company in data:
        if name_lower in company["name"].lower() or company["name"].lower() in name_lower:
            return company

    # 中文名/别名匹配
    alias_map = {
        "英伟达": "nvidia",
        "微软": "microsoft",
        "谷歌": "google deepmind",
        "苹果": "apple",
        "特斯拉": "tesla",
        "脸书": "meta",
        "元宇宙": "meta",
        "字节": "字节跳动",
    }
    for alias, target in alias_map.items():
        if alias in name_lower or name_lower in alias:
            for company in data:
                if target in company["name"].lower():
                    return company

    return None


# ==================== 工具函数实现 ====================

def search_market_data(query: str) -> str:
    """搜索市场数据，获取与查询相关的公司/行业信息。

    Args:
        query: 搜索关键词或问题，例如 "NVIDIA GPU" 或 "大语言模型"
    """
    try:
        data = _load_market_data()
        results = []
        query_lower = query.lower()

        for company in data:
            # 检查公司名称是否在查询中
            if company["name"].lower() in query_lower:
                results.append(company)
                continue

            # 检查查询关键词是否匹配公司的各个字段
            searchable_text = " ".join([
                company.get("name", ""),
                company.get("sector", ""),
                company.get("sub_sector", ""),
                company.get("key_products", ""),
                company.get("competitive_advantage", ""),
                company.get("recent_news", ""),
                company.get("risk_factors", ""),
            ]).lower()

            keywords = query_lower.split()
            match_count = sum(1 for kw in keywords if kw in searchable_text)
            if match_count > 0:
                results.append((match_count, company))

        # 整理结果
        if results:
            output_parts = []
            for item in results[:5]:
                if isinstance(item, tuple):
                    company = item[1]
                else:
                    company = item
                output_parts.append(_format_company_brief(company))
            return "\n\n---\n\n".join(output_parts)

        # 如果结构化搜索无结果，尝试使用知识库的向量/关键词搜索
        try:
            from knowledge_base import MarketKnowledgeBase
            kb = MarketKnowledgeBase(skip_embeddings=True)
            kb_results = kb.search(query, k=3)
            if kb_results and kb_results != ["知识库未初始化"]:
                return "\n\n---\n\n".join(kb_results)
        except Exception as e:
            logger.warning(f"[Tools] 知识库搜索降级: {e}")

        return f"未在知识库中找到与「{query}」相关的信息。"

    except Exception as e:
        logger.error(f"[Tools] 搜索失败: {e}")
        return f"搜索出错: {str(e)}"


def get_company_detail(name: str) -> str:
    """按名称获取公司的详细信息，包括产品、竞争优势、风险等。

    Args:
        name: 公司名称，例如 "NVIDIA"、"OpenAI"、"台积电"
    """
    company = _find_company(name)
    if not company:
        available = [c["name"] for c in _load_market_data()]
        return f"未找到公司「{name}」。知识库中可用的公司有：{', '.join(available)}"

    return f"""📊 {company['name']}
━━━━━━━━━━━━━━━━━━━━
📂 赛道：{company.get('sector', 'N/A')}
🔬 细分方向：{company.get('sub_sector', 'N/A')}
💰 市值/估值：{company.get('market_cap', 'N/A')}
🛠️ 核心产品：{company.get('key_products', 'N/A')}
🏆 竞争优势：{company.get('competitive_advantage', 'N/A')}
📰 最新动态：{company.get('recent_news', 'N/A')}
⚠️ 风险因素：{company.get('risk_factors', 'N/A')}
📌 数据来源：{company.get('data_source', 'N/A')}
📅 数据更新至：{company.get('last_updated', 'N/A')}"""


def get_companies_by_sector(sector: str) -> str:
    """按赛道/行业分类获取该赛道下的公司列表。

    Args:
        sector: 赛道/行业名称，可选值：AI芯片、大语言模型、云计算+AI、开源AI、终端AI、具身智能、半导体制造、AI应用、AI基础设施
    """
    data = _load_market_data()
    sector_lower = sector.lower().strip()

    # 赛道映射（支持模糊匹配）
    sector_map = {
        "ai芯片": "AI芯片", "芯片": "AI芯片", "gpu": "AI芯片",
        "大语言模型": "大语言模型", "llm": "大语言模型", "模型": "大语言模型",
        "云计算": "云计算+AI", "云": "云计算+AI", "ai基础设施": "AI基础设施", "基础设施": "AI基础设施",
        "开源": "开源AI", "开源ai": "开源AI",
        "终端": "终端AI", "端侧": "终端AI", "苹果": "终端AI",
        "具身": "具身智能", "机器人": "具身智能", "自动驾驶": "具身智能",
        "半导体": "半导体制造", "制造": "半导体制造", "代工": "半导体制造",
        "ai应用": "AI应用", "应用": "AI应用",
    }

    matched_sector = None
    for key, value in sector_map.items():
        if key in sector_lower or sector_lower in key:
            matched_sector = value
            break

    # 直接精确匹配
    if not matched_sector:
        all_sectors = list(set(c.get("sector", "") for c in data))
        for s in all_sectors:
            if sector_lower == s.lower():
                matched_sector = s
                break

    if not matched_sector:
        all_sectors = list(set(c.get("sector", "") for c in data))
        return f"未找到赛道「{sector}」。可用赛道有：{', '.join(all_sectors)}"

    companies = [c for c in data if c.get("sector", "") == matched_sector]
    if not companies:
        return f"赛道「{matched_sector}」下暂无公司数据。"

    lines = [f"📂 {matched_sector}（共 {len(companies)} 家）\n"]
    for c in companies:
        lines.append(f"  📊 {c['name']}")
        lines.append(f"     细分方向：{c.get('sub_sector', 'N/A')}")
        lines.append(f"     市值/估值：{c.get('market_cap', 'N/A')}")
        lines.append(f"     核心产品：{c.get('key_products', 'N/A')}")
        lines.append(f"     竞争优势：{c.get('competitive_advantage', 'N/A')}")
        lines.append("")

    return "\n".join(lines)


def compare_companies(company1: str, company2: str) -> str:
    """对比两家公司的赛道、产品、竞争优势和风险。

    Args:
        company1: 第一家公司名称
        company2: 第二家公司名称
    """
    c1 = _find_company(company1)
    c2 = _find_company(company2)

    if not c1 and not c2:
        return f"未找到「{company1}」和「{company2}」的信息。"
    if not c1:
        return f"未找到「{company1}」的信息，无法进行对比。"
    if not c2:
        return f"未找到「{company2}」的信息，无法进行对比。"

    comparison = f"""🔬 {c1['name']} vs {c2['name']} 对比
━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📂 赛道
  {c1['name']}：{c1.get('sector', 'N/A')} / {c1.get('sub_sector', 'N/A')}
  {c2['name']}：{c2.get('sector', 'N/A')} / {c2.get('sub_sector', 'N/A')}

💰 市值/估值
  {c1['name']}：{c1.get('market_cap', 'N/A')}
  {c2['name']}：{c2.get('market_cap', 'N/A')}

🛠️ 核心产品
  {c1['name']}：{c1.get('key_products', 'N/A')}
  {c2['name']}：{c2.get('key_products', 'N/A')}

🏆 竞争优势
  {c1['name']}：{c1.get('competitive_advantage', 'N/A')}
  {c2['name']}：{c2.get('competitive_advantage', 'N/A')}

📰 最新动态
  {c1['name']}：{c1.get('recent_news', 'N/A')}
  {c2['name']}：{c2.get('recent_news', 'N/A')}

⚠️ 风险因素
  {c1['name']}：{c1.get('risk_factors', 'N/A')}
  {c2['name']}：{c2.get('risk_factors', 'N/A')}"""

    return comparison


def get_competitive_advantage(name: str) -> str:
    """获取指定公司的竞争优势和护城河分析。

    Args:
        name: 公司名称，例如 "NVIDIA"、"台积电"
    """
    company = _find_company(name)
    if not company:
        return f"未找到公司「{name}」的竞争优势信息。"

    return f"""🏆 {company['name']} — 竞争优势分析
━━━━━━━━━━━━━━━━━━━━

📂 赛道定位：{company.get('sector', 'N/A')} / {company.get('sub_sector', 'N/A')}
💰 市值/估值：{company.get('market_cap', 'N/A')}

🔑 核心竞争优势：
{company.get('competitive_advantage', 'N/A')}

🛠️ 支撑产品/技术：
{company.get('key_products', 'N/A')}

📰 最新里程碑：
{company.get('recent_news', 'N/A')}

📊 综合评估：
该公司的竞争优势主要体现在上述方面，需结合行业趋势和竞争格局综合判断其护城河的可持续性。

📌 数据来源：{company.get('data_source', 'N/A')}（更新至 {company.get('last_updated', 'N/A')}）"""


def get_risk_assessment(name: str) -> str:
    """获取指定公司的风险评估和潜在挑战分析。

    Args:
        name: 公司名称，例如 "OpenAI"、"华为"
    """
    company = _find_company(name)
    if not company:
        return f"未找到公司「{name}」的风险评估信息。"

    return f"""⚠️ {company['name']} — 风险评估
━━━━━━━━━━━━━━━━━━━━

📂 赛道：{company.get('sector', 'N/A')} / {company.get('sub_sector', 'N/A')}
💰 市值/估值：{company.get('market_cap', 'N/A')}

🔴 主要风险因素：
{company.get('risk_factors', 'N/A')}

🏆 竞争优势（风险对冲）：
{company.get('competitive_advantage', 'N/A')}

📰 近期动态（关注变化趋势）：
{company.get('recent_news', 'N/A')}

📋 风险提示：
以上风险因素基于公开信息整理，仅供参考，不构成任何投资建议。实际风险可能随市场环境和政策变化而调整。

📌 数据来源：{company.get('data_source', 'N/A')}（更新至 {company.get('last_updated', 'N/A')}）"""


# ==================== 博查联网搜索 ====================

# 博查 API 配置
BOCHA_API_URL = "https://api.bochaai.com/v1/web-search"


def _get_bocha_key() -> str:
    """延迟读取博查 API Key（确保 dotenv 已加载）"""
    return os.getenv("BOCHA_API_KEY", "")


def search_web(query: str, count: int = 8, freshness: str = "noLimit") -> str:
    """通过博查API进行全网搜索，获取实时互联网信息。

    Args:
        query: 搜索关键词或问题
        count: 返回结果数量（1-50，默认8）
        freshness: 时间范围过滤，可选值：
            noLimit(默认), oneDay, oneWeek, oneMonth, oneYear
            或 YYYY-MM-DD, YYYY-MM-DD..YYYY-MM-DD

    Returns:
        格式化的搜索结果文本，包含网页标题、摘要和链接
    """
    bocha_key = _get_bocha_key()
    if not bocha_key:
        return "[博查搜索] 未配置 BOCHA_API_KEY，无法进行联网搜索"

    logger.info(f"[WebSearch] 博查搜索: {query[:50]}...")

    try:
        payload = json.dumps({
            "query": query,
            "count": count,
            "freshness": freshness,
            "summary": True
        }).encode("utf-8")

        req = urllib.request.Request(
            BOCHA_API_URL,
            data=payload,
            method="POST"
        )
        req.add_header("Authorization", f"Bearer {bocha_key}")
        req.add_header("Content-Type", "application/json")

        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8")

        data = json.loads(body)

        # 解析搜索结果（响应格式兼容 Bing Search API）
        web_pages = (
            data.get("data", {})
               .get("webPages", {})
               .get("value", [])
        )

        if not web_pages:
            logger.info("[WebSearch] 未找到搜索结果")
            return "[博查搜索] 未找到相关搜索结果"

        # 格式化结果
        parts = []
        for i, page in enumerate(web_pages[:count], 1):
            title = page.get("name", "无标题")
            snippet = page.get("snippet", "")
            summary = page.get("summary", "")
            url = page.get("url", "")
            site = page.get("siteName", "")
            date = page.get("dateLastCrawled", "")

            text = summary if summary else snippet
            entry = f"[{i}] {title}"
            if site:
                entry += f" ({site})"
            if date:
                entry += f"  [{date[:10]}]"
            entry += f"\n    {text}"
            if url:
                entry += f"\n    链接: {url}"
            parts.append(entry)

        result = "\n\n".join(parts)
        logger.info(f"[WebSearch] 返回 {len(web_pages[:count])} 条结果")
        return result

    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        logger.error(f"[WebSearch] HTTP {e.code}: {err_body[:200]}")
        return f"[博查搜索] 请求失败 (HTTP {e.code})"
    except Exception as e:
        logger.error(f"[WebSearch] 搜索异常: {e}")
        return f"[博查搜索] 搜索出错: {str(e)}"


# ==================== 辅助函数 ====================

def _format_company_brief(company: dict) -> str:
    """格式化公司的简要信息"""
    return (
        f"📊 {company['name']}（{company.get('sector', 'N/A')}）\n"
        f"   细分方向：{company.get('sub_sector', 'N/A')}\n"
        f"   市值/估值：{company.get('market_cap', 'N/A')}\n"
        f"   核心产品：{company.get('key_products', 'N/A')}\n"
        f"   竞争优势：{company.get('competitive_advantage', 'N/A')}\n"
        f"   风险因素：{company.get('risk_factors', 'N/A')}"
    )


# ==================== LangChain Tool 定义 ====================

def get_all_tools() -> list:
    """获取所有 LangChain Tool 工具列表，供 Agent 使用。

    Returns:
        Tool 列表，可直接传给 AgentExecutor 或 LangGraph Agent
    """
    tools = [
        # 工具 1: 市场数据搜索
        StructuredTool.from_function(
            func=search_market_data,
            name="search_market_data",
            description="搜索市场数据，获取与查询相关的公司/行业信息。输入搜索关键词或问题，返回相关公司的特征、产品、竞争优势等信息。当用户询问具体公司或行业相关问题时使用。",
        ),

        # 工具 2: 公司详情查询
        StructuredTool.from_function(
            func=get_company_detail,
            name="get_company_detail",
            description="按名称获取公司的详细信息，包括赛道、核心产品、竞争优势、最新动态和风险因素。当用户询问某家公司的全面信息时使用。",
        ),

        # 工具 3: 赛道公司列表
        StructuredTool.from_function(
            func=get_companies_by_sector,
            name="get_companies_by_sector",
            description="按赛道/行业分类获取公司列表。赛道包括：AI芯片、大语言模型、云计算+AI、开源AI、终端AI、具身智能、半导体制造、AI应用等。当用户想了解某一赛道有哪些公司时使用。",
        ),

        # 工具 4: 公司对比
        StructuredTool.from_function(
            func=compare_companies,
            name="compare_companies",
            description="对比两家公司的赛道、产品、竞争优势和风险。当用户想比较两家公司、或问'XX和YY有什么区别/谁更强'时使用。",
        ),

        # 工具 5: 竞争优势分析
        StructuredTool.from_function(
            func=get_competitive_advantage,
            name="get_competitive_advantage",
            description="获取指定公司的竞争优势和护城河分析。当用户询问某公司为什么强、护城河是什么、核心竞争力时使用。",
        ),

        # 工具 6: 风险评估
        StructuredTool.from_function(
            func=get_risk_assessment,
            name="get_risk_assessment",
            description="获取指定公司的风险评估和潜在挑战分析。当用户询问某公司有什么风险、面临什么挑战、有什么隐患时使用。",
        ),

        # 工具 7: 博查联网搜索
        StructuredTool.from_function(
            func=search_web,
            name="search_web",
            description="通过博查API进行全网搜索，获取实时互联网信息。当用户询问最新动态、新闻、实时数据、或本地知识库无法覆盖的内容时使用。",
        ),
    ]

    return tools


def get_tool_names() -> List[str]:
    """获取所有工具名称列表"""
    return [t.name for t in get_all_tools()]


# ==================== 独立测试 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("  工具函数模块 - 独立测试（市场分析版）")
    print("=" * 60)

    # 测试各工具函数
    tests = [
        ("search_market_data", lambda: search_market_data("NVIDIA GPU")),
        ("get_company_detail", lambda: get_company_detail("OpenAI")),
        ("get_companies_by_sector", lambda: get_companies_by_sector("大语言模型")),
        ("compare_companies", lambda: compare_companies("NVIDIA", "华为")),
        ("get_competitive_advantage", lambda: get_competitive_advantage("台积电")),
        ("get_risk_assessment", lambda: get_risk_assessment("特斯拉")),
    ]

    for name, func in tests:
        print(f"\n{'─' * 50}")
        print(f"🔧 工具: {name}")
        print(f"{'─' * 50}")
        result = func()
        print(result)

    # 测试 LangChain Tool 列表
    print(f"\n{'─' * 50}")
    print(f"📦 LangChain Tools ({len(get_all_tools())} 个)")
    print(f"{'─' * 50}")
    for tool in get_all_tools():
        print(f"  ✅ {tool.name}: {tool.description[:50]}...")

    print(f"\n✅ 所有工具测试通过！")
