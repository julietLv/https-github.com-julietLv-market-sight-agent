# knowledge_base.py
"""
知识库管理模块 — 可配置数据源版
================================
支持嵌入向量搜索和简单关键词搜索两种模式。

数据结构来源：可通过 data_file 参数指定 JSON 文件路径。
默认使用 market_data.json。

数据 JSON 格式要求（字段自动适配）：
  - name, category/sector, features/sub_sector, habits, distribution, conservation_status, fun_fact
  - 或自定义字段列表见 _create_documents
"""

import json
import os
from typing import List, Dict

# 必须在导入 sentence_transformers 之前设置镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


# 默认字段映射：JSON 键 → 文档内容中的中文标签
DEFAULT_FIELD_MAP = {
    "name": "名称",
    "sector": "赛道",
    "sub_sector": "细分方向",
    "market_cap": "市值/估值",
    "key_products": "核心产品",
    "competitive_advantage": "竞争优势",
    "recent_news": "最新动态",
    "risk_factors": "风险因素",
    "data_source": "数据来源",
    "last_updated": "数据更新至",
}


class KnowledgeBase:
    """
    通用知识库类 — 支持任意 JSON 数据文件

    Args:
        data_file: JSON 数据文件路径
        persist_directory: 向量数据库持久化目录
        skip_embeddings: 跳过嵌入模型加载，使用简单搜索
        field_map: 字段名→中文标签映射表
    """

    def __init__(self, data_file="market_data.json", persist_directory="./chroma_db",
                 skip_embeddings=False, field_map=None):
        self.data_file = data_file
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.embeddings = None
        self.field_map = field_map or DEFAULT_FIELD_MAP
        self.documents = []

        if skip_embeddings:
            print("[INFO] [SKIP] 跳过嵌入模型加载，使用简单搜索模式")
        else:
            print("[INFO] 正在加载嵌入模型（首次使用需要下载，请耐心等待）...")
            print(f"[INFO] 使用 HuggingFace 镜像: {os.environ.get('HF_ENDPOINT')}")

            try:
                import huggingface_hub
                old_timeout = huggingface_hub.constants.HF_HUB_DOWNLOAD_TIMEOUT
                huggingface_hub.constants.HF_HUB_DOWNLOAD_TIMEOUT = 10

                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={'device': 'cpu'}
                )

                huggingface_hub.constants.HF_HUB_DOWNLOAD_TIMEOUT = old_timeout
                print("[INFO] [OK] 嵌入模型加载成功")
            except Exception as e:
                print(f"[WARNING] [!] 嵌入模型加载失败: {type(e).__name__}")
                print("[INFO] 将使用简单文本搜索模式（无向量嵌入）")
                self.embeddings = None

        self._initialize_knowledge_base()

    def _load_data(self) -> List[Dict]:
        """加载 JSON 数据"""
        if not os.path.exists(self.data_file):
            print(f"[WARNING] 找不到数据文件: {self.data_file}")
            return []

        with open(self.data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"[INFO] 从 {self.data_file} 加载了 {len(data)} 条数据")
        return data

    def _format_item(self, item: Dict) -> str:
        """将单条数据格式化为自然语言文本"""
        lines = []
        for key, label in self.field_map.items():
            value = item.get(key, '')
            if value:
                lines.append(f"{label}: {value}")
        return "\n".join(lines)

    def _create_documents(self, data: List[Dict]) -> List[Document]:
        """将 JSON 数据转换为 LangChain 文档"""
        documents = []

        for item in data:
            name = item.get('name', str(hash(json.dumps(item, ensure_ascii=False)))[:8])

            # 综合文档
            full_content = self._format_item(item)
            doc = Document(
                page_content=full_content,
                metadata={
                    "name": name,
                    "category": item.get("sector", item.get("category", "")),
                    "source": self.data_file
                }
            )
            documents.append(doc)

            # 如果有 custom 字段（非标准映射字段），创建额外文档
            for key in item:
                if key not in self.field_map and isinstance(item[key], str) and len(item[key]) > 20:
                    extra_doc = Document(
                        page_content=f"{name} - {key}: {item[key]}",
                        metadata={"name": name, "type": key}
                    )
                    documents.append(extra_doc)

        print(f"[INFO] 创建了 {len(documents)} 个文档片段")
        return documents

    def _initialize_knowledge_base(self):
        """初始化知识库"""
        try:
            data = self._load_data()
            if not data:
                return

            documents = self._create_documents(data)

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50,
                length_function=len,
            )
            splits = text_splitter.split_documents(documents)

            if self.embeddings:
                if os.path.exists(self.persist_directory):
                    print(f"[INFO] 从本地加载向量数据库: {self.persist_directory}")
                    try:
                        self.vectorstore = Chroma(
                            persist_directory=self.persist_directory,
                            embedding_function=self.embeddings
                        )
                    except Exception as e:
                        print(f"[WARNING] 加载已有向量库失败: {e}，重新创建...")
                        self.vectorstore = Chroma.from_documents(
                            documents=splits,
                            embedding=self.embeddings,
                            persist_directory=self.persist_directory
                        )
                        if hasattr(self.vectorstore, 'persist'):
                            self.vectorstore.persist()
                else:
                    print(f"[INFO] 创建新的向量数据库...")
                    self.vectorstore = Chroma.from_documents(
                        documents=splits,
                        embedding=self.embeddings,
                        persist_directory=self.persist_directory
                    )
                    if hasattr(self.vectorstore, 'persist'):
                        self.vectorstore.persist()
                    print(f"[INFO] 向量数据库已保存到: {self.persist_directory}")
            else:
                print("[INFO] 使用简单文本搜索模式")
                self.documents = splits

            print(f"[INFO] 知识库初始化完成，包含 {len(splits)} 个文档块")

        except Exception as e:
            print(f"[ERROR] 知识库初始化失败: {str(e)}")
            import traceback
            traceback.print_exc()

    def search(self, query: str, k: int = 3) -> List[str]:
        """搜索相关知识"""
        if not self.vectorstore and not self.documents:
            return ["知识库未初始化"]

        try:
            if self.vectorstore and self.embeddings:
                docs = self.vectorstore.similarity_search(query, k=k)
                results = [doc.page_content for doc in docs]
                print(f"[INFO] 向量搜索查询: {query[:30]}..., 找到 {len(results)} 条相关知识")
                return results
            else:
                query_lower = query.lower()
                scored_docs = []
                for doc in self.documents:
                    content_lower = doc.page_content.lower()
                    score = sum(1 for word in query_lower.split() if word in content_lower)
                    if score > 0:
                        scored_docs.append((score, doc.page_content))

                scored_docs.sort(key=lambda x: x[0], reverse=True)
                results = [content for _, content in scored_docs[:k]]

                if not results:
                    return []
                print(f"[INFO] 关键词搜索查询: {query[:30]}..., 找到 {len(results)} 条相关知识")
                return results
        except Exception as e:
            print(f"[ERROR] 搜索失败: {str(e)}")
            return [f"搜索出错: {str(e)}"]

    def get_item_info(self, item_name: str) -> str:
        """获取特定条目的详细信息（通过名称匹配）"""
        if not self.vectorstore and not self.documents:
            return "知识库未初始化"

        try:
            if self.vectorstore:
                docs = self.vectorstore.similarity_search(item_name, k=5)
            else:
                docs = [d for d in self.documents if item_name.lower() in d.page_content.lower()]

            if not docs:
                return f"未找到关于 {item_name} 的信息"

            info_parts = []
            seen = set()
            for doc in docs:
                content = doc.page_content.strip()
                if content not in seen:
                    info_parts.append(content)
                    seen.add(content)

            return "\n\n".join(info_parts[:3])

        except Exception as e:
            return f"查询出错: {str(e)}"


# ==================== 简化别名 ====================
# 保持向后兼容，也方便 agent_graph.py 引用
MarketKnowledgeBase = KnowledgeBase
AnimalKnowledgeBase = KnowledgeBase  # 向后兼容


# ==================== 独立测试 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("  知识库模块 — 独立测试")
    print("=" * 60)

    print("\n[1] 加载市场数据知识库...")
    kb = KnowledgeBase(data_file="market_data.json", skip_embeddings=True)

    print("\n[2] 测试搜索...")
    queries = ["NVIDIA", "大语言模型", "芯片制造"]
    for q in queries:
        results = kb.search(q, k=2)
        print(f"\n  查询: {q}")
        for i, r in enumerate(results, 1):
            print(f"    结果{i}: {r[:100]}...")

    print("\n[3] 测试按名称获取...")
    info = kb.get_item_info("NVIDIA")
    print(f"  {info[:200]}...")

    print("\n[OK] 知识库测试通过！")
