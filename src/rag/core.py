"""
RAG 核心链路模块。

职责边界：
    - 负责文档读取、文本切分、Embedding、ChromaDB 入库、向量检索和调用 Ollama 生成回答。
    - 不包含任何 Streamlit / Gradio UI 代码，便于后续被 API、定时任务或命令行复用。
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from src.config import resolve_project_path

try:
    import chromadb
except ImportError:  # pragma: no cover - 运行环境缺依赖时由健康检查展示错误
    chromadb = None  # type: ignore[assignment]


SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".html", ".htm"}
OPTIONAL_EXTENSIONS = {".docx", ".pdf"}


class RagError(RuntimeError):
    """RAG 模块基础异常，便于 UI 层统一捕获并展示。"""


class OllamaConnectionError(RagError):
    """Ollama 服务未启动、地址错误或网络连接失败。"""


class OllamaTimeoutError(RagError):
    """本地模型响应超时。"""


class OllamaModelError(RagError):
    """Ollama 返回错误、模型不存在或响应格式异常。"""


class ChromaDBError(RagError):
    """ChromaDB 初始化、写入或查询失败。"""


class DocumentIngestError(RagError):
    """文档读取、切分或入库失败。"""


class KnowledgeBaseEmptyError(RagError):
    """知识库为空或没有检索到相关内容。"""


@dataclass(frozen=True)
class IngestResult:
    """文档入库结果。"""

    file_count: int
    chunk_count: int
    skipped_files: list[str]
    collection_count: int


@dataclass(frozen=True)
class RetrievedContext:
    """一次检索命中的上下文片段。"""

    content: str
    source: str
    chunk_index: int
    distance: float | None


@dataclass(frozen=True)
class QueryResult:
    """知识库问答结果。"""

    answer: str
    references: list[str]
    contexts: list[RetrievedContext]


def check_ollama_health(settings: dict[str, Any]) -> dict[str, Any]:
    """
    检查 Ollama 服务是否可用，并确认配置中的模型是否存在。

    Returns:
        包含 ok、message、models 等字段的字典，方便 UI 直接展示。
    """
    ollama_cfg = settings["ollama"]
    base_url = _normalize_base_url(ollama_cfg["base_url"])
    timeout = int(ollama_cfg.get("embedding_timeout_seconds", 30))
    expected_models = {
        ollama_cfg["llm_model"],
        ollama_cfg["embedding_model"],
    }

    try:
        response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout:
        return {
            "ok": False,
            "message": f"Ollama 健康检查超时，请确认本地模型服务正常：{base_url}",
            "models": [],
        }
    except requests.ConnectionError:
        return {
            "ok": False,
            "message": f"无法连接 Ollama，请先执行 ollama serve 或检查地址：{base_url}",
            "models": [],
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "message": f"Ollama 健康检查失败：{exc}",
            "models": [],
        }
    except ValueError as exc:
        return {
            "ok": False,
            "message": f"Ollama 返回了非 JSON 响应：{exc}",
            "models": [],
        }

    models = [item.get("name", "") for item in payload.get("models", []) if item.get("name")]
    missing_models = sorted(model for model in expected_models if not _ollama_model_exists(model, models))
    if missing_models:
        return {
            "ok": False,
            "message": "Ollama 已连接，但缺少模型：" + "、".join(missing_models),
            "models": models,
        }

    return {
        "ok": True,
        "message": "Ollama 连接正常，配置模型已就绪。",
        "models": models,
    }


def check_chroma_health(settings: dict[str, Any]) -> dict[str, Any]:
    """
    检查 ChromaDB 本地持久化目录和集合是否可用。

    这里会创建集合，但不会写入业务数据。
    """
    try:
        collection = _get_collection(settings)
        return {
            "ok": True,
            "message": "ChromaDB 连接正常。",
            "path": str(resolve_project_path(settings["rag"]["chroma_path"])),
            "collection": settings["rag"]["collection_name"],
            "count": collection.count(),
        }
    except RagError as exc:
        return {
            "ok": False,
            "message": str(exc),
            "path": str(resolve_project_path(settings["rag"]["chroma_path"])),
            "collection": settings["rag"]["collection_name"],
            "count": 0,
        }


def ingest_documents(settings: dict[str, Any], data_dir: str | Path | None = None) -> IngestResult:
    """
    读取 data/ 目录文档，切分文本，调用 Ollama Embedding，并写入 ChromaDB。

    Args:
        settings: 系统配置。
        data_dir: 可选文档目录；不传则读取配置中的 rag.data_dir。

    Returns:
        IngestResult，包含处理文件数、切片数、跳过文件和集合总量。

    Raises:
        DocumentIngestError: 没有可读取文档、文档为空或入库过程失败。
        OllamaTimeoutError: Embedding 模型响应超时。
        OllamaConnectionError: Ollama 无法连接。
        ChromaDBError: ChromaDB 写入失败。
    """
    rag_cfg = settings["rag"]
    source_dir = Path(data_dir) if data_dir else resolve_project_path(rag_cfg["data_dir"])
    source_dir = source_dir.resolve()

    if not source_dir.exists():
        raise DocumentIngestError(f"文档目录不存在：{source_dir}")
    if not source_dir.is_dir():
        raise DocumentIngestError(f"文档路径不是目录：{source_dir}")

    collection = _get_collection(settings)
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []
    skipped_files: list[str] = []
    processed_files = 0

    chunk_size = int(rag_cfg.get("chunk_size", 900))
    chunk_overlap = int(rag_cfg.get("chunk_overlap", 150))

    for file_path in _iter_supported_files(source_dir, settings):
        try:
            raw_text = _read_document_text(file_path)
            cleaned_text = _clean_text(raw_text)
            if not cleaned_text:
                skipped_files.append(f"{file_path.name}：文件内容为空")
                continue

            chunks = _split_text(cleaned_text, chunk_size=chunk_size, overlap=chunk_overlap)
            if not chunks:
                skipped_files.append(f"{file_path.name}：未生成有效文本切片")
                continue

            processed_files += 1
            relative_source = str(file_path.relative_to(source_dir))
            for index, chunk in enumerate(chunks):
                chunk_id = _make_chunk_id(relative_source, index, chunk)
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": relative_source,
                        "file_name": file_path.name,
                        "file_path": str(file_path),
                        "chunk_index": index,
                    }
                )
        except DocumentIngestError as exc:
            skipped_files.append(f"{file_path.name}：{exc}")
        except OSError as exc:
            skipped_files.append(f"{file_path.name}：读取失败，{exc}")

    if not documents:
        detail = "；".join(skipped_files) if skipped_files else "没有发现支持的文件格式"
        raise DocumentIngestError(f"没有可入库的文档内容。{detail}")

    embeddings: list[list[float]] = []
    for index, chunk in enumerate(documents, start=1):
        try:
            embeddings.append(_embed_text(settings, chunk))
        except RagError as exc:
            raise DocumentIngestError(f"第 {index} 个文本切片向量化失败：{exc}") from exc

    try:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    except Exception as exc:  # ChromaDB 会抛出多种底层异常，统一转成业务异常
        raise ChromaDBError(f"写入 ChromaDB 失败：{exc}") from exc

    return IngestResult(
        file_count=processed_files,
        chunk_count=len(documents),
        skipped_files=skipped_files,
        collection_count=collection.count(),
    )


def query_knowledge_base(
    settings: dict[str, Any],
    question: str,
    top_k: int | None = None,
) -> QueryResult:
    """
    对用户问题执行 Top-K 检索，并调用 Ollama 生成带引用来源的回答。

    Args:
        settings: 系统配置。
        question: 用户问题。
        top_k: 检索条数；不传则使用配置 rag.top_k。

    Returns:
        QueryResult，包含回答、引用来源和原始上下文。
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise RagError("问题不能为空。")

    collection = _get_collection(settings)
    if collection.count() == 0:
        raise KnowledgeBaseEmptyError("知识库为空，请先上传并入库文档。")

    query_embedding = _embed_text(settings, cleaned_question)
    final_top_k = top_k or int(settings["rag"].get("top_k", 4))

    try:
        query_result = collection.query(
            query_embeddings=[query_embedding],
            n_results=final_top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise ChromaDBError(f"ChromaDB 检索失败：{exc}") from exc

    contexts = _parse_query_result(query_result)
    if not contexts:
        raise KnowledgeBaseEmptyError("没有检索到相关资料，请补充更匹配的知识文档。")

    prompt = _build_rag_prompt(cleaned_question, contexts)
    answer = _generate_answer(settings, prompt)
    references = _deduplicate_references(contexts)

    # 为了保证演示稳定性，即使模型忘记列引用，也在回答末尾补充结构化来源。
    if references and "引用来源" not in answer and "参考来源" not in answer:
        answer = answer.rstrip() + "\n\n引用来源：\n" + "\n".join(f"- {ref}" for ref in references)

    return QueryResult(answer=answer, references=references, contexts=contexts)


def _normalize_base_url(base_url: str) -> str:
    """去掉 URL 末尾斜杠，避免拼接 API 路径时出现双斜杠。"""
    return base_url.rstrip("/")


def _ollama_model_exists(expected_model: str, installed_models: list[str]) -> bool:
    """
    判断 Ollama 模型是否存在。

    Ollama 默认 tag 是 latest，`ollama pull nomic-embed-text` 会在列表中显示为
    `nomic-embed-text:latest`，而配置里通常写 `nomic-embed-text`。
    """
    expected = expected_model.strip()
    if not expected:
        return False

    candidates = {expected}
    if ":" not in expected:
        candidates.add(f"{expected}:latest")

    return any(installed.strip() in candidates for installed in installed_models)


def _get_collection(settings: dict[str, Any]) -> Any:
    """获取或创建 ChromaDB 持久化集合。"""
    if chromadb is None:
        raise ChromaDBError("未安装 chromadb，请执行：pip install chromadb")

    rag_cfg = settings["rag"]
    chroma_path = resolve_project_path(rag_cfg["chroma_path"])
    chroma_path.mkdir(parents=True, exist_ok=True)

    try:
        client = chromadb.PersistentClient(path=str(chroma_path))
        return client.get_or_create_collection(
            name=rag_cfg["collection_name"],
            metadata={"description": "外贸销售智能工作台本地知识库"},
        )
    except Exception as exc:
        raise ChromaDBError(f"初始化 ChromaDB 失败：{exc}") from exc


def _iter_supported_files(source_dir: Path, settings: dict[str, Any]) -> list[Path]:
    """递归枚举支持的文档文件，同时排除 ChromaDB 持久化目录。"""
    chroma_path = resolve_project_path(settings["rag"]["chroma_path"]).resolve()
    supported_extensions = SUPPORTED_TEXT_EXTENSIONS | OPTIONAL_EXTENSIONS
    files: list[Path] = []

    for file_path in sorted(source_dir.rglob("*")):
        if not file_path.is_file():
            continue
        resolved_file = file_path.resolve()
        if chroma_path in resolved_file.parents:
            continue
        if file_path.suffix.lower() in supported_extensions:
            files.append(file_path)

    return files


def _read_document_text(file_path: Path) -> str:
    """根据扩展名读取文档文本。"""
    suffix = file_path.suffix.lower()

    if suffix in SUPPORTED_TEXT_EXTENSIONS:
        return _read_plain_text(file_path)
    if suffix == ".docx":
        return _read_docx(file_path)
    if suffix == ".pdf":
        return _read_pdf(file_path)

    raise DocumentIngestError(f"暂不支持的文件格式：{suffix}")


def _read_plain_text(file_path: Path) -> str:
    """读取常见文本文件，并对 HTML 做简单标签清理。"""
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    if file_path.suffix.lower() in {".html", ".htm"}:
        raw = re.sub(r"<script[\s\S]*?</script>", " ", raw, flags=re.IGNORECASE)
        raw = re.sub(r"<style[\s\S]*?</style>", " ", raw, flags=re.IGNORECASE)
        raw = re.sub(r"<[^>]+>", " ", raw)
        raw = html.unescape(raw)
    return raw


def _read_docx(file_path: Path) -> str:
    """读取 Word 文档；依赖 python-docx。"""
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentIngestError("读取 .docx 需要安装 python-docx") from exc

    try:
        document = Document(str(file_path))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    except Exception as exc:
        raise DocumentIngestError(f".docx 解析失败：{exc}") from exc


def _read_pdf(file_path: Path) -> str:
    """读取 PDF 文档；依赖 pypdf。"""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentIngestError("读取 .pdf 需要安装 pypdf") from exc

    try:
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise DocumentIngestError(f".pdf 解析失败：{exc}") from exc


def _clean_text(text: str) -> str:
    """清理多余空白，保留段落边界。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    按固定窗口切分文本。

    MVP 阶段优先保证链路稳定；后续可替换为按标题、段落或语义边界切分。
    """
    if chunk_size <= 0:
        raise DocumentIngestError("chunk_size 必须大于 0")
    if overlap < 0:
        raise DocumentIngestError("chunk_overlap 不能为负数")
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 5)

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break
        start = max(0, end - overlap)

    return chunks


def _make_chunk_id(source: str, chunk_index: int, chunk: str) -> str:
    """生成稳定切片 ID，重复入库相同内容时执行 upsert 而不是无限新增。"""
    digest = hashlib.sha256(f"{source}:{chunk_index}:{chunk}".encode("utf-8")).hexdigest()
    return digest


def _embed_text(settings: dict[str, Any], text: str) -> list[float]:
    """调用 Ollama Embedding 接口生成向量。"""
    ollama_cfg = settings["ollama"]
    base_url = _normalize_base_url(ollama_cfg["base_url"])
    timeout = int(ollama_cfg.get("embedding_timeout_seconds", 60))

    payload = {
        "model": ollama_cfg["embedding_model"],
        "prompt": text,
    }

    try:
        response = requests.post(f"{base_url}/api/embeddings", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.Timeout as exc:
        raise OllamaTimeoutError(
            f"Embedding 模型响应超时（{timeout} 秒）。建议确认模型已拉取并减少单次入库文档大小。"
        ) from exc
    except requests.ConnectionError as exc:
        raise OllamaConnectionError(f"无法连接 Ollama：{base_url}") from exc
    except requests.HTTPError as exc:
        raise OllamaModelError(f"Ollama Embedding 接口返回错误：{response.text}") from exc
    except requests.RequestException as exc:
        raise OllamaModelError(f"Ollama Embedding 请求失败：{exc}") from exc
    except ValueError as exc:
        raise OllamaModelError(f"Ollama Embedding 返回非 JSON 数据：{exc}") from exc

    embedding = data.get("embedding")
    if not isinstance(embedding, list) or not embedding:
        raise OllamaModelError("Ollama Embedding 响应缺少 embedding 字段。")

    return [float(value) for value in embedding]


def _generate_answer(settings: dict[str, Any], prompt: str) -> str:
    """调用 Ollama LLM 接口生成最终回答。"""
    ollama_cfg = settings["ollama"]
    base_url = _normalize_base_url(ollama_cfg["base_url"])
    timeout = int(ollama_cfg.get("request_timeout_seconds", 120))

    payload = {
        "model": ollama_cfg["llm_model"],
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
        },
    }

    try:
        response = requests.post(f"{base_url}/api/generate", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.Timeout as exc:
        raise OllamaTimeoutError(
            f"大模型生成超时（{timeout} 秒）。建议换用更小模型、缩短问题或提高超时时间。"
        ) from exc
    except requests.ConnectionError as exc:
        raise OllamaConnectionError(f"无法连接 Ollama：{base_url}") from exc
    except requests.HTTPError as exc:
        raise OllamaModelError(f"Ollama 生成接口返回错误：{response.text}") from exc
    except requests.RequestException as exc:
        raise OllamaModelError(f"Ollama 生成请求失败：{exc}") from exc
    except ValueError as exc:
        raise OllamaModelError(f"Ollama 生成接口返回非 JSON 数据：{exc}") from exc

    answer = data.get("response", "").strip()
    if not answer:
        raise OllamaModelError("Ollama 生成结果为空。")

    return answer


def _parse_query_result(query_result: dict[str, Any]) -> list[RetrievedContext]:
    """将 ChromaDB 原始查询结果转换为结构化上下文。"""
    documents = query_result.get("documents", [[]])[0] or []
    metadatas = query_result.get("metadatas", [[]])[0] or []
    distances = query_result.get("distances", [[]])[0] or []

    contexts: list[RetrievedContext] = []
    for index, document in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else None
        contexts.append(
            RetrievedContext(
                content=document,
                source=str(metadata.get("source", "未知来源")),
                chunk_index=int(metadata.get("chunk_index", index)),
                distance=float(distance) if distance is not None else None,
            )
        )
    return contexts


def _build_rag_prompt(question: str, contexts: list[RetrievedContext]) -> str:
    """组装传给大模型的 RAG Prompt。"""
    context_blocks = []
    for index, context in enumerate(contexts, start=1):
        context_blocks.append(
            f"[资料{index}]\n"
            f"来源：{context.source}，切片：{context.chunk_index}\n"
            f"内容：{context.content}"
        )

    references_text = "\n\n".join(context_blocks)
    return f"""
你是一个专业的外贸销售智能助手，正在帮助业务员基于企业本地知识库回答客户问题。

请严格遵守：
1. 只基于【参考资料】回答，不要编造资料中没有的信息。
2. 如果资料不足，请明确说明“当前知识库资料不足以判断”，并给出建议补充哪些资料。
3. 回答要面向外贸销售场景，表达清晰、可直接用于客户沟通。
4. 回答末尾必须列出“引用来源”，包含文件名或相对路径。

【参考资料】
{references_text}

【用户问题】
{question}

请输出中文回答：
""".strip()


def _deduplicate_references(contexts: list[RetrievedContext]) -> list[str]:
    """按检索顺序去重引用来源。"""
    references: list[str] = []
    seen: set[str] = set()
    for context in contexts:
        label = f"{context.source}（切片 {context.chunk_index}）"
        if label not in seen:
            references.append(label)
            seen.add(label)
    return references


def dump_query_result(result: QueryResult) -> str:
    """
    将查询结果转成 JSON 字符串。

    该函数主要用于调试或后续命令行工具，不被 Web UI 强依赖。
    """
    return json.dumps(
        {
            "answer": result.answer,
            "references": result.references,
            "contexts": [
                {
                    "source": context.source,
                    "chunk_index": context.chunk_index,
                    "distance": context.distance,
                    "content": context.content,
                }
                for context in result.contexts
            ],
        },
        ensure_ascii=False,
        indent=2,
    )
