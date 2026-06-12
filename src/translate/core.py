"""
智能翻译核心模块。

职责边界：
    - 负责读取术语表、读取待翻译文本/文件、调用 Ollama 翻译、校验术语一致性和导出结果。
    - 不包含 Streamlit UI 代码，便于后续被 API、批处理任务或命令行工具复用。
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from src.config import resolve_project_path


SUPPORTED_TRANSLATION_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".docx", ".pdf"}


class TranslationError(RuntimeError):
    """翻译模块基础异常。"""


class GlossaryError(TranslationError):
    """术语表读取或格式错误。"""


class TranslationFileError(TranslationError):
    """待翻译文件读取失败。"""


class TranslationTimeoutError(TranslationError):
    """本地大模型翻译超时。"""


class TranslationModelError(TranslationError):
    """Ollama 翻译接口异常、模型不存在或返回内容异常。"""


@dataclass(frozen=True)
class GlossaryTerm:
    """术语表中的一条固定译法。"""

    source: str
    target: str
    note: str = ""


@dataclass(frozen=True)
class MatchedGlossaryTerm:
    """本次翻译文本中命中的术语。"""

    source: str
    target: str
    note: str
    expected_text: str


@dataclass(frozen=True)
class TranslationResult:
    """一次翻译任务的结构化结果。"""

    original_text: str
    translated_text: str
    target_language: str
    source_name: str
    glossary_terms: list[MatchedGlossaryTerm]
    output_json_path: str | None = None
    output_txt_path: str | None = None


def load_glossary(settings: dict[str, Any], glossary_path: str | Path | None = None) -> list[GlossaryTerm]:
    """
    读取本地术语表。

    支持格式：
        - CSV：必须包含 source、target 两列，可选 note 列。
        - JSON：支持 [{"source": "...", "target": "..."}] 或 {"原词": "译法"}。
    """
    configured_path = glossary_path or settings.get("translate", {}).get("glossary_path")
    if not configured_path:
        return []

    path = Path(configured_path)
    if not path.is_absolute():
        path = resolve_project_path(path)

    if not path.exists():
        raise GlossaryError(f"术语表不存在：{path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_glossary_csv(path)
    if suffix == ".json":
        return _load_glossary_json(path)

    raise GlossaryError(f"不支持的术语表格式：{suffix}。请使用 CSV 或 JSON。")


def translate_text(
    settings: dict[str, Any],
    text: str,
    target_language: str,
    glossary_path: str | Path | None = None,
    source_name: str = "文本输入",
    save_result: bool = False,
) -> TranslationResult:
    """
    翻译一段文本，并根据术语表约束专有名词译法。

    Args:
        settings: 系统配置。
        text: 原文。
        target_language: 目标语言，例如 English、Spanish、中文。
        glossary_path: 可选术语表路径；不传则使用配置文件中的默认术语表。
        source_name: 原文来源名称，用于导出文件命名。
        save_result: 是否自动导出 JSON/TXT。
    """
    cleaned_text = _clean_text(text)
    if not cleaned_text:
        raise TranslationError("待翻译文本不能为空。")

    max_text_length = int(settings.get("translate", {}).get("max_text_length", 12000))
    if len(cleaned_text) > max_text_length:
        raise TranslationError(f"单次翻译文本过长：{len(cleaned_text)} 字符，当前限制为 {max_text_length} 字符。")

    glossary_terms = load_glossary(settings, glossary_path)
    matched_terms = _match_glossary_terms(cleaned_text, target_language, glossary_terms)
    prompt = _build_translation_prompt(cleaned_text, target_language, matched_terms)
    translated_text = _call_ollama_generate(settings, prompt)
    translated_text = _strip_model_wrapping(translated_text)

    missing_terms = _find_missing_expected_terms(translated_text, matched_terms)
    if missing_terms:
        correction_prompt = _build_glossary_correction_prompt(
            original_text=cleaned_text,
            current_translation=translated_text,
            target_language=target_language,
            missing_terms=missing_terms,
        )
        translated_text = _strip_model_wrapping(_call_ollama_generate(settings, correction_prompt))

    result = TranslationResult(
        original_text=cleaned_text,
        translated_text=translated_text,
        target_language=target_language,
        source_name=source_name,
        glossary_terms=matched_terms,
    )

    if save_result:
        return save_translation_result(settings, result)
    return result


def translate_file(
    settings: dict[str, Any],
    file_path: str | Path,
    target_language: str,
    glossary_path: str | Path | None = None,
    save_result: bool = True,
) -> TranslationResult:
    """
    读取本地文件并翻译。

    MVP 阶段聚焦纯文本抽取，支持 txt/md/csv/json/html/docx/pdf。
    """
    path = Path(file_path)
    if not path.exists():
        raise TranslationFileError(f"待翻译文件不存在：{path}")
    if path.suffix.lower() not in SUPPORTED_TRANSLATION_EXTENSIONS:
        raise TranslationFileError(f"暂不支持该文件类型：{path.suffix}")

    text = read_text_from_file(path)
    return translate_text(
        settings=settings,
        text=text,
        target_language=target_language,
        glossary_path=glossary_path,
        source_name=path.name,
        save_result=save_result,
    )


def read_text_from_file(file_path: str | Path) -> str:
    """从本地文件中抽取文本。"""
    path = Path(file_path)
    suffix = path.suffix.lower()

    try:
        if suffix in {".txt", ".md", ".csv", ".json"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if suffix in {".html", ".htm"}:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            return _html_to_text(raw)
        if suffix == ".docx":
            return _read_docx(path)
        if suffix == ".pdf":
            return _read_pdf(path)
    except OSError as exc:
        raise TranslationFileError(f"读取文件失败：{path}，原因：{exc}") from exc

    raise TranslationFileError(f"暂不支持该文件类型：{suffix}")


def save_translation_result(settings: dict[str, Any], result: TranslationResult) -> TranslationResult:
    """将翻译结果导出为 JSON 和 TXT 文件。"""
    output_dir = resolve_project_path(settings.get("translate", {}).get("output_dir", "outputs/translations"))
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = _safe_filename(Path(result.source_name).stem or "translation")
    json_path = output_dir / f"{timestamp}_{safe_name}.json"
    txt_path = output_dir / f"{timestamp}_{safe_name}.txt"

    payload = asdict(result)
    payload["output_json_path"] = str(json_path)
    payload["output_txt_path"] = str(txt_path)

    try:
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        txt_path.write_text(
            "【原文】\n"
            f"{result.original_text}\n\n"
            "【译文】\n"
            f"{result.translated_text}\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise TranslationFileError(f"导出翻译结果失败：{exc}") from exc

    return TranslationResult(
        original_text=result.original_text,
        translated_text=result.translated_text,
        target_language=result.target_language,
        source_name=result.source_name,
        glossary_terms=result.glossary_terms,
        output_json_path=str(json_path),
        output_txt_path=str(txt_path),
    )


def _load_glossary_csv(path: Path) -> list[GlossaryTerm]:
    """读取 CSV 术语表。"""
    terms: list[GlossaryTerm] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                raise GlossaryError(f"术语表为空：{path}")

            normalized_fields = {field.strip().lower() for field in reader.fieldnames}
            if "source" not in normalized_fields or "target" not in normalized_fields:
                raise GlossaryError("CSV 术语表必须包含 source 和 target 列。")

            for row in reader:
                source = (row.get("source") or "").strip()
                target = (row.get("target") or "").strip()
                note = (row.get("note") or "").strip()
                if source and target:
                    terms.append(GlossaryTerm(source=source, target=target, note=note))
    except OSError as exc:
        raise GlossaryError(f"读取术语表失败：{path}，原因：{exc}") from exc

    return terms


def _load_glossary_json(path: Path) -> list[GlossaryTerm]:
    """读取 JSON 术语表。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GlossaryError(f"JSON 术语表格式错误：{path}，原因：{exc}") from exc
    except OSError as exc:
        raise GlossaryError(f"读取术语表失败：{path}，原因：{exc}") from exc

    terms: list[GlossaryTerm] = []
    if isinstance(payload, dict):
        for source, target in payload.items():
            source_text = str(source).strip()
            target_text = str(target).strip()
            if source_text and target_text:
                terms.append(GlossaryTerm(source=source_text, target=target_text))
        return terms

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            target = str(item.get("target", "")).strip()
            note = str(item.get("note", "")).strip()
            if source and target:
                terms.append(GlossaryTerm(source=source, target=target, note=note))
        return terms

    raise GlossaryError("JSON 术语表必须是对象或对象数组。")


def _match_glossary_terms(
    text: str,
    target_language: str,
    glossary_terms: list[GlossaryTerm],
) -> list[MatchedGlossaryTerm]:
    """找出原文中出现的术语，并计算本次翻译应强制出现的译法。"""
    matched: list[MatchedGlossaryTerm] = []
    text_lower = text.lower()
    target_is_chinese = _is_chinese_target_language(target_language)

    for term in glossary_terms:
        source_hit = term.source in text
        target_hit = term.target.lower() in text_lower
        if not source_hit and not target_hit:
            continue

        expected_text = term.source if target_is_chinese and target_hit else term.target
        matched.append(
            MatchedGlossaryTerm(
                source=term.source,
                target=term.target,
                note=term.note,
                expected_text=expected_text,
            )
        )

    return matched


def _build_translation_prompt(
    text: str,
    target_language: str,
    glossary_terms: list[MatchedGlossaryTerm],
) -> str:
    """构建翻译 Prompt。"""
    glossary_block = _format_glossary_terms(glossary_terms)
    return f"""
你是一名专业外贸销售翻译，擅长产品资料、询盘、报价、邮件和营销文案翻译。

目标语言：{target_language}

请严格遵守：
1. 只输出译文，不要输出解释、标题、代码块或额外说明。
2. 保留原文中的数字、型号、货币、百分比、邮箱、网址和段落结构。
3. 术语表中的专有名词必须使用指定译法，不能自行改写。
4. 语气要符合外贸销售场景，专业、自然、可直接发给客户。

【术语表】
{glossary_block}

【原文】
{text}
""".strip()


def _build_glossary_correction_prompt(
    original_text: str,
    current_translation: str,
    target_language: str,
    missing_terms: list[MatchedGlossaryTerm],
) -> str:
    """当模型漏用术语时，构建二次修正 Prompt。"""
    glossary_block = _format_glossary_terms(missing_terms)
    return f"""
下面是一段翻译结果，但其中部分专有术语没有按术语表固定译法输出。

目标语言：{target_language}

请在保持原意和段落结构的前提下，只修正术语译法。只输出修正后的完整译文，不要解释。

【必须修正的术语】
{glossary_block}

【原文】
{original_text}

【当前译文】
{current_translation}
""".strip()


def _format_glossary_terms(glossary_terms: list[MatchedGlossaryTerm]) -> str:
    """将命中的术语格式化给大模型。"""
    if not glossary_terms:
        return "本次文本未命中术语表。"

    lines = []
    for term in glossary_terms:
        note = f"，备注：{term.note}" if term.note else ""
        lines.append(f"- {term.source} => {term.expected_text}{note}")
    return "\n".join(lines)


def _find_missing_expected_terms(
    translated_text: str,
    matched_terms: list[MatchedGlossaryTerm],
) -> list[MatchedGlossaryTerm]:
    """检查译文中是否缺少应该出现的固定术语。"""
    normalized_translation = translated_text.lower()
    missing_terms: list[MatchedGlossaryTerm] = []

    for term in matched_terms:
        expected = term.expected_text.strip()
        if expected and expected.lower() not in normalized_translation:
            missing_terms.append(term)

    return missing_terms


def _call_ollama_generate(settings: dict[str, Any], prompt: str) -> str:
    """调用 Ollama 生成接口。"""
    ollama_cfg = settings["ollama"]
    base_url = str(ollama_cfg["base_url"]).rstrip("/")
    timeout = int(ollama_cfg.get("request_timeout_seconds", 120))

    payload = {
        "model": ollama_cfg["llm_model"],
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
        },
    }

    try:
        response = requests.post(f"{base_url}/api/generate", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.Timeout as exc:
        raise TranslationTimeoutError(
            f"Ollama 翻译超时（{timeout} 秒）。建议换用更小模型、缩短文本或调大超时时间。"
        ) from exc
    except requests.ConnectionError as exc:
        raise TranslationModelError(f"无法连接 Ollama：{base_url}") from exc
    except requests.HTTPError as exc:
        raise TranslationModelError(f"Ollama 生成接口返回错误：{response.text}") from exc
    except requests.RequestException as exc:
        raise TranslationModelError(f"Ollama 翻译请求失败：{exc}") from exc
    except ValueError as exc:
        raise TranslationModelError(f"Ollama 返回非 JSON 数据：{exc}") from exc

    translated_text = str(data.get("response", "")).strip()
    if not translated_text:
        raise TranslationModelError("Ollama 翻译结果为空。")

    return translated_text


def _read_docx(path: Path) -> str:
    """读取 Word 文档文本。"""
    try:
        from docx import Document
    except ImportError as exc:
        raise TranslationFileError("读取 .docx 需要安装 python-docx") from exc

    try:
        document = Document(str(path))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    except Exception as exc:
        raise TranslationFileError(f".docx 解析失败：{exc}") from exc


def _read_pdf(path: Path) -> str:
    """读取 PDF 文档文本。"""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise TranslationFileError("读取 .pdf 需要安装 pypdf") from exc

    try:
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise TranslationFileError(f".pdf 解析失败：{exc}") from exc


def _html_to_text(raw_html: str) -> str:
    """将 HTML 文本做轻量清洗。"""
    cleaned = re.sub(r"<script[\s\S]*?</script>", " ", raw_html, flags=re.IGNORECASE)
    cleaned = re.sub(r"<style[\s\S]*?</style>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return _clean_text(cleaned)


def _clean_text(text: str) -> str:
    """清理多余空白，保留基本段落结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_model_wrapping(text: str) -> str:
    """去掉模型偶尔输出的代码块包裹。"""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
    return stripped.strip()


def _is_chinese_target_language(target_language: str) -> bool:
    """判断目标语言是否为中文。"""
    normalized = target_language.strip().lower()
    return normalized in {"chinese", "zh", "zh-cn", "中文", "简体中文", "繁体中文"}


def _safe_filename(name: str) -> str:
    """清理导出文件名中的非法字符。"""
    safe_name = re.sub(r'[<>:"/\\|?*\s]+', "_", name).strip("_")
    return safe_name or "translation"

