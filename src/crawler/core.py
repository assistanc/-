"""
静态网页采集核心模块。

职责边界：
    - 负责请求静态网页、按 CSS 选择器抽取标题/正文、清洗文本并保存 CSV/JSON。
    - 不执行 JavaScript，不处理登录态，不绕过反爬限制。
    - 不包含 Streamlit UI 代码。
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import time
import urllib.robotparser
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from src.config import resolve_project_path


logger = logging.getLogger(__name__)


class CrawlerError(RuntimeError):
    """爬虫模块基础异常。"""


class InvalidUrlError(CrawlerError):
    """URL 不合法或协议不支持。"""


class CrawlRequestError(CrawlerError):
    """网页请求失败。"""


class CrawlParseError(CrawlerError):
    """网页解析或选择器处理失败。"""


class RobotsDeniedError(CrawlRequestError):
    """robots.txt 不允许抓取目标 URL。"""


@dataclass(frozen=True)
class CrawlRule:
    """网页抽取规则。"""

    title_selector: str = "h1"
    content_selector: str = "article, main, .content, .post-content, body"
    remove_selectors: str = "script, style, nav, footer, header, aside"
    encoding: str = ""
    content_scope: str = "selector"


@dataclass(frozen=True)
class CrawlResult:
    """单个网页采集结果。"""

    url: str
    title: str
    content: str
    content_length: int
    title_selector: str
    content_selector: str
    output_json_path: str | None = None
    output_csv_path: str | None = None


def crawl_page(
    settings: dict[str, Any],
    url: str,
    rule: CrawlRule | dict[str, Any] | None = None,
    save_result: bool = True,
) -> CrawlResult:
    """
    采集单个静态网页。

    Args:
        settings: 系统配置。
        url: 待采集 URL。
        rule: CSS 选择器规则。
        save_result: 是否保存为本地 JSON/CSV。
    """
    normalized_url = validate_url(url)
    final_rule = _normalize_rule(rule)
    html_text = _fetch_html(settings, normalized_url, final_rule.encoding)
    result = _parse_html(normalized_url, html_text, final_rule)

    if save_result:
        return save_crawl_results(settings, [result])[0]
    return result


def crawl_pages(
    settings: dict[str, Any],
    urls: list[str],
    rule: CrawlRule | dict[str, Any] | None = None,
    save_result: bool = True,
) -> list[CrawlResult]:
    """批量采集多个静态网页。"""
    results: list[CrawlResult] = []
    errors: list[str] = []

    for url in urls:
        try:
            results.append(crawl_page(settings, url, rule=rule, save_result=False))
        except CrawlerError as exc:
            errors.append(f"{url}：{exc}")

    if not results:
        detail = "；".join(errors) if errors else "没有可采集的 URL"
        raise CrawlerError(f"批量采集失败：{detail}")

    if save_result:
        return save_crawl_results(settings, results)
    return results


def save_crawl_results(settings: dict[str, Any], results: list[CrawlResult]) -> list[CrawlResult]:
    """保存采集结果为 JSON 和 CSV。"""
    output_dir = resolve_project_path(settings.get("crawler", {}).get("output_dir", "outputs/crawler"))
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"crawl_{timestamp}.json"
    csv_path = output_dir / f"crawl_{timestamp}.csv"

    payload = [asdict(result) for result in results]
    for item in payload:
        item["output_json_path"] = str(json_path)
        item["output_csv_path"] = str(csv_path)

    try:
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "url",
                    "title",
                    "content",
                    "content_length",
                    "title_selector",
                    "content_selector",
                    "output_json_path",
                    "output_csv_path",
                ],
            )
            writer.writeheader()
            writer.writerows(payload)
    except OSError as exc:
        raise CrawlParseError(f"保存采集结果失败：{exc}") from exc

    return [
        CrawlResult(
            url=result.url,
            title=result.title,
            content=result.content,
            content_length=result.content_length,
            title_selector=result.title_selector,
            content_selector=result.content_selector,
            output_json_path=str(json_path),
            output_csv_path=str(csv_path),
        )
        for result in results
    ]


def results_to_records(results: list[CrawlResult]) -> list[dict[str, Any]]:
    """将采集结果转换为适合 DataFrame 展示的字典列表。"""
    return [
        {
            "url": result.url,
            "title": result.title,
            "content_preview": result.content[:300] + ("..." if len(result.content) > 300 else ""),
            "content_length": result.content_length,
            "output_json_path": result.output_json_path or "",
            "output_csv_path": result.output_csv_path or "",
        }
        for result in results
    ]


def validate_url(url: str) -> str:
    """校验 URL，只允许 http/https。"""
    normalized_url = url.strip()
    if not normalized_url:
        raise InvalidUrlError("URL 不能为空。")

    parsed = urlparse(normalized_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise InvalidUrlError("URL 必须是完整的 http 或 https 地址。")

    return normalized_url


def _validate_url(url: str) -> str:
    """兼容旧的内部调用名称。"""
    return validate_url(url)


def _normalize_rule(rule: CrawlRule | dict[str, Any] | None) -> CrawlRule:
    """将 UI 输入或默认值转换为 CrawlRule。"""
    if rule is None:
        return CrawlRule()
    if isinstance(rule, CrawlRule):
        return rule
    if isinstance(rule, dict):
        return CrawlRule(
            title_selector=str(rule.get("title_selector") or "h1").strip() or "h1",
            content_selector=str(
                rule.get("content_selector") or "article, main, .content, .post-content, body"
            ).strip()
            or "article, main, .content, .post-content, body",
            remove_selectors=str(rule.get("remove_selectors") or "script, style, nav, footer, header, aside").strip(),
            encoding=str(rule.get("encoding") or "").strip(),
            content_scope=str(rule.get("content_scope") or "selector").strip() or "selector",
        )
    raise CrawlParseError("采集规则格式错误。")


def _fetch_html(settings: dict[str, Any], url: str, encoding: str = "") -> str:
    """请求网页 HTML。"""
    crawler_cfg = settings.get("crawler", {})
    timeout = _get_request_timeout_seconds(crawler_cfg)
    max_retries = max(0, int(crawler_cfg.get("max_retries", 2)))
    retry_delay_seconds = max(0.0, float(crawler_cfg.get("retry_delay_seconds", 1)))
    user_agent = _get_user_agent(crawler_cfg)
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    if bool(crawler_cfg.get("respect_robots_txt", True)):
        _ensure_robots_allowed(url, user_agent=user_agent, timeout=timeout)

    last_error: CrawlRequestError | None = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return _decode_response_text(response, encoding)
        except requests.Timeout as exc:
            last_error = CrawlRequestError(f"请求超时（{timeout} 秒）：{url}")
            logger.warning("网页请求超时：url=%s attempt=%s timeout=%s", url, attempt + 1, timeout)
            last_error.__cause__ = exc
        except requests.ConnectionError as exc:
            last_error = CrawlRequestError(f"无法连接网页：{url}")
            logger.warning("网页连接失败：url=%s attempt=%s error=%s", url, attempt + 1, exc)
            last_error.__cause__ = exc
        except requests.HTTPError as exc:
            status_code = getattr(exc.response, "status_code", "未知")
            last_error = CrawlRequestError(f"网页返回 HTTP 错误：{status_code}")
            logger.warning("网页返回 HTTP 错误：url=%s attempt=%s status=%s", url, attempt + 1, status_code)
            last_error.__cause__ = exc
            if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in {408, 429}:
                break
        except requests.RequestException as exc:
            last_error = CrawlRequestError(f"网页请求失败：{exc}")
            logger.warning("网页请求失败：url=%s attempt=%s error=%s", url, attempt + 1, exc)
            last_error.__cause__ = exc

        if attempt < max_retries and retry_delay_seconds > 0:
            time.sleep(retry_delay_seconds)

    raise last_error or CrawlRequestError(f"网页请求失败：{url}")


def _get_request_timeout_seconds(crawler_cfg: dict[str, Any]) -> int:
    """读取抓取超时，优先使用 SCRAPER_TIMEOUT_MS 环境变量。"""
    timeout_ms = os.getenv("SCRAPER_TIMEOUT_MS", "").strip()
    if timeout_ms:
        try:
            return max(1, round(int(timeout_ms) / 1000))
        except ValueError:
            logger.warning("SCRAPER_TIMEOUT_MS 不是有效整数：%s", timeout_ms)
    return int(crawler_cfg.get("request_timeout_seconds", 20))


def _get_user_agent(crawler_cfg: dict[str, Any]) -> str:
    """读取抓取 User-Agent，优先使用 SCRAPER_USER_AGENT 环境变量。"""
    return (
        os.getenv("SCRAPER_USER_AGENT", "").strip()
        or str(
            crawler_cfg.get(
                "user_agent",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
            )
        ).strip()
    )


def _ensure_robots_allowed(url: str, user_agent: str, timeout: int) -> None:
    """读取并遵守 robots.txt；抓取不到 robots.txt 时按常见约定视为未禁止。"""
    robots_url = urljoin(url, "/robots.txt")
    parser = urllib.robotparser.RobotFileParser()
    try:
        response = requests.get(robots_url, headers={"User-Agent": user_agent}, timeout=timeout)
        if response.status_code == 404:
            return
        response.raise_for_status()
        parser.parse(response.text.splitlines())
    except requests.RequestException as exc:
        logger.warning("robots.txt 检查失败，按未声明禁止处理：robots_url=%s error=%s", robots_url, exc)
        return

    if not parser.can_fetch(user_agent, url):
        raise RobotsDeniedError(f"robots.txt 不允许当前 User-Agent 抓取：{url}")


def _decode_response_text(response: requests.Response, encoding: str = "") -> str:
    """按显式编码、页面声明和探测结果解码响应内容。"""
    if encoding:
        try:
            return response.content.decode(encoding)
        except LookupError as exc:
            raise CrawlParseError(f"网页编码无效：{encoding}") from exc
        except UnicodeDecodeError:
            return response.content.decode(encoding, errors="replace")

    candidates: list[str] = []
    content_type = response.headers.get("content-type", "")
    if "charset=" in content_type.lower() and response.encoding:
        candidates.append(response.encoding)

    candidates.append(_extract_declared_html_charset(response.content))
    if response.apparent_encoding:
        candidates.append(response.apparent_encoding)
    candidates.extend(["utf-8", "gb18030", response.encoding or ""])

    fallback_text = ""
    for candidate in _unique_encodings(candidates):
        try:
            text = response.content.decode(candidate)
        except (LookupError, UnicodeDecodeError):
            continue
        if not _looks_like_mojibake(text):
            return text
        fallback_text = fallback_text or text

    return fallback_text or response.content.decode("utf-8", errors="replace")


def _extract_declared_html_charset(content: bytes) -> str:
    """从 HTML meta 标签中提取 charset 声明。"""
    head = content[:4096].decode("ascii", errors="ignore")
    match = re.search(r"<meta[^>]+charset=[\"']?\s*([a-zA-Z0-9._:-]+)", head, flags=re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _unique_encodings(encodings: list[str]) -> list[str]:
    """保留编码候选顺序并去重。"""
    seen: set[str] = set()
    unique: list[str] = []
    for encoding in encodings:
        normalized = encoding.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(encoding.strip())
    return unique


def _looks_like_mojibake(text: str) -> bool:
    """识别 UTF-8 被误按 Latin-1/Windows-1252 解码后的常见乱码。"""
    if not text:
        return False
    mojibake_markers = text.count("Ã") + text.count("Â") + text.count("æ") + text.count("è") + text.count("å")
    return mojibake_markers >= 8 and mojibake_markers / max(len(text), 1) > 0.01


def _parse_html(url: str, html_text: str, rule: CrawlRule) -> CrawlResult:
    """解析 HTML 并抽取标题和正文。"""
    if not html_text.strip():
        raise CrawlParseError("网页 HTML 为空。")

    soup = BeautifulSoup(html_text, "html.parser")
    _remove_unwanted_nodes(soup, rule.remove_selectors)

    title = _extract_title(soup, rule.title_selector)
    content = _extract_content(soup, rule.content_selector, rule.content_scope)

    if not title:
        title = _fallback_title(soup, url)
    if not content:
        raise CrawlParseError("未抽取到正文内容，请调整正文 CSS 选择器。")

    return CrawlResult(
        url=url,
        title=title,
        content=content,
        content_length=len(content),
        title_selector=rule.title_selector,
        content_selector=rule.content_selector,
    )


def _remove_unwanted_nodes(soup: BeautifulSoup, remove_selectors: str) -> None:
    """删除导航、脚本、样式等噪声节点。"""
    for selector in _split_selectors(remove_selectors):
        try:
            for node in soup.select(selector):
                node.decompose()
        except Exception as exc:
            raise CrawlParseError(f"移除选择器无效：{selector}，原因：{exc}") from exc


def _extract_title(soup: BeautifulSoup, title_selector: str) -> str:
    """按选择器抽取标题。"""
    for selector in _split_selectors(title_selector):
        try:
            node = soup.select_one(selector)
        except Exception as exc:
            raise CrawlParseError(f"标题选择器无效：{selector}，原因：{exc}") from exc
        if node:
            text = _clean_text(node.get_text(" ", strip=True))
            if text:
                return text
    return ""


def _fallback_title(soup: BeautifulSoup, url: str) -> str:
    """标题选择器未命中时使用 title 标签或 URL 作为兜底。"""
    if soup.title and soup.title.string:
        title_text = _clean_text(soup.title.string)
        if title_text:
            return title_text
    return url


def _extract_content(soup: BeautifulSoup, content_selector: str, content_scope: str = "selector") -> str:
    """按配置的内容范围抽取正文。"""
    normalized_scope = content_scope.strip().lower()

    if normalized_scope in {"page", "page_text", "body", "整页正文"}:
        body = soup.body or soup
        return _clean_text(body.get_text("\n", strip=True))
    if normalized_scope in {"title", "标题"}:
        return _fallback_title(soup, "")
    if normalized_scope in {"list", "lists", "列表"}:
        return _extract_list_text(soup)
    if normalized_scope in {"table", "tables", "表格"}:
        return _extract_table_text(soup)

    for selector in _split_selectors(content_selector):
        try:
            nodes = soup.select(selector)
        except Exception as exc:
            raise CrawlParseError(f"正文选择器无效：{selector}，原因：{exc}") from exc
        if not nodes:
            continue

        text_parts = [_clean_text(node.get_text("\n", strip=True)) for node in nodes]
        content = "\n\n".join(part for part in text_parts if part)
        content = _clean_text(content)
        if content:
            return content
    return ""


def _extract_list_text(soup: BeautifulSoup) -> str:
    """抽取页面中的有序/无序列表文本。"""
    lines: list[str] = []
    for list_node in soup.select("ul, ol"):
        for item in list_node.select("li"):
            text = _clean_text(item.get_text(" ", strip=True))
            if text:
                lines.append(f"- {text}")
    return _clean_text("\n".join(lines))


def _extract_table_text(soup: BeautifulSoup) -> str:
    """抽取页面表格文本，以制表符和换行保留行列关系。"""
    table_blocks: list[str] = []
    for table in soup.select("table"):
        row_lines: list[str] = []
        for row in table.select("tr"):
            cells = [_clean_text(cell.get_text(" ", strip=True)) for cell in row.select("th, td")]
            cells = [cell for cell in cells if cell]
            if cells:
                row_lines.append("\t".join(cells))
        if row_lines:
            table_blocks.append("\n".join(row_lines))
    return _clean_table_text("\n\n".join(table_blocks))


def _split_selectors(selectors: str) -> list[str]:
    """
    拆分 CSS 选择器。

    这里支持简单逗号分隔选择器，满足 MVP 表单配置需求。
    """
    return [selector.strip() for selector in selectors.split(",") if selector.strip()]


def _clean_text(text: str) -> str:
    """清理多余空白。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_table_text(text: str) -> str:
    """清理表格文本，同时保留制表符分隔的列关系。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
