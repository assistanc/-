"""
定时网页抓取与自动总结模块。

职责边界：
    - 保存网站抓取任务配置和每次执行记录。
    - 根据固定频率或 cron 表达式判断任务是否到期。
    - 复用 crawler.core 抓取公开静态网页，并调用总结服务。
    - 不处理登录态、验证码、反爬绕过或 JavaScript 渲染；后续浏览器抓取可从 Fetcher 接口扩展。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import requests

from src.config import resolve_project_path
from src.crawler.core import (
    CrawlRequestError,
    CrawlResult,
    CrawlRule,
    CrawlerError,
    validate_url,
    crawl_page,
)


logger = logging.getLogger(__name__)

DEFAULT_TITLE_SELECTOR = "h1"
DEFAULT_CONTENT_SELECTOR = "article, main, .content, .post-content, body"
DEFAULT_REMOVE_SELECTORS = "script, style, nav, footer, header, aside"
SUPPORTED_SUMMARY_LENGTHS = {"简短", "详细", "要点式"}
MIN_INTERVAL_SECONDS = 15 * 60


class ScheduledCrawlerError(RuntimeError):
    """定时抓取模块基础异常。"""


class ScheduleValidationError(ScheduledCrawlerError):
    """任务配置或调度表达式不合法。"""


class SummaryServiceError(ScheduledCrawlerError):
    """总结服务调用失败。"""


@dataclass(frozen=True)
class ScheduledSite:
    """一个网站抓取任务配置。"""

    id: int | None
    name: str
    url: str
    frequency: str
    content_scope: str
    title_selector: str
    content_selector: str
    remove_selectors: str
    summary_language: str
    summary_length: str
    enabled: bool = True
    encoding: str = ""
    created_at: str = ""
    updated_at: str = ""
    last_run_at: str | None = None
    next_run_at: str | None = None


@dataclass(frozen=True)
class ScheduledRun:
    """一次抓取与总结执行记录。"""

    id: int | None
    site_id: int
    started_at: str
    finished_at: str | None
    status: str
    url: str
    title: str
    raw_excerpt: str
    summary: str
    content_hash: str
    error_message: str
    duplicate_of_run_id: int | None = None


@dataclass(frozen=True)
class DueRunResult:
    """批量执行到期任务后的结果。"""

    checked_count: int
    executed_count: int
    runs: list[ScheduledRun]
    errors: list[str]


class PageFetcher(Protocol):
    """网页抓取扩展点，后续可替换为 Playwright 实现。"""

    def fetch(self, settings: dict[str, Any], site: ScheduledSite) -> CrawlResult:
        """抓取并返回页面内容。"""


class StaticPageFetcher:
    """requests + BeautifulSoup 静态页面抓取实现。"""

    def fetch(self, settings: dict[str, Any], site: ScheduledSite) -> CrawlResult:
        rule = CrawlRule(
            title_selector=site.title_selector,
            content_selector=site.content_selector,
            remove_selectors=site.remove_selectors,
            encoding=site.encoding,
            content_scope=site.content_scope,
        )
        return crawl_page(settings=settings, url=site.url, rule=rule, save_result=False)


def init_storage(settings: dict[str, Any]) -> Path:
    """初始化 SQLite 存储并返回数据库路径。"""
    db_path = _get_db_path(settings)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scheduled_sites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                url TEXT NOT NULL,
                frequency TEXT NOT NULL,
                content_scope TEXT NOT NULL,
                title_selector TEXT NOT NULL,
                content_selector TEXT NOT NULL,
                remove_selectors TEXT NOT NULL,
                encoding TEXT NOT NULL DEFAULT '',
                summary_language TEXT NOT NULL DEFAULT '中文',
                summary_length TEXT NOT NULL DEFAULT '简短',
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_run_at TEXT,
                next_run_at TEXT
            );

            CREATE TABLE IF NOT EXISTS scheduled_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                site_id INTEGER NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                url TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                raw_excerpt TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                duplicate_of_run_id INTEGER,
                FOREIGN KEY (site_id) REFERENCES scheduled_sites(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_scheduled_sites_next_run
                ON scheduled_sites(enabled, next_run_at);
            CREATE INDEX IF NOT EXISTS idx_scheduled_runs_site_time
                ON scheduled_runs(site_id, started_at DESC);
            CREATE INDEX IF NOT EXISTS idx_scheduled_runs_hash
                ON scheduled_runs(site_id, content_hash);
            """
        )
    return db_path


def list_sites(settings: dict[str, Any], include_disabled: bool = True) -> list[ScheduledSite]:
    """列出网站抓取任务。"""
    init_storage(settings)
    sql = "SELECT * FROM scheduled_sites"
    params: tuple[Any, ...] = ()
    if not include_disabled:
        sql += " WHERE enabled = 1"
    sql += " ORDER BY enabled DESC, updated_at DESC, id DESC"

    with _connect(_get_db_path(settings)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_site(row) for row in rows]


def get_site(settings: dict[str, Any], site_id: int) -> ScheduledSite | None:
    """读取单个任务。"""
    init_storage(settings)
    with _connect(_get_db_path(settings)) as conn:
        row = conn.execute("SELECT * FROM scheduled_sites WHERE id = ?", (site_id,)).fetchone()
    return _row_to_site(row) if row else None


def save_site(settings: dict[str, Any], site: ScheduledSite) -> ScheduledSite:
    """新增或更新网站抓取任务。"""
    init_storage(settings)
    normalized = _normalize_site(settings, site)
    now = _now_iso()
    next_run_at = normalized.next_run_at or compute_next_run_at(normalized.frequency, now)

    with _connect(_get_db_path(settings)) as conn:
        if normalized.id:
            conn.execute(
                """
                UPDATE scheduled_sites
                SET name = ?, url = ?, frequency = ?, content_scope = ?,
                    title_selector = ?, content_selector = ?, remove_selectors = ?, encoding = ?,
                    summary_language = ?, summary_length = ?, enabled = ?,
                    updated_at = ?, next_run_at = ?
                WHERE id = ?
                """,
                (
                    normalized.name,
                    normalized.url,
                    normalized.frequency,
                    normalized.content_scope,
                    normalized.title_selector,
                    normalized.content_selector,
                    normalized.remove_selectors,
                    normalized.encoding,
                    normalized.summary_language,
                    normalized.summary_length,
                    int(normalized.enabled),
                    now,
                    next_run_at,
                    normalized.id,
                ),
            )
            site_id = normalized.id
        else:
            cursor = conn.execute(
                """
                INSERT INTO scheduled_sites (
                    name, url, frequency, content_scope, title_selector, content_selector,
                    remove_selectors, encoding, summary_language, summary_length, enabled,
                    created_at, updated_at, next_run_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.name,
                    normalized.url,
                    normalized.frequency,
                    normalized.content_scope,
                    normalized.title_selector,
                    normalized.content_selector,
                    normalized.remove_selectors,
                    normalized.encoding,
                    normalized.summary_language,
                    normalized.summary_length,
                    int(normalized.enabled),
                    now,
                    now,
                    next_run_at,
                ),
            )
            site_id = int(cursor.lastrowid)

    saved = get_site(settings, site_id)
    if saved is None:
        raise ScheduledCrawlerError("保存任务后读取失败。")
    return saved


def delete_site(settings: dict[str, Any], site_id: int) -> None:
    """删除任务及其历史记录。"""
    init_storage(settings)
    with _connect(_get_db_path(settings)) as conn:
        conn.execute("DELETE FROM scheduled_sites WHERE id = ?", (site_id,))


def list_runs(settings: dict[str, Any], site_id: int | None = None, limit: int = 50) -> list[ScheduledRun]:
    """列出历史执行记录。"""
    init_storage(settings)
    params: list[Any] = []
    sql = "SELECT * FROM scheduled_runs"
    if site_id:
        sql += " WHERE site_id = ?"
        params.append(site_id)
    sql += " ORDER BY started_at DESC, id DESC LIMIT ?"
    params.append(max(1, limit))

    with _connect(_get_db_path(settings)) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [_row_to_run(row) for row in rows]


def run_site_now(
    settings: dict[str, Any],
    site_id: int,
    fetcher: PageFetcher | None = None,
    summarizer: "SummaryService | None" = None,
) -> ScheduledRun:
    """立即执行指定任务。"""
    site = get_site(settings, site_id)
    if site is None:
        raise ScheduledCrawlerError(f"任务不存在：{site_id}")
    return _execute_site(settings, site, fetcher=fetcher, summarizer=summarizer)


def run_due_sites(
    settings: dict[str, Any],
    fetcher: PageFetcher | None = None,
    summarizer: "SummaryService | None" = None,
    now: str | None = None,
) -> DueRunResult:
    """执行所有到期任务，供 Streamlit 或命令行脚本周期调用。"""
    init_storage(settings)
    current = _parse_iso(now or _now_iso())
    due_sites = [
        site
        for site in list_sites(settings, include_disabled=False)
        if site.next_run_at is None or _parse_iso(site.next_run_at) <= current
    ]

    runs: list[ScheduledRun] = []
    errors: list[str] = []
    for site in due_sites:
        try:
            runs.append(_execute_site(settings, site, fetcher=fetcher, summarizer=summarizer))
        except Exception as exc:
            message = f"{site.name}：{exc}"
            logger.exception("到期任务执行失败：site_id=%s name=%s", site.id, site.name)
            errors.append(message)

    return DueRunResult(
        checked_count=len(due_sites),
        executed_count=len(runs),
        runs=runs,
        errors=errors,
    )


def scheduler_loop(settings: dict[str, Any], poll_seconds: int | None = None) -> None:
    """简单常驻调度循环；适合用 scripts/run_scheduled_scraper.py 启动。"""
    crawler_cfg = settings.get("scheduled_crawler", {})
    sleep_seconds = int(poll_seconds or crawler_cfg.get("scheduler_poll_seconds", 60))
    init_storage(settings)
    logger.info("定时抓取调度器已启动，检查间隔 %s 秒。", sleep_seconds)
    while True:
        result = run_due_sites(settings)
        if result.executed_count or result.errors:
            logger.info("定时抓取完成：executed=%s errors=%s", result.executed_count, len(result.errors))
        time.sleep(max(5, sleep_seconds))


def compute_next_run_at(frequency: str, from_time: str | datetime | None = None) -> str:
    """根据固定频率或 cron 表达式计算下一次运行时间。"""
    base = _parse_iso(from_time) if isinstance(from_time, str) else from_time or datetime.now()
    kind, value = _parse_frequency(frequency)
    if kind == "interval":
        return (base + timedelta(seconds=int(value))).isoformat(timespec="seconds")
    return _next_from_cron(str(value), base).isoformat(timespec="seconds")


def frequency_to_seconds(frequency: str) -> int | None:
    """固定频率返回秒数，cron 表达式返回 None。"""
    kind, value = _parse_frequency(frequency)
    return int(value) if kind == "interval" else None


class SummaryService:
    """网页内容总结服务，优先 OpenAI，未配置时回落到项目已有 Ollama。"""

    def summarize(
        self,
        settings: dict[str, Any],
        title: str,
        content: str,
        language: str = "中文",
        length: str = "简短",
    ) -> str:
        cleaned_content = _clean_text(content)
        if not cleaned_content:
            raise SummaryServiceError("待总结正文为空。")

        scheduled_cfg = settings.get("scheduled_crawler", {})
        max_chars = int(scheduled_cfg.get("summary_max_input_chars", 12000))
        prompt = _build_summary_prompt(
            title=title,
            content=cleaned_content[:max_chars],
            language=language,
            length=length,
        )

        if os.getenv("OPENAI_API_KEY", "").strip():
            return self._summarize_with_openai(settings, prompt)
        return self._summarize_with_ollama(settings, prompt)

    def _summarize_with_openai(self, settings: dict[str, Any], prompt: str) -> str:
        scheduled_cfg = settings.get("scheduled_crawler", {})
        model = os.getenv("OPENAI_MODEL", "").strip() or str(scheduled_cfg.get("openai_model", "gpt-5.4-mini"))
        timeout = int(scheduled_cfg.get("summary_timeout_seconds", settings.get("ollama", {}).get("request_timeout_seconds", 120)))
        api_key = os.getenv("OPENAI_API_KEY", "").strip()

        payload = {
            "model": model,
            "input": prompt,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                "https://api.openai.com/v1/responses",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        except requests.Timeout as exc:
            raise SummaryServiceError(f"OpenAI 总结超时（{timeout} 秒）。") from exc
        except requests.HTTPError as exc:
            raise SummaryServiceError(f"OpenAI 总结接口返回错误：{response.text}") from exc
        except requests.RequestException as exc:
            raise SummaryServiceError(f"OpenAI 总结请求失败：{exc}") from exc
        except ValueError as exc:
            raise SummaryServiceError(f"OpenAI 返回非 JSON 数据：{exc}") from exc

        text = _extract_openai_text(data)
        if not text:
            raise SummaryServiceError("OpenAI 总结结果为空。")
        return text

    def _summarize_with_ollama(self, settings: dict[str, Any], prompt: str) -> str:
        ollama_cfg = settings["ollama"]
        base_url = str(ollama_cfg["base_url"]).rstrip("/")
        timeout = int(settings.get("scheduled_crawler", {}).get("summary_timeout_seconds", ollama_cfg.get("request_timeout_seconds", 120)))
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
            raise SummaryServiceError(f"Ollama 总结超时（{timeout} 秒）。") from exc
        except requests.ConnectionError as exc:
            raise SummaryServiceError(f"无法连接 Ollama：{base_url}") from exc
        except requests.HTTPError as exc:
            raise SummaryServiceError(f"Ollama 总结接口返回错误：{response.text}") from exc
        except requests.RequestException as exc:
            raise SummaryServiceError(f"Ollama 总结请求失败：{exc}") from exc
        except ValueError as exc:
            raise SummaryServiceError(f"Ollama 返回非 JSON 数据：{exc}") from exc

        summary = str(data.get("response", "")).strip()
        if not summary:
            raise SummaryServiceError("Ollama 总结结果为空。")
        return summary


def _execute_site(
    settings: dict[str, Any],
    site: ScheduledSite,
    fetcher: PageFetcher | None = None,
    summarizer: SummaryService | None = None,
) -> ScheduledRun:
    """执行单个任务并保存执行记录。"""
    if site.id is None:
        raise ScheduledCrawlerError("任务 ID 不能为空。")

    start = _now_iso()
    fetcher = fetcher or StaticPageFetcher()
    summarizer = summarizer or SummaryService()

    try:
        result = fetcher.fetch(settings, site)
        content_hash = _hash_content(result.title, result.content)
        duplicate_run = _find_duplicate_run(settings, site.id, content_hash)
        if duplicate_run:
            run = _insert_run(
                settings=settings,
                site_id=site.id,
                started_at=start,
                status="duplicate",
                url=site.url,
                title=result.title,
                raw_excerpt=_excerpt(result.content),
                summary=duplicate_run.summary,
                content_hash=content_hash,
                error_message="内容与历史记录完全相同，未重复生成总结。",
                duplicate_of_run_id=duplicate_run.id,
            )
        else:
            summary = summarizer.summarize(
                settings=settings,
                title=result.title,
                content=result.content,
                language=site.summary_language,
                length=site.summary_length,
            )
            run = _insert_run(
                settings=settings,
                site_id=site.id,
                started_at=start,
                status="success",
                url=site.url,
                title=result.title,
                raw_excerpt=_excerpt(result.content),
                summary=summary,
                content_hash=content_hash,
                error_message="",
            )
        logger.info("网站抓取任务执行完成：site_id=%s status=%s", site.id, run.status)
    except (CrawlerError, SummaryServiceError, ScheduledCrawlerError) as exc:
        run = _insert_run(
            settings=settings,
            site_id=site.id,
            started_at=start,
            status="failed",
            url=site.url,
            title="",
            raw_excerpt="",
            summary="",
            content_hash="",
            error_message=str(exc),
        )
        logger.warning("网站抓取任务执行失败：site_id=%s error=%s", site.id, exc)
    except Exception as exc:
        run = _insert_run(
            settings=settings,
            site_id=site.id,
            started_at=start,
            status="failed",
            url=site.url,
            title="",
            raw_excerpt="",
            summary="",
            content_hash="",
            error_message=f"未预期错误：{exc}",
        )
        logger.exception("网站抓取任务出现未预期错误：site_id=%s", site.id)

    next_run_at = compute_next_run_at(site.frequency, _now_iso())
    _update_site_after_run(settings, site.id, last_run_at=start, next_run_at=next_run_at)
    return run


def _normalize_site(settings: dict[str, Any], site: ScheduledSite) -> ScheduledSite:
    """清理并校验任务配置。"""
    name = _clean_text(site.name) or "未命名抓取任务"
    url = validate_url(site.url)
    frequency = _clean_text(site.frequency)
    _validate_frequency(settings, frequency)
    summary_length = site.summary_length if site.summary_length in SUPPORTED_SUMMARY_LENGTHS else "简短"

    return ScheduledSite(
        id=site.id,
        name=name,
        url=url,
        frequency=frequency,
        content_scope=_clean_text(site.content_scope) or "selector",
        title_selector=_clean_text(site.title_selector) or DEFAULT_TITLE_SELECTOR,
        content_selector=_clean_text(site.content_selector) or DEFAULT_CONTENT_SELECTOR,
        remove_selectors=_clean_text(site.remove_selectors) or DEFAULT_REMOVE_SELECTORS,
        encoding=_clean_text(site.encoding),
        summary_language=_clean_text(site.summary_language) or "中文",
        summary_length=summary_length,
        enabled=bool(site.enabled),
        created_at=site.created_at,
        updated_at=site.updated_at,
        last_run_at=site.last_run_at,
        next_run_at=site.next_run_at,
    )


def _validate_frequency(settings: dict[str, Any], frequency: str) -> None:
    """校验频率表达式并阻止过高抓取频率。"""
    if not frequency:
        raise ScheduleValidationError("抓取频率不能为空。")
    seconds = frequency_to_seconds(frequency)
    min_seconds = int(settings.get("scheduled_crawler", {}).get("min_interval_seconds", MIN_INTERVAL_SECONDS))
    if seconds is not None and seconds < min_seconds:
        raise ScheduleValidationError(f"抓取频率过高，最小间隔为 {min_seconds // 60} 分钟。")
    if seconds is None:
        next_one = compute_next_run_at(frequency, datetime.now())
        next_two = compute_next_run_at(frequency, next_one)
        delta = (_parse_iso(next_two) - _parse_iso(next_one)).total_seconds()
        if delta < min_seconds:
            raise ScheduleValidationError(f"cron 表达式过于频繁，最小间隔为 {min_seconds // 60} 分钟。")


def _parse_frequency(frequency: str) -> tuple[str, int | str]:
    normalized = frequency.strip().lower()
    fixed = {
        "每小时": 3600,
        "hourly": 3600,
        "每天": 86400,
        "daily": 86400,
        "每周": 7 * 86400,
        "weekly": 7 * 86400,
    }
    if normalized in fixed:
        return "interval", fixed[normalized]

    match = re.fullmatch(r"every\s+(\d+)\s+(minute|minutes|hour|hours|day|days|week|weeks)", normalized)
    if match:
        count = int(match.group(1))
        unit = match.group(2)
        multipliers = {
            "minute": 60,
            "minutes": 60,
            "hour": 3600,
            "hours": 3600,
            "day": 86400,
            "days": 86400,
            "week": 7 * 86400,
            "weeks": 7 * 86400,
        }
        return "interval", count * multipliers[unit]

    if _looks_like_cron(normalized):
        return "cron", normalized

    raise ScheduleValidationError("抓取频率必须是每小时、每天、每周、every N hours，或 5 段 cron 表达式。")


def _looks_like_cron(expression: str) -> bool:
    parts = expression.split()
    if len(parts) != 5:
        return False
    ranges = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]
    return all(_cron_field_valid(part, low, high) for part, (low, high) in zip(parts, ranges))


def _cron_field_valid(field: str, low: int, high: int) -> bool:
    for item in field.split(","):
        if not item:
            return False
        base = item
        if "/" in item:
            base, step = item.split("/", 1)
            if not step.isdigit() or int(step) <= 0:
                return False
        if base == "*":
            continue
        if "-" in base:
            start, end = base.split("-", 1)
            if not start.isdigit() or not end.isdigit():
                return False
            if not (low <= int(start) <= int(end) <= high):
                return False
            continue
        if not base.isdigit() or not (low <= int(base) <= high):
            return False
    return True


def _next_from_cron(expression: str, base: datetime) -> datetime:
    """计算下一次 cron 运行时间；支持 5 段常见表达式。"""
    minute_expr, hour_expr, day_expr, month_expr, weekday_expr = expression.split()
    minute_values = _expand_cron_field(minute_expr, 0, 59)
    hour_values = _expand_cron_field(hour_expr, 0, 23)
    day_values = _expand_cron_field(day_expr, 1, 31)
    month_values = _expand_cron_field(month_expr, 1, 12)
    weekday_values = _expand_cron_field(weekday_expr, 0, 6)

    candidate = (base + timedelta(minutes=1)).replace(second=0, microsecond=0)
    end = candidate + timedelta(days=366)
    while candidate <= end:
        weekday = (candidate.weekday() + 1) % 7
        if (
            candidate.minute in minute_values
            and candidate.hour in hour_values
            and candidate.day in day_values
            and candidate.month in month_values
            and weekday in weekday_values
        ):
            return candidate
        candidate += timedelta(minutes=1)
    raise ScheduleValidationError("无法在一年内计算 cron 的下一次运行时间。")


def _expand_cron_field(field: str, low: int, high: int) -> set[int]:
    values: set[int] = set()
    for item in field.split(","):
        base = item
        step = 1
        if "/" in item:
            base, step_text = item.split("/", 1)
            step = int(step_text)
        if base == "*":
            start, end = low, high
        elif "-" in base:
            start_text, end_text = base.split("-", 1)
            start, end = int(start_text), int(end_text)
        else:
            start = end = int(base)
        values.update(range(start, end + 1, step))
    return values


def _insert_run(
    settings: dict[str, Any],
    site_id: int,
    started_at: str,
    status: str,
    url: str,
    title: str,
    raw_excerpt: str,
    summary: str,
    content_hash: str,
    error_message: str,
    duplicate_of_run_id: int | None = None,
) -> ScheduledRun:
    finished_at = _now_iso()
    with _connect(_get_db_path(settings)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scheduled_runs (
                site_id, started_at, finished_at, status, url, title, raw_excerpt,
                summary, content_hash, error_message, duplicate_of_run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                site_id,
                started_at,
                finished_at,
                status,
                url,
                title,
                raw_excerpt,
                summary,
                content_hash,
                error_message,
                duplicate_of_run_id,
            ),
        )
        run_id = int(cursor.lastrowid)
        row = conn.execute("SELECT * FROM scheduled_runs WHERE id = ?", (run_id,)).fetchone()
    return _row_to_run(row)


def _find_duplicate_run(settings: dict[str, Any], site_id: int, content_hash: str) -> ScheduledRun | None:
    if not content_hash:
        return None
    with _connect(_get_db_path(settings)) as conn:
        row = conn.execute(
            """
            SELECT * FROM scheduled_runs
            WHERE site_id = ? AND content_hash = ? AND status IN ('success', 'duplicate')
            ORDER BY started_at DESC, id DESC
            LIMIT 1
            """,
            (site_id, content_hash),
        ).fetchone()
    return _row_to_run(row) if row else None


def _update_site_after_run(settings: dict[str, Any], site_id: int, last_run_at: str, next_run_at: str) -> None:
    with _connect(_get_db_path(settings)) as conn:
        conn.execute(
            """
            UPDATE scheduled_sites
            SET last_run_at = ?, next_run_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (last_run_at, next_run_at, _now_iso(), site_id),
        )


def _build_summary_prompt(title: str, content: str, language: str, length: str) -> str:
    length_instruction = {
        "简短": "用 1-2 段输出，保留最重要结论。",
        "详细": "输出较详细总结，包含背景、关键事实、可能的销售启发。",
        "要点式": "用项目符号输出，突出可执行要点。",
    }.get(length, "用 1-2 段输出，保留最重要结论。")

    return f"""
你是一名外贸销售信息分析助手。请基于网页正文进行客观总结，不要编造正文中没有的信息。

输出语言：{language}
总结长度：{length}
输出要求：{length_instruction}

【网页标题】
{title or "无标题"}

【网页正文】
{content}
""".strip()


def _extract_openai_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"].strip()

    output = data.get("output", [])
    parts: list[str] = []
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content", [])
            if not isinstance(content, list):
                continue
            for content_item in content:
                if not isinstance(content_item, dict):
                    continue
                text = content_item.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "\n".join(part.strip() for part in parts if part.strip()).strip()


def _get_db_path(settings: dict[str, Any]) -> Path:
    path = settings.get("scheduled_crawler", {}).get("db_path", "data/scheduled_crawler.sqlite3")
    return resolve_project_path(path)


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _row_to_site(row: sqlite3.Row) -> ScheduledSite:
    return ScheduledSite(
        id=int(row["id"]),
        name=str(row["name"]),
        url=str(row["url"]),
        frequency=str(row["frequency"]),
        content_scope=str(row["content_scope"]),
        title_selector=str(row["title_selector"]),
        content_selector=str(row["content_selector"]),
        remove_selectors=str(row["remove_selectors"]),
        encoding=str(row["encoding"]),
        summary_language=str(row["summary_language"]),
        summary_length=str(row["summary_length"]),
        enabled=bool(row["enabled"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        last_run_at=row["last_run_at"],
        next_run_at=row["next_run_at"],
    )


def _row_to_run(row: sqlite3.Row) -> ScheduledRun:
    return ScheduledRun(
        id=int(row["id"]) if row["id"] is not None else None,
        site_id=int(row["site_id"]),
        started_at=str(row["started_at"]),
        finished_at=row["finished_at"],
        status=str(row["status"]),
        url=str(row["url"]),
        title=str(row["title"]),
        raw_excerpt=str(row["raw_excerpt"]),
        summary=str(row["summary"]),
        content_hash=str(row["content_hash"]),
        error_message=str(row["error_message"]),
        duplicate_of_run_id=row["duplicate_of_run_id"],
    )


def _hash_content(title: str, content: str) -> str:
    normalized = _clean_text(f"{title}\n\n{content}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _excerpt(content: str, limit: int = 1200) -> str:
    cleaned = _clean_text(content)
    return cleaned[:limit]


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_iso(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")
