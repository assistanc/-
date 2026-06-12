from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from src.crawler.core import CrawlResult, CrawlRule, InvalidUrlError, _parse_html, validate_url
from src.crawler.scheduled import (
    ScheduledSite,
    SummaryService,
    compute_next_run_at,
    init_storage,
    list_runs,
    run_due_sites,
    save_site,
)


def make_settings(temp_dir: Path) -> dict:
    return {
        "ollama": {
            "base_url": "http://localhost:11434",
            "llm_model": "qwen2.5:7b",
            "embedding_model": "nomic-embed-text",
            "request_timeout_seconds": 5,
            "embedding_timeout_seconds": 5,
        },
        "rag": {
            "chroma_path": str(temp_dir / "chroma_db"),
            "collection_name": "test_collection",
            "data_dir": str(temp_dir),
        },
        "crawler": {
            "output_dir": str(temp_dir / "crawler"),
            "request_timeout_seconds": 5,
            "respect_robots_txt": False,
        },
        "scheduled_crawler": {
            "db_path": str(temp_dir / "scheduled.sqlite3"),
            "min_interval_seconds": 900,
            "summary_timeout_seconds": 5,
            "summary_max_input_chars": 12000,
        },
    }


class UrlValidationTests(unittest.TestCase):
    def test_validate_url_accepts_http_and_https(self) -> None:
        self.assertEqual(validate_url(" https://example.com/a "), "https://example.com/a")
        self.assertEqual(validate_url("http://example.com"), "http://example.com")

    def test_validate_url_rejects_invalid_values(self) -> None:
        for url in ["", "example.com", "ftp://example.com", "javascript:alert(1)"]:
            with self.subTest(url=url):
                with self.assertRaises(InvalidUrlError):
                    validate_url(url)


class ContentExtractionTests(unittest.TestCase):
    def test_extracts_selector_content_and_removes_noise(self) -> None:
        html = """
        <html><head><title>Fallback</title><script>bad()</script></head>
        <body><nav>menu</nav><main><h1>Product News</h1><p>Useful content.</p></main></body></html>
        """
        result = _parse_html(
            "https://example.com",
            html,
            CrawlRule(title_selector="h1", content_selector="main", remove_selectors="script, nav"),
        )
        self.assertEqual(result.title, "Product News")
        self.assertIn("Useful content.", result.content)
        self.assertNotIn("menu", result.content)

    def test_extracts_table_scope(self) -> None:
        html = """
        <html><body><h1>Specs</h1><table><tr><th>Model</th><th>MOQ</th></tr>
        <tr><td>A1</td><td>100</td></tr></table></body></html>
        """
        result = _parse_html(
            "https://example.com",
            html,
            CrawlRule(content_scope="tables", content_selector="body"),
        )
        self.assertIn("Model\tMOQ", result.content)
        self.assertIn("A1\t100", result.content)


class SummaryServiceTests(unittest.TestCase):
    def test_openai_summary_service_uses_mock_response(self) -> None:
        settings = make_settings(Path(tempfile.mkdtemp()))
        service = SummaryService()

        class Response:
            text = "{}"

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"output_text": "这是总结。"}

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("src.crawler.scheduled.requests.post", return_value=Response()) as mock_post:
                summary = service.summarize(settings, "标题", "正文内容", "中文", "简短")

        self.assertEqual(summary, "这是总结。")
        self.assertEqual(mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")


@dataclass
class FakeFetcher:
    title: str = "行业新闻"
    content: str = "公开网页正文，包含市场变化和客户需求。"

    def fetch(self, settings: dict, site: ScheduledSite) -> CrawlResult:
        return CrawlResult(
            url=site.url,
            title=self.title,
            content=self.content,
            content_length=len(self.content),
            title_selector=site.title_selector,
            content_selector=site.content_selector,
        )


class FakeSummarizer:
    def summarize(self, settings: dict, title: str, content: str, language: str = "中文", length: str = "简短") -> str:
        return f"{language}-{length}-{title}-总结"


class ScheduledExecutionTests(unittest.TestCase):
    def test_due_task_executes_and_duplicate_is_not_resummarized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            init_storage(settings)
            site = save_site(
                settings,
                ScheduledSite(
                    id=None,
                    name="测试任务",
                    url="https://example.com/news",
                    frequency="每小时",
                    content_scope="selector",
                    title_selector="h1",
                    content_selector="main",
                    remove_selectors="script, style",
                    summary_language="中文",
                    summary_length="简短",
                    enabled=True,
                    next_run_at="2000-01-01T00:00:00",
                ),
            )

            first = run_due_sites(settings, fetcher=FakeFetcher(), summarizer=FakeSummarizer(), now="2026-06-11T10:00:00")
            self.assertEqual(first.executed_count, 1)
            self.assertEqual(first.runs[0].status, "success")

            saved_again = save_site(settings, ScheduledSite(**{**site.__dict__, "next_run_at": "2000-01-01T00:00:00"}))
            self.assertIsNotNone(saved_again.id)
            second = run_due_sites(settings, fetcher=FakeFetcher(), summarizer=FakeSummarizer(), now="2026-06-11T11:00:00")
            self.assertEqual(second.executed_count, 1)
            self.assertEqual(second.runs[0].status, "duplicate")

            runs = list_runs(settings, site_id=site.id)
            self.assertEqual(len(runs), 2)
            self.assertEqual(runs[0].duplicate_of_run_id, runs[1].id)

    def test_compute_next_run_at_supports_cron(self) -> None:
        self.assertEqual(compute_next_run_at("0 * * * *", "2026-06-11T10:30:00"), "2026-06-11T11:00:00")


if __name__ == "__main__":
    unittest.main()

