"""
启动定时网页抓取与自动总结调度器。

用法：
    .\.venv\Scripts\python.exe scripts\run_scheduled_scraper.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.crawler.scheduled import run_due_sites, scheduler_loop


def main() -> None:
    parser = argparse.ArgumentParser(description="定时抓取网站并自动总结。")
    parser.add_argument("--once", action="store_true", help="只执行一次到期任务后退出。")
    parser.add_argument("--poll-seconds", type=int, default=None, help="调度循环检查间隔秒数。")
    parser.add_argument("--log-level", default="INFO", help="日志级别，例如 INFO 或 DEBUG。")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    settings = load_settings()
    if args.once:
        result = run_due_sites(settings)
        print(f"checked={result.checked_count} executed={result.executed_count} errors={len(result.errors)}")
        for error in result.errors:
            print(f"ERROR: {error}")
        return

    scheduler_loop(settings, poll_seconds=args.poll_seconds)


if __name__ == "__main__":
    main()

