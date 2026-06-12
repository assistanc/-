"""
项目目录初始化脚本。

用法：
    python scripts/init_project.py

说明：
    该脚本只负责创建本地 MVP 所需目录、Python 包标记文件和基础配置文件。
    已存在的业务代码不会被覆盖，避免误删用户后续开发内容。
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_SETTINGS = {
    "app_name": "外贸销售智能工作台 MVP",
    "ollama": {
        "base_url": "http://localhost:11434",
        "llm_model": "qwen2.5:7b",
        "embedding_model": "nomic-embed-text",
        "request_timeout_seconds": 120,
        "embedding_timeout_seconds": 60,
    },
    "rag": {
        "chroma_path": "data/chroma_db",
        "collection_name": "foreign_trade_knowledge",
        "data_dir": "data",
        "chunk_size": 900,
        "chunk_overlap": 150,
        "top_k": 4,
    },
    "translate": {
        "glossary_path": "configs/glossary.csv",
        "output_dir": "outputs/translations",
        "default_target_language": "English",
        "max_text_length": 12000,
    },
    "crawler": {
        "output_dir": "outputs/crawler",
        "request_timeout_seconds": 20,
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
    },
    "video": {
        "asset_dir": "data/video_assets",
        "output_dir": "outputs/videos",
        "default_duration_seconds": 20,
        "scene_duration_seconds": 4,
        "width": 1280,
        "height": 720,
        "fps": 25,
        "ffmpeg_path": "ffmpeg",
    },
    "ui": {
        "page_title": "外贸销售智能工作台",
        "page_icon": "FT",
    },
}

DEFAULT_GLOSSARY = """source,target,note
外贸销售智能工作台,Foreign Trade Sales AI Workspace,产品名称固定译法
智能工作台,AI Workspace,产品模块固定译法
询盘,inquiry,外贸销售常用词
报价单,quotation,外贸销售常用词
样品,sample,外贸销售常用词
最小起订量,MOQ,外贸销售常用词
交期,lead time,外贸销售常用词
付款方式,payment terms,外贸销售常用词
定制服务,customization service,外贸销售常用词
售后服务,after-sales service,外贸销售常用词
"""

DEFAULT_CRAWLER_RULES = {
    "title_selector": "h1",
    "content_selector": "article, main, .content, .post-content, body",
    "remove_selectors": "script, style, nav, footer, header, aside",
    "encoding": "",
}


def ensure_directory(path: Path) -> None:
    """创建目录；如果目录已存在则保持不变。"""
    path.mkdir(parents=True, exist_ok=True)


def ensure_file(path: Path, content: str = "") -> None:
    """创建文件；如果文件已存在则不覆盖。"""
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def main() -> None:
    """初始化项目目录结构。"""
    directories = [
        "src",
        "src/orchestrator",
        "src/rag",
        "src/translate",
        "src/crawler",
        "src/video",
        "configs",
        "data",
        "data/video_assets",
        "outputs",
        "outputs/videos",
        "scripts",
    ]

    for directory in directories:
        ensure_directory(PROJECT_ROOT / directory)

    for package_dir in [
        "src",
        "src/orchestrator",
        "src/rag",
        "src/translate",
        "src/crawler",
        "src/video",
    ]:
        ensure_file(PROJECT_ROOT / package_dir / "__init__.py", "")

    settings_path = PROJECT_ROOT / "configs" / "settings.json"
    if not settings_path.exists():
        settings_path.write_text(
            json.dumps(DEFAULT_SETTINGS, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    glossary_path = PROJECT_ROOT / "configs" / "glossary.csv"
    ensure_file(glossary_path, DEFAULT_GLOSSARY)

    crawler_rules_path = PROJECT_ROOT / "configs" / "crawler_rules.example.json"
    ensure_file(
        crawler_rules_path,
        json.dumps(DEFAULT_CRAWLER_RULES, ensure_ascii=False, indent=2),
    )

    print(f"项目骨架已初始化：{PROJECT_ROOT}")


if __name__ == "__main__":
    main()
