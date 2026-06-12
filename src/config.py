"""
系统配置加载模块。

职责边界：
    - 只负责读取、校验和解析配置。
    - 不连接 Ollama、不连接 ChromaDB、不执行任何业务逻辑。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "settings.json"


class ConfigError(RuntimeError):
    """配置文件缺失、格式错误或关键字段为空时抛出的异常。"""


def resolve_project_path(path_value: str | Path) -> Path:
    """
    将配置中的路径解析为绝对路径。

    配置文件里通常写相对路径，例如 data/chroma_db。
    统一在这里转换，避免业务模块各自拼接路径导致路径混乱。
    """
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_settings(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    读取系统配置。

    Args:
        config_path: 可选配置文件路径；不传则使用 configs/settings.json。

    Returns:
        配置字典。

    Raises:
        ConfigError: 配置文件不存在、JSON 格式错误或关键字段缺失。
    """
    settings_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not settings_path.exists():
        raise ConfigError(f"配置文件不存在：{settings_path}")

    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件 JSON 格式错误：{settings_path}，原因：{exc}") from exc
    except OSError as exc:
        raise ConfigError(f"读取配置文件失败：{settings_path}，原因：{exc}") from exc

    _validate_settings(settings)
    return settings


def _validate_settings(settings: dict[str, Any]) -> None:
    """校验 MVP 运行必须存在的配置项。"""
    required_paths = [
        ("ollama", "base_url"),
        ("ollama", "llm_model"),
        ("ollama", "embedding_model"),
        ("rag", "chroma_path"),
        ("rag", "collection_name"),
        ("rag", "data_dir"),
    ]

    missing_fields: list[str] = []
    for section, key in required_paths:
        if not settings.get(section, {}).get(key):
            missing_fields.append(f"{section}.{key}")

    if missing_fields:
        raise ConfigError(f"配置缺少必要字段：{', '.join(missing_fields)}")

