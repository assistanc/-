"""
短视频生成核心模块。

职责边界：
    - 负责调用 Ollama 生成视频分镜脚本。
    - 负责根据脚本生成 SRT 字幕。
    - 负责封装并可选执行本地 FFmpeg 命令，将图片素材和字幕合成为演示视频。
    - 不包含 Streamlit UI 代码。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from src.config import resolve_project_path


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class VideoError(RuntimeError):
    """视频模块基础异常。"""


class VideoModelError(VideoError):
    """Ollama 生成视频脚本失败。"""


class VideoTimeoutError(VideoError):
    """Ollama 生成脚本超时。"""


class VideoAssetError(VideoError):
    """图片素材缺失、格式不支持或路径不可用。"""


class FFmpegError(VideoError):
    """FFmpeg 不存在或执行失败。"""


@dataclass(frozen=True)
class VideoScene:
    """视频分镜中的一个镜头。"""

    scene_id: int
    duration_seconds: int
    visual: str
    subtitle: str
    voiceover: str


@dataclass(frozen=True)
class VideoScriptResult:
    """视频脚本生成结果。"""

    title: str
    script_text: str
    scenes: list[VideoScene]
    raw_response: str
    output_json_path: str | None = None


@dataclass(frozen=True)
class VideoCreateResult:
    """视频合成结果。"""

    command: list[str]
    command_text: str
    srt_path: str
    output_video_path: str
    executed: bool
    stdout: str = ""
    stderr: str = ""


def generate_script(
    settings: dict[str, Any],
    product_info: str,
    target_audience: str = "",
    selling_points: str = "",
    duration_seconds: int | None = None,
    save_result: bool = True,
) -> VideoScriptResult:
    """
    调用 Ollama 根据产品资料生成短视频分镜脚本。

    Args:
        settings: 系统配置。
        product_info: 产品资料、卖点、参数或客户痛点。
        target_audience: 目标客户人群。
        selling_points: 额外卖点。
        duration_seconds: 期望视频总时长。
        save_result: 是否将脚本保存为 JSON。
    """
    cleaned_product_info = _clean_text(product_info)
    if not cleaned_product_info:
        raise VideoError("产品信息不能为空。")

    video_cfg = settings.get("video", {})
    final_duration = int(duration_seconds or video_cfg.get("default_duration_seconds", 20))
    scene_duration = int(video_cfg.get("scene_duration_seconds", 4))
    scene_count = max(1, round(final_duration / max(1, scene_duration)))

    prompt = _build_script_prompt(
        product_info=cleaned_product_info,
        target_audience=_clean_text(target_audience),
        selling_points=_clean_text(selling_points),
        duration_seconds=final_duration,
        scene_count=scene_count,
        scene_duration=scene_duration,
    )

    raw_response = _call_ollama_generate(settings, prompt)
    title, scenes = _parse_script_response(raw_response, scene_duration=scene_duration)
    script_text = _format_script_text(title, scenes)

    result = VideoScriptResult(
        title=title,
        script_text=script_text,
        scenes=scenes,
        raw_response=raw_response,
    )

    if save_result:
        return save_script_result(settings, result)
    return result


def create_video(
    settings: dict[str, Any],
    script: VideoScriptResult | str,
    image_paths: list[str | Path],
    output_filename: str | None = None,
    execute: bool = True,
) -> VideoCreateResult:
    """
    根据脚本生成 SRT 字幕，并封装/执行 FFmpeg 图片合成视频命令。

    Args:
        settings: 系统配置。
        script: generate_script 返回的 VideoScriptResult，或一段纯脚本文本。
        image_paths: 图片素材路径列表。
        output_filename: 输出视频文件名。
        execute: True 时执行 FFmpeg；False 时只返回命令。
    """
    video_cfg = settings.get("video", {})
    output_dir = resolve_project_path(video_cfg.get("output_dir", "outputs/videos"))
    output_dir.mkdir(parents=True, exist_ok=True)

    scenes = _normalize_script_to_scenes(script, int(video_cfg.get("scene_duration_seconds", 4)))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_output_name = _safe_filename(output_filename or f"demo_video_{timestamp}.mp4")
    if not safe_output_name.lower().endswith(".mp4"):
        safe_output_name += ".mp4"

    srt_path = output_dir / f"{Path(safe_output_name).stem}.srt"
    output_video_path = output_dir / safe_output_name
    srt_text = generate_srt(scenes)
    srt_path.write_text(srt_text, encoding="utf-8")

    valid_images = _validate_image_paths(image_paths)
    if not valid_images:
        raise VideoAssetError("未找到可用图片素材。请至少上传一张 jpg、png、webp 或 bmp 图片。字幕文件已生成。")

    command = build_ffmpeg_command(
        settings=settings,
        image_paths=valid_images,
        srt_path=srt_path,
        output_video_path=output_video_path,
        scenes=scenes,
    )
    command_text = subprocess.list2cmdline(command)

    if not execute:
        return VideoCreateResult(
            command=command,
            command_text=command_text,
            srt_path=str(srt_path),
            output_video_path=str(output_video_path),
            executed=False,
        )

    ffmpeg_binary = command[0]
    if not _is_ffmpeg_available(ffmpeg_binary):
        raise FFmpegError(
            "未检测到 FFmpeg。请先安装 FFmpeg 并确保 ffmpeg 命令可在 PowerShell 中执行，"
            f"或在 configs/settings.json 中配置 video.ffmpeg_path。已生成字幕文件：{srt_path}\n\n"
            f"可执行命令：{command_text}"
        )

    try:
        completed = subprocess.run(
            command,
            cwd=str(output_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=max(60, sum(scene.duration_seconds for scene in scenes) + 60),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError("FFmpeg 合成视频超时，请减少图片数量或视频时长。") from exc
    except OSError as exc:
        raise FFmpegError(f"启动 FFmpeg 失败：{exc}") from exc

    if completed.returncode != 0:
        raise FFmpegError(
            "FFmpeg 合成失败。请检查图片格式、字幕滤镜和 FFmpeg 安装是否正常。\n\n"
            f"命令：{command_text}\n\n错误输出：{completed.stderr[-2000:]}"
        )

    return VideoCreateResult(
        command=command,
        command_text=command_text,
        srt_path=str(srt_path),
        output_video_path=str(output_video_path),
        executed=True,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def build_ffmpeg_command(
    settings: dict[str, Any],
    image_paths: list[Path],
    srt_path: Path,
    output_video_path: Path,
    scenes: list[VideoScene],
) -> list[str]:
    """构建 FFmpeg 命令。"""
    video_cfg = settings.get("video", {})
    ffmpeg_path = str(video_cfg.get("ffmpeg_path", "ffmpeg"))
    width = int(video_cfg.get("width", 1280))
    height = int(video_cfg.get("height", 720))
    fps = int(video_cfg.get("fps", 25))

    scene_durations = [scene.duration_seconds for scene in scenes]
    if len(image_paths) < len(scene_durations):
        image_paths = _repeat_images_to_length(image_paths, len(scene_durations))
    else:
        image_paths = image_paths[: len(scene_durations)]

    command: list[str] = [ffmpeg_path, "-y"]
    for image_path, duration in zip(image_paths, scene_durations):
        command.extend(["-loop", "1", "-t", str(duration), "-i", str(image_path)])

    scaled_streams = []
    filter_parts = []
    for index in range(len(image_paths)):
        stream_name = f"v{index}"
        scaled_streams.append(f"[{stream_name}]")
        filter_parts.append(
            f"[{index}:v]"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"setsar=1[{stream_name}]"
        )

    subtitles_file = _ffmpeg_filter_filename(srt_path.name)
    filter_parts.append(
        "".join(scaled_streams)
        + f"concat=n={len(image_paths)}:v=1:a=0,"
        + f"format=yuv420p,subtitles=filename='{subtitles_file}'[outv]"
    )

    command.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[outv]",
            "-r",
            str(fps),
            "-movflags",
            "+faststart",
            str(output_video_path),
        ]
    )
    return command


def generate_srt(scenes: list[VideoScene]) -> str:
    """根据分镜生成 SRT 字幕文本。"""
    if not scenes:
        raise VideoError("脚本中没有可用于生成字幕的分镜。")

    lines: list[str] = []
    current_second = 0
    for index, scene in enumerate(scenes, start=1):
        start = _format_srt_time(current_second)
        end_second = current_second + max(1, int(scene.duration_seconds))
        end = _format_srt_time(end_second)
        subtitle = scene.subtitle.strip() or scene.voiceover.strip()

        lines.extend([str(index), f"{start} --> {end}", subtitle, ""])
        current_second = end_second

    return "\n".join(lines).strip() + "\n"


def save_script_result(settings: dict[str, Any], result: VideoScriptResult) -> VideoScriptResult:
    """将视频脚本保存为 JSON。"""
    output_dir = resolve_project_path(settings.get("video", {}).get("output_dir", "outputs/videos"))
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_title = _safe_filename(result.title or "video_script")
    output_path = output_dir / f"{timestamp}_{safe_title}.json"

    payload = asdict(result)
    payload["output_json_path"] = str(output_path)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return VideoScriptResult(
        title=result.title,
        script_text=result.script_text,
        scenes=result.scenes,
        raw_response=result.raw_response,
        output_json_path=str(output_path),
    )


def _build_script_prompt(
    product_info: str,
    target_audience: str,
    selling_points: str,
    duration_seconds: int,
    scene_count: int,
    scene_duration: int,
) -> str:
    """构建短视频脚本生成 Prompt。"""
    audience_text = target_audience or "外贸采购商、批发商、品牌方或跨境电商买家"
    selling_points_text = selling_points or "请从产品资料中自行提炼核心卖点"

    return f"""
你是一名外贸销售短视频策划，擅长把产品资料转成 15-30 秒的英文/中文营销短视频分镜。

请基于以下资料生成短视频脚本，必须只输出 JSON，不要输出 Markdown、解释或代码块。

要求：
1. 视频总时长约 {duration_seconds} 秒，共 {scene_count} 个镜头。
2. 每个镜头 duration_seconds 建议为 {scene_duration} 秒。
3. subtitle 要短，适合放在视频画面上。
4. voiceover 要自然，适合旁白朗读。
5. visual 要描述画面建议，方便选择图片素材。
6. 内容要适合外贸销售演示，突出痛点、卖点、信任和行动号召。

JSON 格式：
{{
  "title": "视频标题",
  "scenes": [
    {{
      "scene_id": 1,
      "duration_seconds": {scene_duration},
      "visual": "画面建议",
      "subtitle": "字幕",
      "voiceover": "旁白"
    }}
  ]
}}

【目标客户】
{audience_text}

【补充卖点】
{selling_points_text}

【产品资料】
{product_info}
""".strip()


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
            "temperature": 0.3,
            "top_p": 0.9,
        },
    }

    try:
        response = requests.post(f"{base_url}/api/generate", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.Timeout as exc:
        raise VideoTimeoutError(f"Ollama 生成视频脚本超时（{timeout} 秒）。请缩短产品资料或换用更小模型。") from exc
    except requests.ConnectionError as exc:
        raise VideoModelError(f"无法连接 Ollama：{base_url}") from exc
    except requests.HTTPError as exc:
        raise VideoModelError(f"Ollama 生成接口返回错误：{response.text}") from exc
    except requests.RequestException as exc:
        raise VideoModelError(f"Ollama 生成请求失败：{exc}") from exc
    except ValueError as exc:
        raise VideoModelError(f"Ollama 返回非 JSON 数据：{exc}") from exc

    content = str(data.get("response", "")).strip()
    if not content:
        raise VideoModelError("Ollama 生成的视频脚本为空。")
    return content


def _parse_script_response(raw_response: str, scene_duration: int) -> tuple[str, list[VideoScene]]:
    """解析模型返回的 JSON；失败时用文本兜底生成分镜。"""
    cleaned = _strip_code_fence(raw_response)
    try:
        payload = json.loads(_extract_json_object(cleaned))
        title = str(payload.get("title") or "产品短视频脚本").strip()
        raw_scenes = payload.get("scenes") or []
        scenes: list[VideoScene] = []

        for index, item in enumerate(raw_scenes, start=1):
            if not isinstance(item, dict):
                continue
            scenes.append(
                VideoScene(
                    scene_id=int(item.get("scene_id") or index),
                    duration_seconds=max(1, int(item.get("duration_seconds") or scene_duration)),
                    visual=str(item.get("visual") or "产品展示画面").strip(),
                    subtitle=str(item.get("subtitle") or item.get("voiceover") or "产品亮点").strip(),
                    voiceover=str(item.get("voiceover") or item.get("subtitle") or "产品亮点").strip(),
                )
            )

        if scenes:
            return title, scenes
    except (ValueError, TypeError, json.JSONDecodeError):
        pass

    fallback_scenes = _fallback_text_to_scenes(cleaned, scene_duration)
    return "产品短视频脚本", fallback_scenes


def _normalize_script_to_scenes(script: VideoScriptResult | str, scene_duration: int) -> list[VideoScene]:
    """将 VideoScriptResult 或纯文本脚本转换为分镜列表。"""
    if isinstance(script, VideoScriptResult):
        return script.scenes
    return _fallback_text_to_scenes(str(script), scene_duration)


def _fallback_text_to_scenes(text: str, scene_duration: int) -> list[VideoScene]:
    """当模型没有输出标准 JSON 时，将普通文本切成几个可用字幕片段。"""
    cleaned = _clean_text(text)
    if not cleaned:
        raise VideoError("脚本内容为空，无法生成字幕。")

    parts = [part.strip() for part in re.split(r"[\n。！？.!?]+", cleaned) if part.strip()]
    if not parts:
        parts = [cleaned]

    scenes: list[VideoScene] = []
    for index, part in enumerate(parts[:8], start=1):
        subtitle = part[:80]
        scenes.append(
            VideoScene(
                scene_id=index,
                duration_seconds=scene_duration,
                visual=f"根据第 {index} 段内容选择产品或场景图片",
                subtitle=subtitle,
                voiceover=part,
            )
        )
    return scenes


def _format_script_text(title: str, scenes: list[VideoScene]) -> str:
    """将结构化分镜格式化为适合页面展示的文本。"""
    lines = [f"标题：{title}", ""]
    for scene in scenes:
        lines.extend(
            [
                f"镜头 {scene.scene_id}（{scene.duration_seconds} 秒）",
                f"画面：{scene.visual}",
                f"字幕：{scene.subtitle}",
                f"旁白：{scene.voiceover}",
                "",
            ]
        )
    return "\n".join(lines).strip()


def _validate_image_paths(image_paths: list[str | Path]) -> list[Path]:
    """校验图片素材路径。"""
    if not image_paths:
        return []

    valid_images: list[Path] = []
    invalid_messages: list[str] = []
    for image_path in image_paths:
        path = Path(image_path)
        if not path.exists():
            invalid_messages.append(f"图片不存在：{path}")
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            invalid_messages.append(f"不支持的图片格式：{path.name}")
            continue
        valid_images.append(path.resolve())

    if invalid_messages and not valid_images:
        raise VideoAssetError("；".join(invalid_messages))
    return valid_images


def _repeat_images_to_length(image_paths: list[Path], target_length: int) -> list[Path]:
    """图片数量少于镜头数量时循环复用图片。"""
    repeated: list[Path] = []
    index = 0
    while len(repeated) < target_length:
        repeated.append(image_paths[index % len(image_paths)])
        index += 1
    return repeated


def _is_ffmpeg_available(ffmpeg_binary: str) -> bool:
    """检查 FFmpeg 是否可执行。"""
    path = Path(ffmpeg_binary)
    if path.is_absolute():
        return path.exists()
    return shutil.which(ffmpeg_binary) is not None


def _format_srt_time(total_seconds: int) -> str:
    """将秒数格式化为 SRT 时间戳。"""
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},000"


def _extract_json_object(text: str) -> str:
    """从模型输出中提取 JSON 对象。"""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise json.JSONDecodeError("未找到 JSON 对象", text, 0)
    return text[start : end + 1]


def _strip_code_fence(text: str) -> str:
    """去掉模型偶尔输出的 Markdown 代码块包裹。"""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
    return stripped.strip()


def _ffmpeg_filter_filename(filename: str) -> str:
    """处理传给 FFmpeg subtitles 滤镜的文件名。"""
    return filename.replace("\\", "/").replace("'", r"\'")


def _safe_filename(name: str) -> str:
    """清理文件名中的非法字符。"""
    safe_name = re.sub(r'[<>:"/\\|?*\s]+', "_", name).strip("_")
    return safe_name or "video_output"


def _clean_text(text: str) -> str:
    """清理多余空白，保留段落边界。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

