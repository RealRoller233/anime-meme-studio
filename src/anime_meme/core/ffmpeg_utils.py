"""跨平台 FFmpeg 可执行文件统一解析与校验工具（纯 Python，严禁导入 PySide6）。

面向 Linux / macOS / Windows 统一提供：
- Linux 用户默认留空，直接自动使用系统 PATH 中的 ``ffmpeg``；
- Windows / macOS 用户可在桌面端选择便携版或 Homebrew 安装的 ``ffmpeg`` 路径并持久化，
  亦可通过环境变量 ``ANIME_MEME_FFMPEG`` 临时指定。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from anime_meme.core.logging_setup import get_logger
from anime_meme.core.user_settings import (
    load_user_settings,
    save_user_settings,
)

logger = get_logger(__name__)

FFMPEG_PATH_ENV = "ANIME_MEME_FFMPEG"

# 运行期内存覆盖（设为 None 表示未显式覆盖，走环境变量/持久化设置/PATH）
_RUNTIME_FFMPEG_OVERRIDE: str | None = None


def _resolve_candidate_executable(raw: str | Path | None) -> str | None:
    """检查候选路径是否为有效可执行文件，或可在 PATH 中查找到。"""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    candidate = Path(text).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(text)
    if found:
        return found
    return None


def get_configured_ffmpeg_path(*, settings_path: str | Path | None = None) -> str:
    """获取当前已配置的自定义 FFmpeg 路径（空字符串表示自动探测系统 PATH）。"""
    if _RUNTIME_FFMPEG_OVERRIDE is not None:
        return _RUNTIME_FFMPEG_OVERRIDE
    env_val = os.environ.get(FFMPEG_PATH_ENV, "").strip()
    if env_val:
        return env_val
    return load_user_settings(settings_path).ffmpeg_path


def set_configured_ffmpeg_path(
    path: str | Path | None,
    *,
    persist: bool = False,
    settings_path: str | Path | None = None,
) -> str:
    """设置当前进程的自定义 FFmpeg 路径（传空或 None 恢复自动探测），可选持久化到用户设置。"""
    global _RUNTIME_FFMPEG_OVERRIDE
    cleaned = str(path).strip() if path is not None else ""
    _RUNTIME_FFMPEG_OVERRIDE = cleaned if cleaned else None

    if persist:
        current = load_user_settings(settings_path)
        updated = replace(current, ffmpeg_path=cleaned)
        save_user_settings(updated, path=settings_path)
    return cleaned


def resolve_ffmpeg_binary(
    custom_path: str | Path | None = None,
    *,
    settings_path: str | Path | None = None,
) -> str | None:
    """按优先级解析可用的 FFmpeg 可执行文件路径。

    解析优先级：
    1. 显式传入的 ``custom_path``；
    2. 运行期内存设置 ``set_configured_ffmpeg_path``；
    3. 环境变量 ``ANIME_MEME_FFMPEG``；
    4. 用户设置文件 ``settings.json`` 中的 ``ffmpeg_path``；
    5. 系统 PATH 中的 ``ffmpeg``（``shutil.which("ffmpeg")``）。
    """
    candidates: list[tuple[str, str]] = []
    if custom_path is not None and str(custom_path).strip():
        candidates.append(("显式参数", str(custom_path).strip()))
    if _RUNTIME_FFMPEG_OVERRIDE:
        candidates.append(("运行期配置", _RUNTIME_FFMPEG_OVERRIDE))
    env_val = os.environ.get(FFMPEG_PATH_ENV, "").strip()
    if env_val:
        candidates.append((f"环境变量 {FFMPEG_PATH_ENV}", env_val))
    persisted = load_user_settings(settings_path).ffmpeg_path
    if persisted:
        candidates.append(("用户设置", persisted))

    for source_label, raw_path in candidates:
        resolved = _resolve_candidate_executable(raw_path)
        if resolved is not None:
            return resolved
        logger.warning(
            "来自%s的自定义 FFmpeg 路径无效或已移动 (%s)，尝试回退系统 PATH。",
            source_label,
            raw_path,
        )

    return shutil.which("ffmpeg")


def verify_ffmpeg_binary(
    candidate_path: str | Path | None = None,
    *,
    settings_path: str | Path | None = None,
) -> tuple[bool, str | None, str]:
    """校验指定或当前解析到的 FFmpeg 是否可正常执行 ``-version``。

    Returns:
        tuple[bool, str | None, str]: ``(是否可用, 解析后的可执行路径, 版本行或错误说明)``。
    """
    if candidate_path is not None and str(candidate_path).strip():
        resolved = _resolve_candidate_executable(candidate_path)
        if resolved is None:
            return (
                False,
                None,
                f"指定的 FFmpeg 路径不存在或不可执行: {candidate_path}",
            )
    else:
        resolved = resolve_ffmpeg_binary(settings_path=settings_path)
        if resolved is None:
            return (
                False,
                None,
                "未检测到系统 FFmpeg（Windows / macOS 可点击「浏览...」手动指定 ffmpeg 可执行文件）",
            )

    try:
        proc = subprocess.run(
            [resolved, "-version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (False, resolved, f"调用 FFmpeg 失败: {exc}")

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[0] if err_tail else f"exit={proc.returncode}"
        return (False, resolved, f"FFmpeg 返回非零状态: {msg}")

    first_line = (proc.stdout or "").strip().splitlines()
    version_line = first_line[0] if first_line else "FFmpeg 可用"
    return (True, resolved, version_line)
