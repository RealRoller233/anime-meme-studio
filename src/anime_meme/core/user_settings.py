"""跨平台轻量用户偏好持久化模块（纯 Python，严禁导入 PySide6）。

保存自定义 FFmpeg 路径、默认模型目录、HuggingFace 镜像站与最近打开的素材库路径。
按各操作系统规范落盘至用户配置目录，不污染项目工作区与 Git 仓库：
- Linux: ``~/.config/anime-meme-studio/settings.json``（遵循 ``XDG_CONFIG_HOME``）
- macOS: ``~/Library/Application Support/AnimeMemeStudio/settings.json``
- Windows: ``%APPDATA%\\AnimeMemeStudio\\settings.json``
"""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)

SETTINGS_PATH_ENV = "ANIME_MEME_SETTINGS_PATH"


@dataclass(frozen=True)
class UserSettings:
    """持久化用户级偏好设置。"""

    ffmpeg_path: str = ""
    models_dir: str = "models"
    last_db_path: str = "library.db"
    hf_endpoint: str = ""
    auto_check_updates: bool = False


def get_settings_file_path() -> Path:
    """返回当前操作系统的用户配置文件路径。"""
    env_override = os.environ.get(SETTINGS_PATH_ENV, "").strip()
    if env_override:
        return Path(env_override).expanduser()

    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "AnimeMemeStudio" / "settings.json"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "AnimeMemeStudio" / "settings.json"

    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "anime-meme-studio" / "settings.json"


def load_user_settings(path: str | Path | None = None) -> UserSettings:
    """读取用户配置文件；若文件不存在或损坏则平稳回退至默认值。"""
    target = Path(path) if path is not None else get_settings_file_path()
    if not target.exists() or not target.is_file():
        return UserSettings()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("读取用户设置文件失败 (%s)，回退默认设置: %s", target, exc)
        return UserSettings()
    if not isinstance(raw, dict):
        return UserSettings()

    return UserSettings(
        ffmpeg_path=str(raw.get("ffmpeg_path") or "").strip(),
        models_dir=str(raw.get("models_dir") or "models").strip() or "models",
        last_db_path=str(raw.get("last_db_path") or "library.db").strip() or "library.db",
        hf_endpoint=str(raw.get("hf_endpoint") or "").strip(),
        auto_check_updates=bool(raw.get("auto_check_updates", False)),
    )


def save_user_settings(
    settings: UserSettings,
    path: str | Path | None = None,
) -> Path:
    """将用户偏好设置写入 JSON 文件并返回落盘路径。"""
    target = Path(path) if path is not None else get_settings_file_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(settings)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("已保存用户设置 -> %s", target)
    return target
