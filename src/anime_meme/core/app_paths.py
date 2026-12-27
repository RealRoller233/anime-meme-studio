"""跨平台系统级用户数据目录解析模块（纯 Python，严禁导入 PySide6）。

区分「本地源码开发态」与「系统级安装正式态」（Windows 安装包 / macOS .app / Arch PKGBUILD /
Ubuntu .deb / Fedora .rpm / AppImage），确保系统级安装后模型、数据库与默认导出目录始终落在
当前用户可写的标准系统目录中，绝不向只读安装目录（如 ``C:\\Program Files``、``/Applications``、
``/opt``）写入数据。
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

DATA_DIR_ENV = "ANIME_MEME_DATA_DIR"


def is_frozen_app() -> bool:
    """判断当前是否运行在 PyInstaller 冻结打包的独立二进制环境中。"""
    return bool(getattr(sys, "frozen", False))


def is_dev_checkout(cwd: Path | None = None) -> bool:
    """判断当前工作目录是否为源码开发仓库（冻结二进制环境恒为 False）。"""
    if is_frozen_app():
        return False
    base = cwd if cwd is not None else Path.cwd()
    return (base / "pyproject.toml").is_file() and (base / "src" / "anime_meme").is_dir()


def get_user_data_dir(*, system: str | None = None) -> Path:
    """返回当前操作系统的标准用户数据根目录（可写、随用户持久化）。

    - Windows: ``%LOCALAPPDATA%\\AnimeMemeStudio``
    - macOS: ``~/Library/Application Support/AnimeMemeStudio``
    - Linux: ``~/.local/share/anime-meme-studio``（遵循 ``XDG_DATA_HOME``）
    """
    env_override = os.environ.get(DATA_DIR_ENV, "").strip()
    if env_override:
        return Path(env_override).expanduser()

    sys_name = system if system is not None else platform.system()
    if sys_name == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "AnimeMemeStudio"
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Application Support" / "AnimeMemeStudio"

    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "anime-meme-studio"


def get_default_models_dir(*, cwd: Path | None = None) -> Path:
    """返回默认本地 ONNX 模型存放目录（开发态为 ``models``，安装态为用户数据目录）。"""
    if is_dev_checkout(cwd):
        return Path("models")
    return get_user_data_dir() / "models"


def get_default_library_db_path(*, cwd: Path | None = None) -> Path:
    """返回默认 SQLite 素材库文件路径（开发态为 ``library.db``，安装态为用户数据目录）。"""
    if is_dev_checkout(cwd):
        return Path("library.db")
    return get_user_data_dir() / "library.db"


def get_default_output_dir(*, cwd: Path | None = None) -> Path:
    """返回默认导出目录（开发态为 ``output``，安装态为用户图片目录下的 ``AnimeMemeStudio``）。"""
    if is_dev_checkout(cwd):
        return Path("output")
    return Path.home() / "Pictures" / "AnimeMemeStudio"


def resolve_effective_models_dir(raw: str | Path | None = None) -> Path:
    """将用户配置的模型目录解析为有效可写路径；留空时自动落至系统级默认目录。"""
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return get_default_models_dir()
    # 系统级安装后，若旧配置文件遗留相对路径 "models" 且当前目录并非开发仓库，则自动迁至用户可写目录
    if text == "models" and not is_dev_checkout() and not Path("models").is_dir():
        return get_default_models_dir()
    return Path(os.path.expandvars(text)).expanduser()
