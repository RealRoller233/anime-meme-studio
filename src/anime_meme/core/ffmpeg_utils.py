"""跨平台 FFmpeg 可执行文件统一解析、系统级自动探测与校验工具（纯 Python，严禁导入 PySide6）。

面向 Linux / macOS / Windows 全面适配真实系统级桌面环境：
- **Linux**：自动使用系统 PATH 中的 ``ffmpeg``；
- **Windows**：除当前进程 PATH 外，自动读取注册表最新用户/系统 Path，并探测 ``winget`` /
  ``scoop`` / ``chocolatey`` / ``C:\\ffmpeg\\bin`` 及程序同级目录；同时支持用户直接指定
  ``ffmpeg.exe`` 或解压后的外层文件夹（自动钻取 ``bin\\ffmpeg.exe``），并屏蔽黑框闪屏与 GBK 编码坑；
- **macOS**：即使从 Finder / 应用程序启动（默认不含 Homebrew 路径），也会自动探测
  ``/opt/homebrew/bin/ffmpeg``、``/usr/local/bin/ffmpeg`` 与 ``/opt/local/bin/ffmpeg``。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from anime_meme.core.logging_setup import get_logger
from anime_meme.core.user_settings import (
    load_user_settings,
    save_user_settings,
)

logger = get_logger(__name__)

FFMPEG_PATH_ENV = "ANIME_MEME_FFMPEG"

# 运行期内存覆盖（设为 None 表示未显式覆盖，走环境变量/持久化设置/系统自动探测）
_RUNTIME_FFMPEG_OVERRIDE: str | None = None


def subprocess_no_window_kwargs() -> dict[str, Any]:
    """在 Windows GUI 模式下隐藏子进程黑色控制台窗口，非 Windows 返回空字典。"""
    if platform.system() == "Windows":
        flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flag:
            return {"creationflags": flag}
    return {}


def _clean_path_text(raw: str | Path | None) -> str:
    """去除首尾空白与 Windows「复制为路径」自带的双引号/单引号。"""
    if raw is None:
        return ""
    text = str(raw).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text


def _search_ffmpeg_in_dir(directory: Path) -> Path | None:
    """在用户选择的 FFmpeg 解压目录或 bin 目录中自动定位 ffmpeg 可执行文件。"""
    if not directory.is_dir():
        return None
    direct_names = ("ffmpeg.exe", "ffmpeg")
    for name in direct_names:
        cand = directory / name
        if cand.is_file():
            return cand.resolve()
    bin_dir = directory / "bin"
    if bin_dir.is_dir():
        for name in direct_names:
            cand = bin_dir / name
            if cand.is_file():
                return cand.resolve()
    # 兼容官网/gyan.dev 解压多套一层目录（如 ffmpeg-7.1-essentials_build/bin/ffmpeg.exe）
    try:
        for child in sorted(directory.iterdir()):
            if not child.is_dir():
                continue
            sub_bin = child / "bin"
            for name in direct_names:
                cand = sub_bin / name
                if cand.is_file():
                    return cand.resolve()
    except OSError:
        pass
    return None


def _resolve_candidate_executable(raw: str | Path | None) -> str | None:
    """检查候选路径是否为有效可执行文件、包含 ffmpeg 的目录，或可在 PATH 中查找到。"""
    text = _clean_path_text(raw)
    if not text:
        return None
    expanded = os.path.expandvars(text)
    candidate = Path(expanded).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if candidate.is_dir():
        found_in_dir = _search_ffmpeg_in_dir(candidate)
        if found_in_dir is not None:
            return str(found_in_dir)
    found = shutil.which(expanded)
    if found:
        return found
    return None


def _read_windows_registry_paths() -> list[Path]:
    """在 Windows 上读取注册表最新用户/系统 Path（避免 GUI 进程继承到过期的旧 PATH）。"""
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []

    dirs: list[Path] = []
    locations = (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
    )
    for hive, subkey in locations:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                val, _ = winreg.QueryValueEx(key, "Path")
            if isinstance(val, str):
                for entry in val.split(os.pathsep):
                    cleaned = _clean_path_text(entry)
                    if cleaned:
                        dirs.append(Path(os.path.expandvars(cleaned)).expanduser())
        except OSError:
            continue
    return dirs


def _discover_fallback_ffmpeg(sys_name: str) -> str | None:
    """当标准 PATH 未命中时，执行跨平台深度探测（冻结目录、Windows 包管理器/注册表、macOS Homebrew）。"""
    # 1. 冻结应用同级目录（便于用户把便携 ffmpeg.exe 直接丢进软件根目录）
    if getattr(sys, "frozen", False):
        app_dir = Path(sys.executable).resolve().parent
        found_near = _search_ffmpeg_in_dir(app_dir)
        if found_near is not None:
            return str(found_near)

    # 2. Windows 深度自动探测（注册表 Path + winget / scoop / choco / 常见解压目录）
    if sys_name == "Windows":
        for reg_dir in _read_windows_registry_paths():
            cand = reg_dir / "ffmpeg.exe"
            if cand.is_file():
                return str(cand.resolve())

        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        user_home = Path.home()
        program_data = Path(os.environ.get("ProgramData") or r"C:\ProgramData")
        program_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
        program_files_x86 = Path(os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)")

        static_candidates = [
            local_app / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
            user_home / "scoop" / "shims" / "ffmpeg.exe",
            user_home / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe",
            program_data / "chocolatey" / "bin" / "ffmpeg.exe",
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\ffmpeg\ffmpeg.exe"),
            program_files / "ffmpeg" / "bin" / "ffmpeg.exe",
            program_files_x86 / "ffmpeg" / "bin" / "ffmpeg.exe",
            user_home / "ffmpeg" / "bin" / "ffmpeg.exe",
        ]
        for cand in static_candidates:
            if cand.is_file():
                return str(cand.resolve())

        # WinGet Packages 目录下的深层解压目录（如 Gyan.FFmpeg_*/ffmpeg-*-full_build/bin/ffmpeg.exe）
        winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            try:
                for pkg_dir in sorted(winget_pkgs.iterdir()):
                    if "ffmpeg" in pkg_dir.name.lower() and pkg_dir.is_dir():
                        found_wg = _search_ffmpeg_in_dir(pkg_dir)
                        if found_wg is not None:
                            return str(found_wg)
            except OSError:
                pass
        return None

    # 3. macOS 常见安装路径（Finder 启动 .app 默认不含 Homebrew PATH）
    if sys_name == "Darwin":
        mac_candidates = (
            Path("/opt/homebrew/bin/ffmpeg"),
            Path("/usr/local/bin/ffmpeg"),
            Path("/opt/local/bin/ffmpeg"),
        )
        for cand in mac_candidates:
            if cand.is_file():
                return str(cand.resolve())

    return None


def _discover_platform_ffmpeg(*, system: str | None = None) -> str | None:
    """跨平台自动探测系统已安装的 FFmpeg（兼容 Windows 常见安装方式与 macOS Homebrew）。"""
    sys_name = system if system is not None else platform.system()

    # 1. 标准 PATH 探测
    which_names = ("ffmpeg.exe", "ffmpeg") if sys_name == "Windows" else ("ffmpeg",)
    for cmd_name in which_names:
        found = shutil.which(cmd_name)
        if found:
            return found

    # 2. 平台深度回退探测
    return _discover_fallback_ffmpeg(sys_name)


def get_configured_ffmpeg_path(*, settings_path: str | Path | None = None) -> str:
    """获取当前已配置的自定义 FFmpeg 路径（空字符串表示自动探测系统 FFmpeg）。"""
    if _RUNTIME_FFMPEG_OVERRIDE is not None:
        return _RUNTIME_FFMPEG_OVERRIDE
    env_val = _clean_path_text(os.environ.get(FFMPEG_PATH_ENV, ""))
    if env_val:
        return env_val
    return _clean_path_text(load_user_settings(settings_path).ffmpeg_path)


def set_configured_ffmpeg_path(
    path: str | Path | None,
    *,
    persist: bool = False,
    settings_path: str | Path | None = None,
) -> str:
    """设置当前进程的自定义 FFmpeg 路径（传空或 None 恢复自动探测），可选持久化到用户设置。"""
    global _RUNTIME_FFMPEG_OVERRIDE
    cleaned = _clean_path_text(path)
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
    system: str | None = None,
) -> str | None:
    """按优先级解析可用的 FFmpeg 可执行文件路径。

    解析优先级：
    1. 显式传入的 ``custom_path``（支持文件或包含 ``bin/ffmpeg.exe`` 的目录）；
    2. 运行期内存设置 ``set_configured_ffmpeg_path``；
    3. 环境变量 ``ANIME_MEME_FFMPEG``；
    4. 用户设置文件 ``settings.json`` 中的 ``ffmpeg_path``；
    5. 跨平台系统自动探测（PATH + Windows 注册表/WinGet/Scoop/Choco + macOS Homebrew）。
    """
    candidates: list[tuple[str, str]] = []
    cleaned_custom = _clean_path_text(custom_path)
    if cleaned_custom:
        candidates.append(("显式参数", cleaned_custom))
    if _RUNTIME_FFMPEG_OVERRIDE:
        candidates.append(("运行期配置", _RUNTIME_FFMPEG_OVERRIDE))
    env_val = _clean_path_text(os.environ.get(FFMPEG_PATH_ENV, ""))
    if env_val:
        candidates.append((f"环境变量 {FFMPEG_PATH_ENV}", env_val))
    persisted = _clean_path_text(load_user_settings(settings_path).ffmpeg_path)
    if persisted:
        candidates.append(("用户设置", persisted))

    for source_label, raw_path in candidates:
        resolved = _resolve_candidate_executable(raw_path)
        if resolved is not None:
            return resolved
        logger.warning(
            "来自%s的自定义 FFmpeg 路径无效或已移动 (%s)，尝试回退系统自动探测。",
            source_label,
            raw_path,
        )

    return _discover_platform_ffmpeg(system=system)


def verify_ffmpeg_binary(
    candidate_path: str | Path | None = None,
    *,
    settings_path: str | Path | None = None,
    timeout_sec: float = 15.0,
) -> tuple[bool, str | None, str]:
    """校验指定或当前解析到的 FFmpeg 是否可正常执行 ``-version``。

    说明：
    - 强制使用 UTF-8 解码与 ``errors="replace"``，彻底修复中文 Windows 下 GBK 解码报错；
    - 传入 ``stdin=DEVNULL`` 与 Windows ``CREATE_NO_WINDOW``，不弹黑框；
    - 默认超时 15 秒，兼容 Windows Defender 首次冷扫描刚解压的官网 ``ffmpeg.exe``。

    Returns:
        tuple[bool, str | None, str]: ``(是否可用, 解析后的可执行路径, 版本行或错误说明)``。
    """
    cleaned_candidate = _clean_path_text(candidate_path)
    if cleaned_candidate:
        resolved = _resolve_candidate_executable(cleaned_candidate)
        if resolved is None:
            return (
                False,
                None,
                f"指定的 FFmpeg 路径不存在或目录内未找到 ffmpeg(.exe): {cleaned_candidate}",
            )
    else:
        resolved = resolve_ffmpeg_binary(settings_path=settings_path)
        if resolved is None:
            return (
                False,
                None,
                "未检测到系统 FFmpeg（Windows 可通过 winget install Gyan.FFmpeg 安装，或点击「浏览...」选择解压后的 ffmpeg.exe）",
            )

    try:
        proc = subprocess.run(
            [resolved, "-version"],
            stdin=subprocess.DEVNULL,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            **subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (False, resolved, f"调用 FFmpeg 失败: {exc}")

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[0] if err_tail else f"exit={proc.returncode}"
        return (False, resolved, f"FFmpeg 返回非零状态: {msg}")

    combined = (proc.stdout or proc.stderr or "").strip().splitlines()
    version_line = combined[0] if combined else "FFmpeg 可用"
    return (True, resolved, version_line)
