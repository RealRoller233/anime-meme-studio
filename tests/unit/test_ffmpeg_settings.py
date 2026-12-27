"""跨平台用户配置持久化与自定义 FFmpeg 路径解析单元测试（三端无头 CI 必跑）。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from anime_meme.core import ffmpeg_utils
from anime_meme.core.env_check import check_environment
from anime_meme.core.ffmpeg_utils import (
    FFMPEG_PATH_ENV,
    get_configured_ffmpeg_path,
    resolve_ffmpeg_binary,
    set_configured_ffmpeg_path,
    verify_ffmpeg_binary,
)
from anime_meme.core.user_settings import (
    SETTINGS_PATH_ENV,
    UserSettings,
    load_user_settings,
    save_user_settings,
)


def test_user_settings_roundtrip_and_corrupt_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证用户设置 JSON 读写与损坏文件优雅回退默认值。"""
    settings_file = tmp_path / "cfg" / "settings.json"
    monkeypatch.setenv(SETTINGS_PATH_ENV, str(settings_file))

    assert load_user_settings() == UserSettings()

    saved_path = save_user_settings(
        UserSettings(
            ffmpeg_path="/opt/custom/ffmpeg",
            models_dir="/data/models",
            last_db_path="/data/my.db",
            hf_endpoint="https://hf-mirror.com",
        )
    )
    assert saved_path == settings_file
    loaded = load_user_settings()
    assert loaded.ffmpeg_path == "/opt/custom/ffmpeg"
    assert loaded.models_dir == "/data/models"
    assert loaded.last_db_path == "/data/my.db"
    assert loaded.hf_endpoint == "https://hf-mirror.com"

    # 损坏的 JSON 应平滑回退默认设置而非抛异常
    settings_file.write_text("{broken json", encoding="utf-8")
    assert load_user_settings() == UserSettings()


def test_ffmpeg_resolution_priority_and_env_check_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证自定义 FFmpeg 路径在无系统 PATH 时可生效（覆盖 Windows/macOS 便携版场景）。"""
    settings_file = tmp_path / "settings.json"
    monkeypatch.setenv(SETTINGS_PATH_ENV, str(settings_file))
    monkeypatch.delenv(FFMPEG_PATH_ENV, raising=False)
    set_configured_ffmpeg_path(None)

    fake_ffmpeg_saved = tmp_path / "portable" / "ffmpeg.exe"
    fake_ffmpeg_saved.parent.mkdir(parents=True, exist_ok=True)
    fake_ffmpeg_saved.write_bytes(b"fake-bin")

    fake_ffmpeg_env = tmp_path / "env_bin" / "ffmpeg"
    fake_ffmpeg_env.parent.mkdir(parents=True, exist_ok=True)
    fake_ffmpeg_env.write_bytes(b"fake-bin-env")

    try:
        # 模拟系统 PATH 与平台常见目录均无 ffmpeg（避免 macOS Homebrew / Windows Choco 宿主机干扰）
        monkeypatch.setattr(shutil, "which", lambda _cmd: None)
        monkeypatch.setattr(ffmpeg_utils, "_discover_fallback_ffmpeg", lambda _sys: None)
        assert resolve_ffmpeg_binary() is None
        assert check_environment()["ffmpeg_available"] is False

        # 写入持久化设置后应自动解析到该自定义路径
        save_user_settings(UserSettings(ffmpeg_path=str(fake_ffmpeg_saved)))
        assert resolve_ffmpeg_binary() == str(fake_ffmpeg_saved.resolve())
        assert check_environment()["ffmpeg_available"] is True

        # 环境变量优先级高于持久化设置
        monkeypatch.setenv(FFMPEG_PATH_ENV, str(fake_ffmpeg_env))
        assert resolve_ffmpeg_binary() == str(fake_ffmpeg_env.resolve())

        # 运行期设置与持久化接口
        set_configured_ffmpeg_path(str(fake_ffmpeg_saved), persist=True)
        assert get_configured_ffmpeg_path() == str(fake_ffmpeg_saved)
        assert resolve_ffmpeg_binary() == str(fake_ffmpeg_saved.resolve())

        # 恢复自动探测后再次为空
        set_configured_ffmpeg_path("", persist=True)
        monkeypatch.delenv(FFMPEG_PATH_ENV, raising=False)
        assert get_configured_ffmpeg_path() == ""
        assert resolve_ffmpeg_binary() is None
    finally:
        set_configured_ffmpeg_path(None)


def test_verify_ffmpeg_binary_missing_and_mocked_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 FFmpeg 路径校验对不存在路径报错、对有效程序返回版本号。"""
    ok, resolved, detail = verify_ffmpeg_binary(tmp_path / "does_not_exist_ffmpeg")
    assert ok is False
    assert resolved is None
    assert "不存在" in detail

    fake_bin = tmp_path / "ffmpeg"
    fake_bin.write_bytes(b"stub")

    def _fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(fake_bin), "-version"],
            returncode=0,
            stdout="ffmpeg version 7.1-custom Copyright (c) FFmpeg\nsecond line\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    ok2, resolved2, detail2 = verify_ffmpeg_binary(fake_bin)
    assert ok2 is True
    assert resolved2 == str(fake_bin.resolve())
    assert "ffmpeg version 7.1-custom" in detail2


def test_ffmpeg_windows_quoted_path_unzipped_dir_and_winget_autodiscovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 Windows 解压目录自动钻取 bin/ffmpeg.exe、双引号路径清洗与 WinGet 自动探测。"""
    settings_file = tmp_path / "win_settings.json"
    monkeypatch.setenv(SETTINGS_PATH_ENV, str(settings_file))
    monkeypatch.delenv(FFMPEG_PATH_ENV, raising=False)
    set_configured_ffmpeg_path(None)

    # 1. 模拟从官网解压后的目录结构：unzip_root/ffmpeg-7.1-essentials_build/bin/ffmpeg.exe
    unzip_root = tmp_path / "unzip_root"
    inner_bin = unzip_root / "ffmpeg-7.1-essentials_build" / "bin"
    inner_bin.mkdir(parents=True)
    exe = inner_bin / "ffmpeg.exe"
    exe.write_bytes(b"fake-exe")

    # 直接传带双引号的 exe 路径
    assert resolve_ffmpeg_binary(f'"{exe}"') == str(exe.resolve())
    # 传外层解压目录或二层目录均应自动定位到 bin/ffmpeg.exe
    assert resolve_ffmpeg_binary(unzip_root) == str(exe.resolve())
    assert resolve_ffmpeg_binary(unzip_root / "ffmpeg-7.1-essentials_build") == str(exe.resolve())

    # 2. 模拟 Windows 系统 PATH 缺失但已通过 WinGet 安装 ffmpeg
    local_app = tmp_path / "LocalAppData"
    wg_exe = local_app / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
    wg_exe.parent.mkdir(parents=True)
    wg_exe.write_bytes(b"winget-ffmpeg")
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setenv("ProgramData", str(tmp_path / "ProgramData"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "ProgramFiles"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "ProgramFilesX86"))
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    monkeypatch.setattr(ffmpeg_utils, "_read_windows_registry_paths", lambda: [])

    found_win = resolve_ffmpeg_binary(system="Windows")
    assert found_win == str(wg_exe.resolve())
