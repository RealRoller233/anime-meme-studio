"""Phase 7 版本更新检查、自动更新偏好与跨平台打包配置静态校验测试。"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from anime_meme.core.app_paths import (
    DATA_DIR_ENV,
    get_default_library_db_path,
    get_default_models_dir,
    get_default_output_dir,
    get_user_data_dir,
)
from anime_meme.core.updater import (
    APP_LICENSE_SPDX,
    check_for_updates,
    is_newer_version,
    parse_github_release_payload,
    parse_semver,
)
from anime_meme.core.user_settings import (
    SETTINGS_PATH_ENV,
    UserSettings,
    load_user_settings,
    save_user_settings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_semver_comparison_and_github_release_parsing() -> None:
    """验证语义化版本号比较（含预发布版）与 GitHub Release JSON 解析。"""
    assert parse_semver("v0.2.0") > parse_semver("0.1.0")
    assert is_newer_version("v0.2.0", "0.1.0") is True
    assert is_newer_version("1.0.0", "1.0.0-rc1") is True
    assert is_newer_version("0.1.0", "0.1.0") is False
    assert is_newer_version("0.0.9", "0.1.0") is False

    payload = {
        "tag_name": "v0.2.0",
        "name": "v0.2.0 Release",
        "html_url": "https://github.com/RealRoller233/anime-meme-studio/releases/tag/v0.2.0",
        "body": "- 新增跨平台打包与帮助文档",
        "published_at": "2026-12-27T00:00:00Z",
        "assets": [
            {"name": "anime-meme-studio-0.2.0-windows-x64-portable.zip"},
            {"name": "anime-meme-studio_0.2.0_amd64.deb"},
        ],
    }
    res_new = parse_github_release_payload(payload, current_version="0.1.0")
    assert res_new.status == "update_available"
    assert res_new.latest_version == "0.2.0"
    assert len(res_new.asset_names) == 2
    assert "发现新版本" in res_new.message

    res_same = parse_github_release_payload(payload, current_version="0.2.0")
    assert res_same.status == "up_to_date"
    assert "已是最新版本" in res_same.message


def test_check_for_updates_offline_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """离线模拟 GitHub API 200 / 404 / 断网三种场景，均应平稳返回结构化结果。"""

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._buf = io.BytesIO(body)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    body = json.dumps({"tag_name": "v0.3.0", "name": "v0.3.0"}).encode("utf-8")
    monkeypatch.setattr(urllib.request, "urlopen", lambda _req, timeout=8.0: _FakeResp(body))
    ok_res = check_for_updates(current_version="0.1.0")
    assert ok_res.status == "update_available"
    assert ok_res.latest_version == "0.3.0"

    def _raise_404(_req: object, timeout: float = 8.0) -> object:
        raise urllib.error.HTTPError("https://api.github.com", 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _raise_404)
    res_404 = check_for_updates(current_version="0.1.0")
    assert res_404.status == "no_release"

    def _raise_offline(_req: object, timeout: float = 8.0) -> object:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_offline)
    res_err = check_for_updates(current_version="0.1.0")
    assert res_err.status == "error"
    assert "无法连接" in res_err.message


def test_auto_check_updates_setting_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证「启动时自动检查更新」偏好默认为 False，且持久化读写正常。"""
    settings_file = tmp_path / "settings.json"
    monkeypatch.setenv(SETTINGS_PATH_ENV, str(settings_file))

    assert load_user_settings().auto_check_updates is False
    save_user_settings(UserSettings(auto_check_updates=True))
    assert load_user_settings().auto_check_updates is True


def test_gplv3_license_and_packaging_manifests_integrity() -> None:
    """静态校验 GPLv3 LICENSE、PKGBUILD、桌面快捷方式、打包脚本与 release.yml 语法完整。"""
    license_path = PROJECT_ROOT / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in license_text
    assert "Version 3, 29 June 2007" in license_text
    assert APP_LICENSE_SPDX == "GPL-3.0-or-later"

    pkgbuild = (PROJECT_ROOT / "packaging" / "arch" / "PKGBUILD").read_text(encoding="utf-8")
    assert "pkgname=anime-meme-studio" in pkgbuild
    assert "license=('GPL-3.0-or-later')" in pkgbuild
    assert "'ffmpeg'" in pkgbuild
    assert "'pyside6'" in pkgbuild
    # 确保源码版 PKGBUILD 不再声明 AUR 专属包，纯 makepkg -si 即可通过官方仓库解析依赖
    assert "'python-pysubs2'" not in pkgbuild
    assert "'python-scenedetect'" not in pkgbuild
    assert "'python-click'" in pkgbuild
    assert "'python-platformdirs'" in pkgbuild
    assert "'python-tqdm'" in pkgbuild
    assert "'python-huggingface-hub'" not in pkgbuild

    pkgbuild_bin = (PROJECT_ROOT / "packaging" / "arch" / "PKGBUILD-bin").read_text(encoding="utf-8")
    assert "pkgname=anime-meme-studio-bin" in pkgbuild_bin
    assert "license=('GPL-3.0-or-later')" in pkgbuild_bin
    assert "'ffmpeg'" in pkgbuild_bin

    release_text = (PROJECT_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "innosetup" in release_text


def test_app_paths_system_level_install_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证脱离源码开发目录后（如 Windows/macOS 系统级安装）自动切至用户可写数据目录。"""
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "WinLocal"))
    assert get_user_data_dir(system="Windows") == tmp_path / "WinLocal" / "AnimeMemeStudio"
    assert "Application Support" in str(get_user_data_dir(system="Darwin"))

    # 模拟从非仓库目录（如 C:\Program Files 或 /Applications）启动
    non_dev_cwd = tmp_path / "installed_dir"
    non_dev_cwd.mkdir()
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "user_data"))
    assert get_default_models_dir(cwd=non_dev_cwd) == tmp_path / "user_data" / "models"
    assert get_default_library_db_path(cwd=non_dev_cwd) == tmp_path / "user_data" / "library.db"
    assert get_default_output_dir(cwd=non_dev_cwd).name == "AnimeMemeStudio"

    desktop = (
        PROJECT_ROOT / "packaging" / "linux" / "anime-meme-studio.desktop"
    ).read_text(encoding="utf-8")
    assert "[Desktop Entry]" in desktop
    assert "Exec=anime-meme-gui" in desktop

    rpm_spec = (
        PROJECT_ROOT / "packaging" / "linux" / "anime-meme-studio.rpm.spec"
    ).read_text(encoding="utf-8")
    assert "License:        GPL-3.0-or-later" in rpm_spec
    assert "Requires:       ffmpeg" in rpm_spec

    release_yml = PROJECT_ROOT / ".github" / "workflows" / "release.yml"
    workflow = yaml.safe_load(release_yml.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    assert "jobs" in workflow
    for required_job in ("test-gate", "build-windows", "build-macos", "build-linux", "publish-draft-release"):
        assert required_job in workflow["jobs"]
