"""基于 GitHub Releases API 的跨平台版本更新检查模块（纯 Python 标准库，严禁导入 PySide6）。

设计原则：
- 仅在用户主动点击「立即检查更新」或显式勾选「启动时自动检查更新」时联网查询；
- 绝不静默下载或覆盖本地可执行文件，发现新版本后展示更新日志并引导至官方 Release 页面；
- 断网、尚未发布首个 Release（404）或 GitHub API 限流时均平滑返回友好中文提示。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from anime_meme import __version__
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)

GITHUB_REPO_OWNER = "RealRoller233"
GITHUB_REPO_NAME = "anime-meme-studio"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}"
GITHUB_RELEASES_URL = f"{GITHUB_REPO_URL}/releases"
GITHUB_LATEST_RELEASE_API = (
    f"https://api.github.com/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/releases/latest"
)
APP_LICENSE_SPDX = "GPL-3.0-or-later"

_SEMVER_RE = re.compile(
    r"^\s*[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-+.]?(.*))?\s*$"
)


@dataclass(frozen=True)
class UpdateCheckResult:
    """单次版本更新检查的结构化返回结果。"""

    status: str  # "update_available" | "up_to_date" | "no_release" | "error"
    current_version: str
    latest_version: str | None
    release_name: str
    release_url: str
    release_notes: str
    published_at: str
    asset_names: tuple[str, ...]
    message: str


def parse_semver(version_str: str) -> tuple[int, int, int, int, str]:
    """将语义化版本号（如 ``v0.2.0``、``1.0.0-rc1``）解析为可比较元组。

    说明：正式版第 4 位标记为 ``1``，预发布版标记为 ``0``，确保 ``1.0.0 > 1.0.0-rc1``。
    """
    match = _SEMVER_RE.match(version_str.strip())
    if not match:
        return (0, 0, 0, 0, version_str.strip())
    major = int(match.group(1) or 0)
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    suffix = (match.group(4) or "").strip().lower()
    is_final = 0 if suffix else 1
    return (major, minor, patch, is_final, suffix)


def is_newer_version(latest_version: str, current_version: str) -> bool:
    """判断 ``latest_version`` 是否严格高于 ``current_version``。"""
    return parse_semver(latest_version) > parse_semver(current_version)


def parse_github_release_payload(
    payload: Mapping[str, Any],
    *,
    current_version: str = __version__,
) -> UpdateCheckResult:
    """解析 GitHub Releases Latest API 返回的 JSON 字典。"""
    raw_tag = str(payload.get("tag_name") or "").strip()
    if not raw_tag:
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            latest_version=None,
            release_name="",
            release_url=GITHUB_RELEASES_URL,
            release_notes="",
            published_at="",
            asset_names=(),
            message="GitHub Release 响应缺少版本号（tag_name）。",
        )

    latest_clean = raw_tag.lstrip("vV")
    release_name = str(payload.get("name") or raw_tag).strip()
    release_url = str(payload.get("html_url") or GITHUB_RELEASES_URL).strip()
    release_notes = str(payload.get("body") or "").strip()
    published_at = str(payload.get("published_at") or "").strip()

    assets_raw = payload.get("assets")
    asset_names: list[str] = []
    if isinstance(assets_raw, list):
        for item in assets_raw:
            if isinstance(item, Mapping) and item.get("name"):
                asset_names.append(str(item["name"]))

    if is_newer_version(latest_clean, current_version):
        msg = f"发现新版本 v{latest_clean}（当前 v{current_version}），可前往 GitHub Releases 下载更新。"
        status = "update_available"
    else:
        msg = f"当前已是最新版本（v{current_version}，远端最新 v{latest_clean}）。"
        status = "up_to_date"

    return UpdateCheckResult(
        status=status,
        current_version=current_version,
        latest_version=latest_clean,
        release_name=release_name,
        release_url=release_url,
        release_notes=release_notes,
        published_at=published_at,
        asset_names=tuple(asset_names),
        message=msg,
    )


def check_for_updates(
    *,
    current_version: str = __version__,
    api_url: str = GITHUB_LATEST_RELEASE_API,
    timeout_sec: float = 8.0,
) -> UpdateCheckResult:
    """联网查询 GitHub 最新 Release 并与当前版本对比（永不抛出未捕获异常）。"""
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"AnimeMemeStudio/{current_version}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_bytes = resp.read()
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("Release 响应不是有效的 JSON 对象")
        return parse_github_release_payload(payload, current_version=current_version)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return UpdateCheckResult(
                status="no_release",
                current_version=current_version,
                latest_version=None,
                release_name="",
                release_url=GITHUB_RELEASES_URL,
                release_notes="",
                published_at="",
                asset_names=(),
                message=f"当前版本 v{current_version}（GitHub 仓库尚未发布正式 Release 版本）。",
            )
        if exc.code in (403, 429):
            msg = "GitHub API 访问频次受限，请稍后再试或直接点击按钮打开 Releases 页面查看。"
        else:
            msg = f"检查更新失败（HTTP {exc.code}），请稍后重试。"
        logger.warning("检查更新 HTTP 异常: %s", exc)
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            latest_version=None,
            release_name="",
            release_url=GITHUB_RELEASES_URL,
            release_notes="",
            published_at="",
            asset_names=(),
            message=msg,
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("检查更新网络或解析异常: %s", exc)
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            latest_version=None,
            release_name="",
            release_url=GITHUB_RELEASES_URL,
            release_notes="",
            published_at="",
            asset_names=(),
            message=f"无法连接到 GitHub 检查更新（{exc}），请检查网络或代理设置。",
        )
