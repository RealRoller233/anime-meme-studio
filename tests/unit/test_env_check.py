"""运行环境自检模块（env_check）的单元测试。"""

from __future__ import annotations

import platform
import shutil
import sys
import types

import pytest

from anime_meme.core import ffmpeg_utils
from anime_meme.core.env_check import check_environment


def test_check_environment_returns_expected_schema() -> None:
    """验证环境自检返回完整的字段与正确的数据类型。"""
    result = check_environment()

    assert set(result.keys()) == {
        "python_version",
        "platform_system",
        "ffmpeg_available",
        "onnxruntime_providers",
    }
    assert result["python_version"] == platform.python_version()
    assert result["platform_system"] == platform.system()
    assert isinstance(result["ffmpeg_available"], bool)
    assert isinstance(result["onnxruntime_providers"], list)
    assert all(isinstance(item, str) for item in result["onnxruntime_providers"])


def test_check_environment_when_ffmpeg_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模拟系统缺少 ffmpeg 时，ffmpeg_available 应为 False。"""
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    monkeypatch.setattr(ffmpeg_utils, "_discover_fallback_ffmpeg", lambda _sys: None)

    result = check_environment()

    assert result["ffmpeg_available"] is False


def test_check_environment_when_onnxruntime_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模拟未安装 onnxruntime 时，应平稳返回空列表而不抛出异常。"""
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    result = check_environment()

    assert result["onnxruntime_providers"] == []


def test_check_environment_when_onnxruntime_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模拟已安装 onnxruntime 时，应正确返回其执行提供器列表。"""
    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"]
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    result = check_environment()

    assert result["onnxruntime_providers"] == [
        "CPUExecutionProvider",
        "CUDAExecutionProvider",
    ]
