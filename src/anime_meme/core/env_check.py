"""运行环境自检模块。

提供跨平台基础运行环境探测（Python 版本、操作系统、FFmpeg 可用性与
ONNX Runtime 执行后端列表），供命令行与后续 UI 初始化诊断使用。
本模块属于纯 Python 核心层，严禁依赖任何 GUI 框架。
"""

from __future__ import annotations

import importlib
import logging
import platform
from typing import TypedDict

from anime_meme.core.ffmpeg_utils import resolve_ffmpeg_binary

logger = logging.getLogger(__name__)


class EnvironmentInfo(TypedDict):
    """运行环境自检结果字典结构。"""

    python_version: str
    platform_system: str
    ffmpeg_available: bool
    onnxruntime_providers: list[str]


def _get_onnxruntime_providers() -> list[str]:
    """查询当前环境可用的 ONNX Runtime 执行提供器列表。

    若尚未安装 ``onnxruntime``，记录日志并返回空列表，不中断基础环境检查。

    Returns:
        list[str]: 可用的执行提供器名称列表（如 ``["CPUExecutionProvider"]``）。
    """
    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError:
        logger.info("未检测到 onnxruntime，跳过推理后端探测。")
        return []

    get_providers = getattr(ort, "get_available_providers", None)
    if not callable(get_providers):
        logger.warning("已导入 onnxruntime，但缺少 get_available_providers 接口。")
        return []

    return [str(provider) for provider in get_providers()]


def check_environment() -> EnvironmentInfo:
    """检查当前运行环境的关键依赖与平台信息。

    Returns:
        EnvironmentInfo: 包含以下字段的环境信息字典：
            - ``python_version``: 当前 Python 解释器版本号（如 ``"3.12.16"``）。
            - ``platform_system``: 操作系统名称（如 ``"Linux"``、``"Windows"``、``"Darwin"``）。
            - ``ffmpeg_available``: 系统 PATH 中是否可找到 ``ffmpeg`` 可执行文件。
            - ``onnxruntime_providers``: ONNX Runtime 当前可用的执行后端列表。
    """
    python_version = platform.python_version()
    platform_system = platform.system()
    ffmpeg_available = resolve_ffmpeg_binary() is not None
    onnxruntime_providers = _get_onnxruntime_providers()

    if not ffmpeg_available:
        logger.warning("未在系统 PATH 或自定义配置中找到 ffmpeg 可执行文件。")

    info: EnvironmentInfo = {
        "python_version": python_version,
        "platform_system": platform_system,
        "ffmpeg_available": ffmpeg_available,
        "onnxruntime_providers": onnxruntime_providers,
    }
    logger.debug("环境自检完成: %s", info)
    return info
