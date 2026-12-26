"""项目核心异常体系定义。

所有核心模块抛出的业务异常均继承自 ``AnimeMemeError``，
便于上层 CLI / GUI 按类别精准提示错误，避免笼统吞掉异常。
"""

from __future__ import annotations


class AnimeMemeError(Exception):
    """AI 动漫表情包生成引擎的顶层异常基类。"""


class ConfigError(AnimeMemeError):
    """配置文件读取、YAML 解析或参数校验失败时抛出。"""


class DependencyError(AnimeMemeError):
    """外部命令行工具（如 FFmpeg）或可选第三方库缺失时抛出。"""


class VideoReadError(AnimeMemeError):
    """视频文件无法打开、损坏或流式解码失败时抛出。"""


class SubtitleError(AnimeMemeError):
    """外挂或内嵌字幕读取、编码识别与解析失败时抛出。"""


class ExportError(AnimeMemeError):
    """静态图或动态图裁剪、编码与导出失败时抛出。"""


class TaskCancelledError(AnimeMemeError):
    """用户主动停止（取消）后台分析或导出任务时抛出的受控中断异常。"""
