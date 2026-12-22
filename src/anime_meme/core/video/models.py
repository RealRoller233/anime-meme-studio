"""视频流式读取与镜头切分的核心数据结构。

本模块仅定义轻量不可变数据载体，属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """视频文件基础元信息。

    Attributes:
        path: 视频文件路径。
        width: 视频画面宽度（像素）。
        height: 视频画面高度（像素）。
        fps: 视频平均帧率（帧/秒）。
        duration_sec: 视频总时长（秒）；容器未标注时可能为 0.0。
        frame_count: 视频总帧数（若容器未标注且无法估算则为 None）。
        codec_name: 视频流编码器名称（如 ``"h264"``、``"hevc"``）。
        has_subtitle_stream: 容器是否包含内嵌字幕轨（为后续字幕模块预留）。
    """

    path: Path
    width: int
    height: int
    fps: float
    duration_sec: float
    frame_count: int | None
    codec_name: str
    has_subtitle_stream: bool


@dataclass(frozen=True)
class DecodedFrame:
    """流式解码产出的单帧图像数据。

    Attributes:
        frame_index: 该帧在原视频时间轴上的逻辑帧序号（从 0 开始）。
        timestamp_sec: 该帧的呈现时间戳（秒）。
        width: 当前输出帧宽度（若启用了低清缩放，则为缩放后宽度）。
        height: 当前输出帧高度（若启用了低清缩放，则为缩放后高度）。
        rgb: RGB 排列的图像数组，形状为 ``(height, width, 3)``，数据类型 ``uint8``。
    """

    frame_index: int
    timestamp_sec: float
    width: int
    height: int
    rgb: np.ndarray


@dataclass(frozen=True)
class SceneSegment:
    """镜头切分产出的单个连续镜头区间。

    Attributes:
        scene_index: 镜头序号（从 0 开始连续递增）。
        start_sec: 镜头起始时间（秒，含）。
        end_sec: 镜头结束时间（秒，不含或边界终点）。
        start_frame: 镜头起始帧号。
        end_frame: 镜头结束帧号。
    """

    scene_index: int
    start_sec: float
    end_sec: float
    start_frame: int
    end_frame: int

    @property
    def duration_sec(self) -> float:
        """返回该镜头的持续时长（秒）。"""
        return max(0.0, self.end_sec - self.start_sec)
