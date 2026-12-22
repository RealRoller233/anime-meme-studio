"""基于 PySceneDetect（PyAV 后端）的动漫镜头切分模块。

默认采用 ``AdaptiveDetector``，通过局部滑窗自适应阈值降低动漫快速运镜、
闪烁特效带来的碎镜头误切；对于无任何切点的单镜头视频，兜底返回覆盖
完整分析区间的单个 ``SceneSegment``，避免后续流程出现 0 输出。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from enum import Enum
from pathlib import Path
from typing import Any

from scenedetect import (
    AdaptiveDetector,
    ContentDetector,
    FrameTimecode,
    SceneManager,
    open_video,
)

from anime_meme.core.exceptions import ConfigError, VideoReadError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.video.models import SceneSegment
from anime_meme.core.video.reader import probe_video, validate_time_range

logger = get_logger(__name__)

DEFAULT_ADAPTIVE_THRESHOLD = 3.0
DEFAULT_CONTENT_THRESHOLD = 27.0


class SceneDetectorMode(str, Enum):
    """镜头切分算法模式。"""

    ADAPTIVE = "adaptive"
    CONTENT = "content"


def _parse_detector_mode(mode: SceneDetectorMode | str) -> SceneDetectorMode:
    """校验并规范化镜头切分算法模式。"""
    if isinstance(mode, SceneDetectorMode):
        return mode
    if isinstance(mode, str):
        try:
            return SceneDetectorMode(mode.strip().lower())
        except ValueError as exc:
            valid = ", ".join(item.value for item in SceneDetectorMode)
            raise ConfigError(
                f"不支持的镜头切分模式 {mode!r}，可选值: {valid}"
            ) from exc
    raise ConfigError(
        f"参数 mode 必须为 SceneDetectorMode 或字符串，实际为 {type(mode).__name__}"
    )


def _validate_positive_float(value: Any, field_name: str) -> float:
    """校验正的有限浮点数（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"参数 {field_name} 必须为数字，实际为 {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ConfigError(f"参数 {field_name} 必须为大于 0 的有限数值，当前值: {value!r}")
    return result


def _validate_downscale(value: Any) -> int:
    """校验降采样倍率（正整数，默认 2 以提升切分速度）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"参数 downscale 必须为正整数，当前值: {value!r}")
    return value


def detect_scenes(
    video_path: str | Path,
    *,
    mode: SceneDetectorMode | str = SceneDetectorMode.ADAPTIVE,
    start_sec: float | None = None,
    end_sec: float | None = None,
    threshold: float | None = None,
    min_scene_len_sec: float = 0.5,
    downscale: int = 2,
) -> list[SceneSegment]:
    """对输入视频执行流式镜头切分并返回连续镜头列表。

    Args:
        video_path: 本地视频文件路径。
        mode: 切分模式，默认 ``adaptive``（对动漫闪烁/运镜更稳健），可选 ``content``。
        start_sec: 可选起始分析时间（秒）。
        end_sec: 可选结束分析时间（秒）。
        threshold: 可选自定义切分阈值；为 None 时按模式采用推荐默认值。
        min_scene_len_sec: 单个镜头允许的最短持续时长（秒），默认 0.5 秒。
        downscale: 切分阶段图像降采样倍率（>= 1），默认 2。

    Returns:
        list[SceneSegment]: 按时间顺序排列的镜头区间列表；即使视频无切换，
        也会兜底返回覆盖有效分析区间的 1 个 ``SceneSegment``。

    Raises:
        ConfigError: 切分模式、阈值、时间区间等参数非法时抛出。
        VideoReadError: 视频打开或解码失败时抛出。
    """
    parsed_mode = _parse_detector_mode(mode)
    parsed_start, parsed_end = validate_time_range(start_sec, end_sec)
    parsed_threshold = (
        _validate_positive_float(threshold, "threshold")
        if threshold is not None
        else None
    )
    parsed_min_scene_len_sec = _validate_positive_float(
        min_scene_len_sec, "min_scene_len_sec"
    )
    parsed_downscale = _validate_downscale(downscale)

    metadata = probe_video(video_path)
    effective_fps = metadata.fps if metadata.fps > 0.0 else 24.0
    min_scene_len_frames = max(1, int(round(parsed_min_scene_len_sec * effective_fps)))

    if parsed_mode is SceneDetectorMode.ADAPTIVE:
        detector = AdaptiveDetector(
            adaptive_threshold=(
                parsed_threshold
                if parsed_threshold is not None
                else DEFAULT_ADAPTIVE_THRESHOLD
            ),
            min_scene_len=min_scene_len_frames,
        )
    else:
        detector = ContentDetector(
            threshold=(
                parsed_threshold
                if parsed_threshold is not None
                else DEFAULT_CONTENT_THRESHOLD
            ),
            min_scene_len=min_scene_len_frames,
        )

    video = None
    try:
        video = open_video(str(metadata.path), backend="pyav")
        video_fps = float(video.frame_rate) if video.frame_rate else effective_fps

        if parsed_start is not None and parsed_start > 0.0:
            video.seek(FrameTimecode(parsed_start, video_fps))

        end_timecode = (
            FrameTimecode(parsed_end, video_fps) if parsed_end is not None else None
        )

        scene_manager = SceneManager()
        scene_manager.add_detector(detector)
        scene_manager.auto_downscale = False
        scene_manager.downscale = parsed_downscale

        scene_manager.detect_scenes(
            video=video,
            end_time=end_timecode,
            show_progress=False,
        )
        raw_scenes = scene_manager.get_scene_list(start_in_scene=True)
    except (ConfigError, VideoReadError):
        raise
    except Exception as exc:
        raise VideoReadError(f"视频镜头切分失败 ({metadata.path}): {exc}") from exc
    finally:
        if video is not None:
            # 显式关闭 PyAV 底层容器句柄，避免跨平台（尤其是 Windows）文件锁残留
            container = getattr(video, "_container", None)
            if container is not None and hasattr(container, "close"):
                container.close()

    segments: list[SceneSegment] = []
    for idx, (start_tc, end_tc) in enumerate(raw_scenes):
        start_val = (
            float(start_tc.seconds)
            if hasattr(start_tc, "seconds")
            else float(start_tc.get_seconds())
        )
        end_val = (
            float(end_tc.seconds)
            if hasattr(end_tc, "seconds")
            else float(end_tc.get_seconds())
        )
        start_f = (
            int(start_tc.frame_num)
            if hasattr(start_tc, "frame_num")
            else int(start_tc.get_frames())
        )
        end_f = (
            int(end_tc.frame_num)
            if hasattr(end_tc, "frame_num")
            else int(end_tc.get_frames())
        )
        segments.append(
            SceneSegment(
                scene_index=idx,
                start_sec=start_val,
                end_sec=end_val,
                start_frame=start_f,
                end_frame=end_f,
            )
        )

    if not segments:
        fallback_start = parsed_start or 0.0
        fallback_end = (
            min(parsed_end, metadata.duration_sec)
            if parsed_end is not None and metadata.duration_sec > 0.0
            else (parsed_end if parsed_end is not None else metadata.duration_sec)
        )
        if fallback_end < fallback_start:
            fallback_end = fallback_start
        segments.append(
            SceneSegment(
                scene_index=0,
                start_sec=fallback_start,
                end_sec=fallback_end,
                start_frame=int(round(fallback_start * effective_fps)),
                end_frame=int(round(fallback_end * effective_fps)),
            )
        )

    logger.info(
        "镜头切分完成 (%s, mode=%s): 共识别 %d 个镜头",
        metadata.path.name,
        parsed_mode.value,
        len(segments),
    )
    return segments
