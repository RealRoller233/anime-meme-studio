"""基于 PyAV 的跨平台流式视频读取模块。

严格采用生成器逐帧流式解码，严禁将整部视频一次性加载到内存；
支持按时间戳跳转区间、按目标帧率降频采样以及解码期等比例低清缩放。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av

from anime_meme.core.exceptions import ConfigError, VideoReadError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.video.models import DecodedFrame, VideoMetadata

logger = get_logger(__name__)

_AV_BASE_ERROR: type[BaseException] = getattr(
    av, "FFmpegError", getattr(av, "AVError", Exception)
)


def _validate_video_path(video_path: str | Path) -> Path:
    """校验视频路径存在且为普通文件。"""
    path = Path(video_path)
    if not path.exists():
        raise VideoReadError(f"视频文件不存在: {path}")
    if not path.is_file():
        raise VideoReadError(f"视频路径不是普通文件: {path}")
    return path


def _validate_finite_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    inclusive_min: bool = True,
) -> float:
    """校验有限浮点数（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"参数 {field_name} 必须为数字，实际为 {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"参数 {field_name} 必须为有限数值，当前值: {value!r}")
    if min_val is not None:
        if inclusive_min and result < min_val:
            raise ConfigError(f"参数 {field_name} 不能小于 {min_val}，当前值: {result}")
        if not inclusive_min and result <= min_val:
            raise ConfigError(f"参数 {field_name} 必须大于 {min_val}，当前值: {result}")
    return result


def _validate_min_int(value: Any, field_name: str, min_val: int) -> int:
    """校验不小于下限的整数（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"参数 {field_name} 必须为整数，实际为 {type(value).__name__}"
        )
    if value < min_val:
        raise ConfigError(f"参数 {field_name} 不能小于 {min_val}，当前值: {value}")
    return value


def validate_time_range(
    start_sec: float | None,
    end_sec: float | None,
) -> tuple[float | None, float | None]:
    """校验可选的起止时间区间参数。

    Args:
        start_sec: 起始秒数（>= 0.0）或 None。
        end_sec: 结束秒数（> 0.0 且大于 start_sec）或 None。

    Returns:
        tuple[float | None, float | None]: 校验后的 ``(start_sec, end_sec)``。

    Raises:
        ConfigError: 参数类型非法或区间倒置时抛出。
    """
    parsed_start = (
        _validate_finite_float(start_sec, "start_sec", min_val=0.0)
        if start_sec is not None
        else None
    )
    parsed_end = (
        _validate_finite_float(
            end_sec, "end_sec", min_val=0.0, inclusive_min=False
        )
        if end_sec is not None
        else None
    )
    if (
        parsed_start is not None
        and parsed_end is not None
        and parsed_end <= parsed_start
    ):
        raise ConfigError(
            f"时间范围无效: end_sec ({parsed_end}) 必须大于 start_sec ({parsed_start})"
        )
    return parsed_start, parsed_end


def _compute_scaled_size(
    src_width: int,
    src_height: int,
    max_width: int | None,
    max_height: int | None,
) -> tuple[int, int]:
    """根据最大宽高限制计算等比例缩小后的目标尺寸（只缩小不放大）。"""
    if max_width is None and max_height is None:
        return src_width, src_height

    scale = 1.0
    if max_width is not None and src_width > max_width:
        scale = min(scale, max_width / src_width)
    if max_height is not None and src_height > max_height:
        scale = min(scale, max_height / src_height)

    if scale >= 1.0:
        return src_width, src_height

    target_w = max(1, int(round(src_width * scale)))
    target_h = max(1, int(round(src_height * scale)))
    return target_w, target_h


def _extract_stream_fps(stream: av.video.stream.VideoStream) -> float:
    """尽量提取视频流的平均帧率，无法获取时返回 0.0。"""
    for rate in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        if rate is not None and float(rate) > 0.0:
            return float(rate)
    return 0.0


def _extract_duration_sec(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
) -> float:
    """提取视频总时长（秒），优先视频流时长，其次容器总时长。"""
    if stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
        if duration > 0.0:
            return duration
    if container.duration is not None and container.duration > 0:
        return float(container.duration / av.time_base)
    return 0.0


def probe_video(video_path: str | Path) -> VideoMetadata:
    """快速探测视频基础元信息，不解码全部帧。

    Args:
        video_path: 本地视频文件路径。

    Returns:
        VideoMetadata: 包含分辨率、帧率、时长、编解码器及字幕轨标志的元数据对象。

    Raises:
        VideoReadError: 文件不存在、无法打开、损坏或不含视频流时抛出。
    """
    path = _validate_video_path(video_path)

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise VideoReadError(f"文件不包含任何视频流: {path}")

            stream = container.streams.video[0]
            codec_ctx = getattr(stream, "cctx", stream.codec_context)
            width = int(codec_ctx.width or 0)
            height = int(codec_ctx.height or 0)
            if width <= 0 or height <= 0:
                raise VideoReadError(f"无法解析视频分辨率: {path}")

            fps = _extract_stream_fps(stream)
            duration_sec = _extract_duration_sec(container, stream)

            frame_count: int | None
            if stream.frames and stream.frames > 0:
                frame_count = int(stream.frames)
            elif duration_sec > 0.0 and fps > 0.0:
                frame_count = int(round(duration_sec * fps))
            else:
                frame_count = None

            codec_name = str(codec_ctx.name or "unknown")
            has_subtitle_stream = len(container.streams.subtitles) > 0

            metadata = VideoMetadata(
                path=path,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                frame_count=frame_count,
                codec_name=codec_name,
                has_subtitle_stream=has_subtitle_stream,
            )
            logger.debug("视频元信息探测完成: %s", metadata)
            return metadata
    except VideoReadError:
        raise
    except (_AV_BASE_ERROR, OSError, ValueError) as exc:
        raise VideoReadError(f"无法读取视频元信息 ({path}): {exc}") from exc


def iter_video_frames(
    video_path: str | Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    sample_fps: float | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> Iterator[DecodedFrame]:
    """以流式生成器方式逐帧解码视频，严禁整部视频载入内存。

    调用本函数时会先同步校验路径与参数合法性，随后返回一个惰性生成器；
    当调用方提前结束迭代或退出循环时，会自动关闭底层视频文件句柄。

    Args:
        video_path: 本地视频文件路径。
        start_sec: 可选起始秒数（含）；大于 0 时会先尝试快速 seek 跳转。
        end_sec: 可选结束秒数（不含）；到达后立即停止解码。
        sample_fps: 可选目标抽帧频率（帧/秒）；为 None 时输出区间内所有解码帧。
        max_width: 可选低清缩放最大宽度（像素，只缩小不放大）。
        max_height: 可选低清缩放最大高度（像素，只缩小不放大）。

    Returns:
        Iterator[DecodedFrame]: 逐帧产出的 ``DecodedFrame`` 迭代器。

    Raises:
        ConfigError: 时间区间、抽帧频率或缩放尺寸参数非法时抛出。
        VideoReadError: 文件缺失、损坏或解码异常时抛出。
    """
    path = _validate_video_path(video_path)
    parsed_start, parsed_end = validate_time_range(start_sec, end_sec)
    parsed_sample_fps = (
        _validate_finite_float(
            sample_fps, "sample_fps", min_val=0.0, inclusive_min=False
        )
        if sample_fps is not None
        else None
    )
    parsed_max_width = (
        _validate_min_int(max_width, "max_width", min_val=16)
        if max_width is not None
        else None
    )
    parsed_max_height = (
        _validate_min_int(max_height, "max_height", min_val=16)
        if max_height is not None
        else None
    )

    return _stream_frames(
        path=path,
        start_sec=parsed_start,
        end_sec=parsed_end,
        sample_fps=parsed_sample_fps,
        max_width=parsed_max_width,
        max_height=parsed_max_height,
    )


def _stream_frames(
    *,
    path: Path,
    start_sec: float | None,
    end_sec: float | None,
    sample_fps: float | None,
    max_width: int | None,
    max_height: int | None,
) -> Iterator[DecodedFrame]:
    """内部流式解码生成器实现。"""
    min_interval = (1.0 / sample_fps) if sample_fps is not None else None
    last_emitted_ts: float | None = None
    sequential_idx = 0

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise VideoReadError(f"文件不包含任何视频流: {path}")

            stream = container.streams.video[0]
            codec_ctx = getattr(stream, "cctx", stream.codec_context)
            codec_ctx.thread_type = "AUTO"
            fps = _extract_stream_fps(stream)

            if start_sec is not None and start_sec > 0.0:
                seek_offset = int(start_sec * av.time_base)
                try:
                    container.seek(seek_offset, backward=True, any_frame=False)
                except _AV_BASE_ERROR as exc:
                    logger.warning(
                        "视频 %s 跳转到 %.2fs 失败，回退为顺序过滤: %s",
                        path,
                        start_sec,
                        exc,
                    )

            for frame in container.decode(stream):
                if frame.time is not None:
                    timestamp_sec = float(frame.time)
                elif fps > 0.0:
                    timestamp_sec = sequential_idx / fps
                else:
                    timestamp_sec = 0.0

                if start_sec is not None and timestamp_sec < start_sec - 1e-6:
                    sequential_idx += 1
                    continue

                if end_sec is not None and timestamp_sec >= end_sec - 1e-6:
                    break

                if (
                    min_interval is not None
                    and last_emitted_ts is not None
                    and (timestamp_sec - last_emitted_ts) < min_interval - 1e-6
                ):
                    sequential_idx += 1
                    continue

                target_w, target_h = _compute_scaled_size(
                    frame.width, frame.height, max_width, max_height
                )
                if target_w != frame.width or target_h != frame.height:
                    rgb_frame = frame.reformat(
                        width=target_w, height=target_h, format="rgb24"
                    )
                    rgb = rgb_frame.to_ndarray(format="rgb24")
                else:
                    rgb = frame.to_ndarray(format="rgb24")

                frame_index = (
                    int(round(timestamp_sec * fps)) if fps > 0.0 else sequential_idx
                )
                last_emitted_ts = timestamp_sec
                sequential_idx += 1

                yield DecodedFrame(
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                    rgb=rgb,
                )
    except VideoReadError:
        raise
    except (_AV_BASE_ERROR, OSError, ValueError) as exc:
        raise VideoReadError(f"流式解码视频失败 ({path}): {exc}") from exc
