"""基于 PyAV 的跨平台流式视频读取模块。

严格采用生成器逐帧流式解码，严禁将整部视频一次性加载到内存；
支持按时间戳跳转区间、按目标帧率降频采样以及解码期等比例低清缩放。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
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


def iter_frames_at_timestamps(
    video_path: str | Path,
    timestamps_sec: Sequence[float],
    *,
    seek_threshold_sec: float = 3.0,
) -> Iterator[DecodedFrame]:
    """按升序时间戳流式回取原分辨率帧（用于低清初筛后的高清按需导出）。

    仅打开一次视频容器：目标点间隔较远时自动使用 ``seek`` 跳转加速，
    间隔较近时顺序推进解码，全程仅缓存至多两帧，避免高分辨率内存暴涨。

    Args:
        video_path: 本地视频文件路径。
        timestamps_sec: 需要回取的时间戳列表（秒，将自动按升序处理）。
        seek_threshold_sec: 相邻目标点间隔超过该阈值（秒）时尝试关键帧跳转。

    Returns:
        Iterator[DecodedFrame]: 与升序时间戳一一对应的原分辨率 ``DecodedFrame``。

    Raises:
        ConfigError: 时间戳列表或跳转阈值参数非法时抛出。
        VideoReadError: 视频无法打开或解码失败时抛出。
    """
    path = _validate_video_path(video_path)
    threshold = _validate_finite_float(
        seek_threshold_sec, "seek_threshold_sec", min_val=0.0, inclusive_min=False
    )

    if isinstance(timestamps_sec, (str, bytes)):
        raise ConfigError("timestamps_sec 必须为时间戳数值序列，不能为字符串")

    parsed_targets = sorted(
        _validate_finite_float(ts, "timestamps_sec", min_val=0.0)
        for ts in timestamps_sec
    )
    return _stream_frames_at_timestamps(
        path=path,
        sorted_targets=parsed_targets,
        seek_threshold_sec=threshold,
    )


def _stream_frames_at_timestamps(
    *,
    path: Path,
    sorted_targets: list[float],
    seek_threshold_sec: float,
) -> Iterator[DecodedFrame]:
    """内部原画质按时间戳流式回取生成器。"""
    if not sorted_targets:
        return

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise VideoReadError(f"文件不包含任何视频流: {path}")

            stream = container.streams.video[0]
            codec_ctx = getattr(stream, "cctx", stream.codec_context)
            codec_ctx.thread_type = "AUTO"
            fps = _extract_stream_fps(stream)
            half_frame = (0.5 / fps) if fps > 0.0 else 0.04

            target_idx = 0
            total_targets = len(sorted_targets)
            last_decoded_ts: float | None = None
            prev_decoded: DecodedFrame | None = None
            sequential_idx = 0

            def _to_decoded(frame: av.VideoFrame, ts: float, seq: int) -> DecodedFrame:
                rgb = frame.to_ndarray(format="rgb24")
                f_idx = int(round(ts * fps)) if fps > 0.0 else seq
                return DecodedFrame(
                    frame_index=f_idx,
                    timestamp_sec=ts,
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                    rgb=rgb,
                )

            while target_idx < total_targets:
                next_target = sorted_targets[target_idx]
                should_seek = (
                    last_decoded_ts is None and next_target > seek_threshold_sec
                ) or (
                    last_decoded_ts is not None
                    and (next_target - last_decoded_ts) > seek_threshold_sec
                )

                if should_seek:
                    seek_sec = max(0.0, next_target - 0.5)
                    try:
                        container.seek(
                            int(seek_sec * av.time_base),
                            backward=True,
                            any_frame=False,
                        )
                        prev_decoded = None
                    except _AV_BASE_ERROR as exc:
                        logger.warning(
                            "回取原画质帧时跳转到 %.2fs 失败，继续顺序扫描: %s",
                            seek_sec,
                            exc,
                        )

                hit_end_of_stream = True
                for raw_frame in container.decode(stream):
                    if raw_frame.time is not None:
                        ts = float(raw_frame.time)
                    elif fps > 0.0:
                        ts = sequential_idx / fps
                    else:
                        ts = 0.0

                    last_decoded_ts = ts
                    sequential_idx += 1

                    # 若尚未接近当前目标，跳过昂贵的 rgb24 像素转换以节省 CPU
                    if ts < sorted_targets[target_idx] - max(half_frame * 3.0, 0.15):
                        continue

                    curr_decoded = _to_decoded(raw_frame, ts, sequential_idx - 1)

                    while target_idx < total_targets:
                        cur_target = sorted_targets[target_idx]
                        if ts + half_frame < cur_target:
                            break
                        # 在前一帧与当前帧之间选择时间戳更接近目标的一帧
                        if prev_decoded is not None and abs(
                            prev_decoded.timestamp_sec - cur_target
                        ) <= abs(curr_decoded.timestamp_sec - cur_target):
                            yield prev_decoded
                        else:
                            yield curr_decoded
                        target_idx += 1

                    prev_decoded = curr_decoded

                    if target_idx >= total_targets:
                        hit_end_of_stream = False
                        break

                    # 若下一目标点非常远，跳出内层 decode 循环触发下一次 seek
                    if (sorted_targets[target_idx] - ts) > seek_threshold_sec:
                        hit_end_of_stream = False
                        break

                if hit_end_of_stream:
                    # 若最后一个目标因微小浮点误差略超过流末尾，用末帧兜底
                    while target_idx < total_targets and prev_decoded is not None:
                        yield prev_decoded
                        target_idx += 1
                    break
    except VideoReadError:
        raise
    except (_AV_BASE_ERROR, OSError, ValueError) as exc:
        raise VideoReadError(f"按时间戳回取原画质帧失败 ({path}): {exc}") from exc


def iter_video_clip_segments(
    video_path: str | Path,
    windows: Sequence[tuple[float, float]],
    *,
    sample_fps: float | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
    seek_threshold_sec: float = 5.0,
) -> Iterator[tuple[int, list[DecodedFrame]]]:
    """单次打开视频容器并按升序时间窗流式抽取多个动作片段帧序列。

    相比对每段动图反复 ``av.open()`` + ``seek()``，本函数：
    1. 整个批次只打开一次视频容器并启用 FFmpeg 多线程解码（``thread_type="AUTO"``）；
    2. 对重叠滑窗（如 35% 重叠的长镜头候选段）自动复用已解码的重叠帧，避免重复解码；
    3. 每次产出后立即丢弃早于下一时间窗起点的帧，内存严格有界，绝不整片载入。

    Yields:
        tuple[int, list[DecodedFrame]]: ``(原始窗口索引, 该窗口采样帧列表)``。
    """
    path = _validate_video_path(video_path)
    if not windows:
        return
    if sample_fps is not None:
        sample_fps = _validate_finite_float(
            sample_fps, "sample_fps", min_val=0.0, inclusive_min=False
        )
    if max_width is not None:
        max_width = _validate_min_int(max_width, "max_width", 16)
    if max_height is not None:
        max_height = _validate_min_int(max_height, "max_height", 16)
    seek_threshold_sec = _validate_finite_float(
        seek_threshold_sec, "seek_threshold_sec", min_val=0.5, inclusive_min=True
    )

    ordered: list[tuple[int, float, float]] = []
    for idx, (s, e) in enumerate(windows):
        s_val = max(0.0, float(s))
        e_val = max(s_val, float(e))
        ordered.append((idx, s_val, e_val))
    ordered.sort(key=lambda item: (item[1], item[2], item[0]))

    min_interval = (1.0 / sample_fps) if sample_fps is not None else None

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise VideoReadError(f"文件不包含任何视频流: {path}")

            stream = container.streams.video[0]
            codec_ctx = getattr(stream, "cctx", stream.codec_context)
            codec_ctx.thread_type = "AUTO"
            fps = _extract_stream_fps(stream)

            buffer: list[DecodedFrame] = []
            frame_iter: Iterator[av.VideoFrame] = iter(container.decode(stream))
            last_raw_ts: float | None = None
            last_buffered_ts: float | None = None
            sequential_idx = 0
            eof = False

            def _seek_to(target_sec: float) -> None:
                nonlocal frame_iter, last_raw_ts, last_buffered_ts, eof
                seek_pos = max(0.0, target_sec - 0.5)
                try:
                    container.seek(
                        int(seek_pos * av.time_base),
                        backward=True,
                        any_frame=False,
                    )
                    buffer.clear()
                    frame_iter = iter(container.decode(stream))
                    last_raw_ts = None
                    last_buffered_ts = None
                    eof = False
                except _AV_BASE_ERROR as exc:
                    logger.warning(
                        "批量片段解码跳转到 %.2fs 失败，继续顺序扫描: %s",
                        seek_pos,
                        exc,
                    )

            for pos, (orig_idx, w_start, w_end) in enumerate(ordered):
                if w_end <= w_start + 1e-6:
                    yield (orig_idx, [])
                    continue

                need_seek = False
                if last_raw_ts is None:
                    need_seek = w_start > seek_threshold_sec
                elif w_start > last_raw_ts + seek_threshold_sec:
                    need_seek = True
                elif buffer and w_start < buffer[0].timestamp_sec - 0.25:
                    need_seek = True
                elif not buffer and w_start < last_raw_ts - 0.25:
                    need_seek = True

                if need_seek:
                    _seek_to(w_start)

                while not eof and (last_raw_ts is None or last_raw_ts < w_end - 1e-6):
                    try:
                        raw_frame = next(frame_iter)
                    except StopIteration:
                        eof = True
                        break

                    if raw_frame.time is not None:
                        ts = float(raw_frame.time)
                    elif fps > 0.0:
                        ts = sequential_idx / fps
                    else:
                        ts = 0.0
                    last_raw_ts = ts
                    sequential_idx += 1

                    # 跳过离当前窗口起点尚远的帧，省去昂贵的 RGB 像素格式转换
                    if ts < w_start - 0.25:
                        continue
                    if (
                        min_interval is not None
                        and last_buffered_ts is not None
                        and (ts - last_buffered_ts) < min_interval - 1e-6
                    ):
                        continue

                    target_w, target_h = _compute_scaled_size(
                        raw_frame.width, raw_frame.height, max_width, max_height
                    )
                    if target_w != raw_frame.width or target_h != raw_frame.height:
                        rgb = raw_frame.reformat(
                            width=target_w, height=target_h, format="rgb24"
                        ).to_ndarray(format="rgb24")
                    else:
                        rgb = raw_frame.to_ndarray(format="rgb24")

                    f_idx = int(round(ts * fps)) if fps > 0.0 else sequential_idx
                    buffer.append(
                        DecodedFrame(
                            frame_index=f_idx,
                            timestamp_sec=ts,
                            width=int(rgb.shape[1]),
                            height=int(rgb.shape[0]),
                            rgb=rgb,
                        )
                    )
                    last_buffered_ts = ts

                seg_frames = [
                    f
                    for f in buffer
                    if (w_start - 1e-6) <= f.timestamp_sec < (w_end - 1e-6)
                ]
                yield (orig_idx, seg_frames)

                # 立即裁剪早于下一时间窗起点的帧，严格限制内存峰值
                if pos + 1 < len(ordered):
                    next_start = ordered[pos + 1][1]
                    prune_before = next_start - 0.25
                    buffer = [f for f in buffer if f.timestamp_sec >= prune_before]
                else:
                    buffer.clear()
    except VideoReadError:
        raise
    except (_AV_BASE_ERROR, OSError, ValueError) as exc:
        raise VideoReadError(f"批量流式抽取视频片段失败 ({path}): {exc}") from exc
