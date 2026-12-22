"""场景感知的流式混合自适应抽帧模块。

结合镜头切分结果与低清便宜质检，以单遍流式解码、常量级内存占用完成：
- 自动剔除黑屏、白屏、纯色和极模糊帧；
- 静止镜头低频保底采样（保护平静/三无表情镜头，减少重复帧）；
- 画面剧烈变化时触发峰值补采（捕捉瞬时颜艺与关键动作）。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from anime_meme.core.config import SelectionProfile
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.video.models import SceneSegment
from anime_meme.core.video.reader import (
    iter_video_frames,
    probe_video,
    validate_time_range,
)
from anime_meme.core.video.scene_detector import detect_scenes
from anime_meme.core.vision.models import (
    SampledFrame,
    SampleReason,
    SamplingConfig,
)
from anime_meme.core.vision.quality import (
    compute_frame_motion,
    compute_local_motion,
    evaluate_frame_quality,
    to_eval_gray,
)

logger = get_logger(__name__)


def _advance_scene_index(
    scenes: Sequence[SceneSegment],
    scene_ptr: int,
    timestamp_sec: float,
) -> int:
    """随单调递增的时间戳前移镜头指针，定位当前帧所属镜头索引。"""
    total = len(scenes)
    while scene_ptr + 1 < total and timestamp_sec >= scenes[scene_ptr].end_sec - 1e-6:
        scene_ptr += 1
    return scene_ptr


def iter_adaptive_frames(
    video_path: str | Path,
    *,
    scenes: Sequence[SceneSegment] | None = None,
    config: SamplingConfig | None = None,
    selection_profile: SelectionProfile | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    keep_rgb: bool = True,
) -> Iterator[SampledFrame]:
    """流式执行场景感知的混合自适应抽帧，严禁将整部视频加载进内存。

    调用本函数时会同步校验路径与参数，随后返回惰性生成器。若未显式传入
    ``scenes``，将自动调用 ``detect_scenes`` 切分镜头后再进行单遍流式抽帧。

    Args:
        video_path: 本地视频文件路径。
        scenes: 可选预先切分好的镜头区间列表；为 None 时自动切分。
        config: 可选抽帧参数配置；为 None 时根据 ``selection_profile.analysis_preset``
            生成推荐默认值。
        selection_profile: 可选筛选配置，用于联动分析档位与起止时间范围。
        start_sec: 可选起始秒数（优先级高于 ``selection_profile.start_sec``）。
        end_sec: 可选结束秒数（优先级高于 ``selection_profile.end_sec``）。
        keep_rgb: 是否在产出的 ``SampledFrame`` 中保留低清 RGB 图像数组。

    Returns:
        Iterator[SampledFrame]: 按时间顺序惰性产出的候选抽帧迭代器。

    Raises:
        ConfigError: 配置参数或时间区间不合法时抛出。
        VideoReadError: 视频无法读取或解码失败时抛出。
    """
    if not isinstance(keep_rgb, bool):
        raise ConfigError(f"keep_rgb 必须为布尔值，实际为 {type(keep_rgb).__name__}")

    if config is not None:
        if not isinstance(config, SamplingConfig):
            raise ConfigError("config 必须为 SamplingConfig 实例")
        effective_config = config
    elif selection_profile is not None:
        effective_config = SamplingConfig.from_analysis_preset(
            selection_profile.analysis_preset
        )
    else:
        effective_config = SamplingConfig()

    raw_start = (
        start_sec
        if start_sec is not None
        else (selection_profile.start_sec if selection_profile is not None else None)
    )
    raw_end = (
        end_sec
        if end_sec is not None
        else (selection_profile.end_sec if selection_profile is not None else None)
    )
    effective_start, effective_end = validate_time_range(raw_start, raw_end)

    metadata = probe_video(video_path)

    return _stream_adaptive_frames(
        video_path=metadata.path,
        scenes=list(scenes) if scenes is not None else None,
        config=effective_config,
        start_sec=effective_start,
        end_sec=effective_end,
        keep_rgb=keep_rgb,
    )


def _stream_adaptive_frames(
    *,
    video_path: Path,
    scenes: list[SceneSegment] | None,
    config: SamplingConfig,
    start_sec: float | None,
    end_sec: float | None,
    keep_rgb: bool,
) -> Iterator[SampledFrame]:
    """内部单遍流式混合自适应抽帧生成器。"""
    resolved_scenes = (
        scenes
        if scenes is not None
        else detect_scenes(
            video_path,
            start_sec=start_sec,
            end_sec=end_sec,
        )
    )
    if not resolved_scenes:
        logger.warning("视频 %s 未提供任何有效镜头区间，跳过抽帧。", video_path)
        return

    resolved_scenes = sorted(resolved_scenes, key=lambda seg: seg.start_sec)

    scene_ptr = 0
    active_scene_index: int | None = None
    prev_gray: np.ndarray | None = None
    prev_luma: float | None = None
    last_sampled_ts: float | None = None
    scene_sample_count = 0
    pending_settle_sample: SampledFrame | None = None

    scanned_count = 0
    rejected_count = 0
    sampled_count = 0

    frame_stream = iter_video_frames(
        video_path,
        start_sec=start_sec,
        end_sec=end_sec,
        sample_fps=config.scan_fps,
        max_width=config.scan_max_width,
        max_height=config.scan_max_height,
    )

    for frame in frame_stream:
        scanned_count += 1
        scene_ptr = _advance_scene_index(resolved_scenes, scene_ptr, frame.timestamp_sec)
        current_scene = resolved_scenes[scene_ptr]

        if active_scene_index != current_scene.scene_index:
            # 若上一镜头在稳定/淡入窗口内就结束（或后半段全被质检拦截），兜底产出暂存最佳帧
            if pending_settle_sample is not None and scene_sample_count == 0:
                sampled_count += 1
                yield pending_settle_sample

            active_scene_index = current_scene.scene_index
            prev_gray = None
            prev_luma = None
            last_sampled_ts = None
            scene_sample_count = 0
            pending_settle_sample = None

        eval_gray = to_eval_gray(frame.rgb, eval_width=config.quality.eval_width)
        quality = evaluate_frame_quality(
            frame.rgb, config.quality, precomputed_gray=eval_gray
        )
        if not quality.passed:
            rejected_count += 1
            # 即使前几帧因过黑/纯暗被质检拦截，仍更新 prev_luma 以便准确识别随后的淡入过程
            prev_luma = quality.mean_luma
            continue

        global_motion = (
            compute_frame_motion(prev_gray, eval_gray, ignore_global_fade=True)
            if prev_gray is not None
            else 0.0
        )
        local_motion = (
            compute_local_motion(
                prev_gray,
                eval_gray,
                top_ratio=config.local_motion_top_ratio,
                ignore_global_fade=True,
            )
            if prev_gray is not None
            else 0.0
        )
        luma_delta = (quality.mean_luma - prev_luma) if prev_luma is not None else 0.0
        effective_motion = max(global_motion, local_motion)
        prev_gray = eval_gray
        prev_luma = quality.mean_luma

        reason: SampleReason | None = None
        if scene_sample_count == 0:
            scene_elapsed = frame.timestamp_sec - current_scene.start_sec
            # 1) 长镜头跳过刚切入极短的不稳定过渡期
            in_settle_window = (
                config.scene_settle_sec > 0.0
                and current_scene.duration_sec >= max(config.scene_settle_sec * 2.4, 0.6)
                and scene_elapsed < config.scene_settle_sec - 1e-6
            )
            # 2) 若镜头正处于黑屏/暗态单调淡入（亮度连续快速上升），等待亮度趋稳再取清晰首帧
            is_fading_in = (
                scene_elapsed < min(current_scene.duration_sec * 0.75, 1.8)
                and luma_delta >= 6.0
                and effective_motion < config.local_motion_threshold
            )
            if in_settle_window or is_fading_in:
                # 兜底暂存帧优先保留更亮（若正在淡入）或更清晰的一帧
                should_replace = (
                    pending_settle_sample is None
                    or (is_fading_in and quality.mean_luma > pending_settle_sample.quality.mean_luma)
                    or quality.sharpness > pending_settle_sample.quality.sharpness
                )
                if should_replace:
                    pending_settle_sample = SampledFrame(
                        scene_index=current_scene.scene_index,
                        frame_index=frame.frame_index,
                        timestamp_sec=frame.timestamp_sec,
                        width=frame.width,
                        height=frame.height,
                        reason=SampleReason.SCENE_START,
                        quality=quality,
                        motion_score=effective_motion,
                        rgb=frame.rgb if keep_rgb else None,
                    )
                continue
            reason = SampleReason.SCENE_START
            pending_settle_sample = None
        else:
            assert last_sampled_ts is not None
            elapsed = frame.timestamp_sec - last_sampled_ts
            motion_triggered = (
                global_motion >= config.motion_threshold
                or local_motion >= config.local_motion_threshold
            )
            if motion_triggered and elapsed >= config.burst_min_interval_sec - 1e-6:
                reason = SampleReason.MOTION_PEAK
            elif elapsed >= config.static_interval_sec - 1e-6:
                reason = SampleReason.STATIC_INTERVAL
            elif (
                scene_sample_count == 1
                and current_scene.duration_sec >= 0.8
                and (frame.timestamp_sec - current_scene.start_sec)
                >= current_scene.duration_sec * 0.55 - 1e-6
                and elapsed >= max(config.burst_min_interval_sec, 0.45) - 1e-6
            ):
                # 短中镜头若进入后半段仍仅有 1 帧，保底补采避免漏掉后半段转正画面
                reason = SampleReason.STATIC_INTERVAL

        if reason is None:
            continue

        last_sampled_ts = frame.timestamp_sec
        scene_sample_count += 1
        sampled_count += 1

        yield SampledFrame(
            scene_index=current_scene.scene_index,
            frame_index=frame.frame_index,
            timestamp_sec=frame.timestamp_sec,
            width=frame.width,
            height=frame.height,
            reason=reason,
            quality=quality,
            motion_score=effective_motion,
            rgb=frame.rgb if keep_rgb else None,
        )

    if pending_settle_sample is not None and scene_sample_count == 0:
        sampled_count += 1
        yield pending_settle_sample

    logger.info(
        "自适应抽帧完成 (%s): 扫描 %d 帧，质检剔除 %d 帧，入选 %d 帧",
        video_path.name,
        scanned_count,
        rejected_count,
        sampled_count,
    )
