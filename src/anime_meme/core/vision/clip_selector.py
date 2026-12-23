"""基于流式运动曲线的动作片段自动切取模块（用于动图 GIF 提取）。

结合上游镜头切分结果与去淡入淡出后的局部/全图运动强度，自动定位每个镜头内
动作最完整、最具表现力的起止时间区间，并附加起势/收势缓冲，避免机械硬切动作。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.video.models import SceneSegment
from anime_meme.core.video.reader import (
    iter_video_frames,
    probe_video,
    validate_time_range,
)
from anime_meme.core.video.scene_detector import detect_scenes
from anime_meme.core.vision.models import QualityConfig
from anime_meme.core.vision.quality import (
    compute_frame_motion,
    compute_local_motion,
    evaluate_frame_quality,
    to_eval_gray,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class ActionClip:
    """自动挑选出的候选动作片段时间区间。"""

    scene_index: int
    start_sec: float
    end_sec: float
    peak_motion: float
    mean_motion: float

    @property
    def duration_sec(self) -> float:
        """片段持续时长（秒）。"""
        return max(0.0, self.end_sec - self.start_sec)


def _extract_scene_clips(
    scene: SceneSegment,
    points: list[tuple[float, float]],
    *,
    min_duration_sec: float,
    max_duration_sec: float,
    motion_threshold: float,
    buffer_sec: float = 0.25,
) -> list[ActionClip]:
    """从单镜头内的 ``(timestamp_sec, motion_score)`` 曲线提取完整动作窗口。"""
    if len(points) < 2 or scene.duration_sec < min_duration_sec * 0.6:
        return []

    active_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx, (_ts, score) in enumerate(points):
        if score >= motion_threshold:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            active_runs.append((run_start, idx - 1))
            run_start = None
    if run_start is not None:
        active_runs.append((run_start, len(points) - 1))

    # 合并时间间隔极短（<= 0.5s）的相邻活跃动作段
    merged_runs: list[tuple[int, int]] = []
    for start_i, end_i in active_runs:
        if not merged_runs:
            merged_runs.append((start_i, end_i))
            continue
        prev_start, prev_end = merged_runs[-1]
        if points[start_i][0] - points[prev_end][0] <= 0.5:
            merged_runs[-1] = (prev_start, end_i)
        else:
            merged_runs.append((start_i, end_i))

    clips: list[ActionClip] = []
    for start_i, end_i in merged_runs:
        sub_scores = [points[i][1] for i in range(start_i, end_i + 1)]
        peak_val = max(sub_scores)
        mean_val = sum(sub_scores) / len(sub_scores)
        peak_idx = max(range(start_i, end_i + 1), key=lambda i: points[i][1])
        peak_ts = points[peak_idx][0]

        clip_start = max(scene.start_sec, points[start_i][0] - buffer_sec)
        clip_end = min(scene.end_sec, points[end_i][0] + buffer_sec)

        # 太短时向两侧对称扩展到 min_duration_sec，保留起势和收势
        dur = clip_end - clip_start
        if dur < min_duration_sec:
            need = (min_duration_sec - dur) * 0.5
            clip_start = max(scene.start_sec, clip_start - need)
            clip_end = min(scene.end_sec, clip_end + need)
            if (clip_end - clip_start) < min_duration_sec:
                if clip_start <= scene.start_sec + 1e-6:
                    clip_end = min(scene.end_sec, clip_start + min_duration_sec)
                else:
                    clip_start = max(scene.start_sec, clip_end - min_duration_sec)

        # 太长时围绕峰值运动时刻居中裁至 max_duration_sec
        if (clip_end - clip_start) > max_duration_sec:
            half = max_duration_sec * 0.5
            clip_start = max(scene.start_sec, peak_ts - half)
            clip_end = min(scene.end_sec, clip_start + max_duration_sec)
            if (clip_end - clip_start) < max_duration_sec:
                clip_start = max(scene.start_sec, clip_end - max_duration_sec)

        if (clip_end - clip_start) >= min_duration_sec * 0.6:
            clips.append(
                ActionClip(
                    scene_index=scene.scene_index,
                    start_sec=clip_start,
                    end_sec=clip_end,
                    peak_motion=peak_val,
                    mean_motion=mean_val,
                )
            )

    return clips


def select_action_clips(
    video_path: str | Path,
    *,
    scenes: Sequence[SceneSegment] | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    min_duration_sec: float = 0.8,
    max_duration_sec: float = 4.0,
    motion_threshold: float = 0.08,
    scan_fps: float = 4.0,
    max_clips: int | None = None,
) -> list[ActionClip]:
    """单遍流式扫描视频运动曲线，自动挑选动作完整的 GIF 候选片段。

    若整段视频偏平静而未触发剧烈动作阈值，自动从最活跃的有效清晰镜头中保底
    截取 1 个候选片段，防止输出 0 张动图。
    """
    if min_duration_sec <= 0.0 or max_duration_sec < min_duration_sec:
        raise ConfigError(
            f"无效片段时长配置: min_duration_sec={min_duration_sec}, max_duration_sec={max_duration_sec}"
        )
    if max_clips is not None and (isinstance(max_clips, bool) or max_clips < 1):
        raise ConfigError(f"max_clips 必须为正整数，当前值: {max_clips!r}")

    parsed_start, parsed_end = validate_time_range(start_sec, end_sec)
    metadata = probe_video(video_path)

    resolved_scenes = (
        list(scenes)
        if scenes is not None
        else detect_scenes(metadata.path, start_sec=parsed_start, end_sec=parsed_end)
    )
    if not resolved_scenes:
        return []
    resolved_scenes.sort(key=lambda seg: seg.start_sec)

    quality_cfg = QualityConfig()
    scene_points: dict[int, list[tuple[float, float]]] = {
        seg.scene_index: [] for seg in resolved_scenes
    }

    scene_ptr = 0
    active_scene_idx: int | None = None
    prev_gray: np.ndarray | None = None

    for frame in iter_video_frames(
        metadata.path,
        start_sec=parsed_start,
        end_sec=parsed_end,
        sample_fps=scan_fps,
        max_width=320,
        max_height=320,
    ):
        while (
            scene_ptr + 1 < len(resolved_scenes)
            and frame.timestamp_sec >= resolved_scenes[scene_ptr].end_sec - 1e-6
        ):
            scene_ptr += 1
        current_scene = resolved_scenes[scene_ptr]

        if active_scene_idx != current_scene.scene_index:
            active_scene_idx = current_scene.scene_index
            prev_gray = None

        gray = to_eval_gray(frame.rgb, eval_width=quality_cfg.eval_width)
        quality = evaluate_frame_quality(frame.rgb, quality_cfg, precomputed_gray=gray)
        if not quality.passed:
            continue

        if prev_gray is None:
            motion = 0.0
        else:
            g_m = compute_frame_motion(prev_gray, gray, ignore_global_fade=True)
            l_m = compute_local_motion(prev_gray, gray, ignore_global_fade=True)
            motion = max(g_m, l_m)
        prev_gray = gray
        scene_points[current_scene.scene_index].append((frame.timestamp_sec, motion))

    clips: list[ActionClip] = []
    for scene in resolved_scenes:
        pts = scene_points.get(scene.scene_index, [])
        clips.extend(
            _extract_scene_clips(
                scene,
                pts,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                motion_threshold=motion_threshold,
            )
        )

    # 兜底：若视频全是平静对话镜头没有剧烈动作，取运动得分最高的有效清晰镜头保底 1 段
    if not clips:
        best_fallback: ActionClip | None = None
        for scene in resolved_scenes:
            pts = scene_points.get(scene.scene_index, [])
            if len(pts) < 2:
                continue
            peak_val = max(score for _, score in pts)
            mean_val = sum(score for _, score in pts) / len(pts)
            c_start = pts[0][0]
            c_end = min(scene.end_sec, c_start + min(max_duration_sec, max(min_duration_sec, scene.duration_sec)))
            if (c_end - c_start) < 0.3:
                continue
            cand = ActionClip(
                scene_index=scene.scene_index,
                start_sec=c_start,
                end_sec=c_end,
                peak_motion=peak_val,
                mean_motion=mean_val,
            )
            if best_fallback is None or cand.peak_motion > best_fallback.peak_motion:
                best_fallback = cand
        if best_fallback is not None:
            clips.append(best_fallback)

    if max_clips is not None and len(clips) > max_clips:
        clips.sort(key=lambda c: (c.peak_motion, c.mean_motion), reverse=True)
        clips = clips[:max_clips]
        clips.sort(key=lambda c: c.start_sec)

    logger.info("动作片段选段完成 (%s): 选出 %d 个候选片段", metadata.path.name, len(clips))
    return clips
