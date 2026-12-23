"""高召回流式动作片段切取与帧级硬切守门模块（用于动图 GIF 提取）。

核心职责：
1. ``is_hard_cut`` / ``split_frames_on_hard_cuts``：帧级硬切二次守门，结合 HSV 颜色
   直方图、空间结构相关性与相位相关镜头摇移保护，彻底杜绝跨镜头（含同背景正反打）
   串场打包进同一个 GIF；
2. ``select_action_clips``：采用「短/中纯单镜头整段保留 + 长镜头重叠滑窗」高召回策略，
   宁可全也不漏精彩动作，不把同一互动场景拆碎，同时允许长镜头相邻 GIF 拥有自然交集。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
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
    _align_luma_contrast,
    compute_frame_motion,
    compute_local_motion,
    evaluate_frame_quality,
    to_eval_gray,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class ActionClip:
    """自动挑选出的纯净单镜头候选动作片段时间区间。"""

    scene_index: int
    start_sec: float
    end_sec: float
    peak_motion: float
    mean_motion: float

    @property
    def duration_sec(self) -> float:
        """片段持续时长（秒）。"""
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class _PureShot:
    """流式扫描过程中切分出的单一纯净镜头（内部已排除硬切与黑屏割裂）。"""

    scene_index: int
    start_sec: float
    end_sec: float
    points: list[tuple[float, float]]
    cut_at_start: bool
    cut_at_end: bool


def _compute_color_corr(rgb_a: np.ndarray, rgb_b: np.ndarray) -> tuple[float, float]:
    """计算两帧 160x90 RGB 图像的 HSV 色相-饱和度相关性与明度相关性。"""
    hsv_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2HSV)

    hist_hs_a = cv2.calcHist([hsv_a], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hist_hs_b = cv2.calcHist([hsv_b], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist_hs_a, hist_hs_a, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(hist_hs_b, hist_hs_b, alpha=1.0, norm_type=cv2.NORM_L1)
    hs_corr = float(cv2.compareHist(hist_hs_a, hist_hs_b, cv2.HISTCMP_CORREL))

    hist_v_a = cv2.calcHist([hsv_a], [2], None, [16], [0, 256])
    hist_v_b = cv2.calcHist([hsv_b], [2], None, [16], [0, 256])
    cv2.normalize(hist_v_a, hist_v_a, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(hist_v_b, hist_v_b, alpha=1.0, norm_type=cv2.NORM_L1)
    v_corr = float(cv2.compareHist(hist_v_a, hist_v_b, cv2.HISTCMP_CORREL))

    return hs_corr, v_corr


def is_hard_cut(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> bool:
    """判断两张相邻 RGB 帧之间是否发生了镜头硬切（含动漫同背景正反打切镜）。

    对纯全局淡入淡出、人物大幅挥手及相机平滑摇移具备误判免疫。
    """
    small_a = cv2.resize(prev_rgb, (160, 90), interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(curr_rgb, (160, 90), interpolation=cv2.INTER_AREA)

    hs_corr, v_corr = _compute_color_corr(small_a, small_b)
    color_corr = 0.75 * hs_corr + 0.25 * v_corr

    # 32x18 模糊灰度图零均值皮尔逊相关性，衡量空间构图是否发生瞬间跳变
    gray_a = cv2.cvtColor(small_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(small_b, cv2.COLOR_RGB2GRAY)
    grid_a = cv2.GaussianBlur(
        cv2.resize(gray_a, (32, 18), interpolation=cv2.INTER_AREA), (3, 3), 0
    ).astype(np.float32)
    grid_b = cv2.GaussianBlur(
        cv2.resize(gray_b, (32, 18), interpolation=cv2.INTER_AREA), (3, 3), 0
    ).astype(np.float32)

    std_a = float(np.std(grid_a))
    std_b = float(np.std(grid_b))
    if std_a < 3.0 or std_b < 3.0:
        # 仅一侧为黑屏/纯色卡、另一侧为正常画面时视为硬切；两侧皆纯色则不切
        return abs(std_a - std_b) >= 12.0

    centered_a = grid_a - float(np.mean(grid_a))
    centered_b = grid_b - float(np.mean(grid_b))
    denom = float(np.linalg.norm(centered_a) * np.linalg.norm(centered_b))
    struct_ncc = float(np.sum(centered_a * centered_b) / denom) if denom > 1e-6 else 1.0

    # 纯全局亮暗渐变保护：空间结构几乎一致且色相分布一致时绝不误判为硬切
    if struct_ncc >= 0.90 and hs_corr >= 0.85:
        return False

    # 64x36 全局均值对齐后的 RGB 像素绝对差，过滤纯亮度变化
    rgb_64_a = cv2.resize(small_a, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb_64_b = cv2.resize(small_b, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb_64_a -= np.mean(rgb_64_a, axis=(0, 1), keepdims=True)
    rgb_64_b -= np.mean(rgb_64_b, axis=(0, 1), keepdims=True)
    aligned_mae = float(np.mean(np.abs(rgb_64_a - rgb_64_b)))

    # 场景色调与空间构图双双跳变（最典型切镜）
    if color_corr < 0.55 and aligned_mae >= 18.0:
        return True

    # 仅在色彩尚近似但空间结构剧烈跳变时，检查是否为相机平滑摇移（合理单步平移）
    if struct_ncc < 0.58 and aligned_mae >= 18.0:
        if color_corr >= 0.65:
            try:
                (shift_x, shift_y), response = cv2.phaseCorrelate(
                    gray_a.astype(np.float32), gray_b.astype(np.float32)
                )
                shift_dist = float((shift_x * shift_x + shift_y * shift_y) ** 0.5)
                # 真实平滑摇镜单帧位移有限（<= 15% 画面宽度），且平移对齐后重叠区域高度一致
                if response >= 0.35 and 1.0 <= shift_dist <= 24.0:
                    h_s, w_s = gray_a.shape
                    mat = np.array(
                        [[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32
                    )
                    warped_a = cv2.warpAffine(
                        gray_a.astype(np.float32), mat, (w_s, h_s), flags=cv2.INTER_LINEAR
                    )
                    x0 = max(0, int(np.ceil(shift_x)))
                    x1 = min(w_s, int(np.floor(w_s + shift_x)))
                    y0 = max(0, int(np.ceil(shift_y)))
                    y1 = min(h_s, int(np.floor(h_s + shift_y)))
                    if (x1 - x0) >= 40 and (y1 - y0) >= 24:
                        wa = warped_a[y0:y1, x0:x1]
                        wb = gray_b[y0:y1, x0:x1].astype(np.float32)
                        ca = wa - float(np.mean(wa))
                        cb = wb - float(np.mean(wb))
                        w_denom = float(np.linalg.norm(ca) * np.linalg.norm(cb))
                        warped_ncc = (
                            float(np.sum(ca * cb) / w_denom) if w_denom > 1e-6 else 0.0
                        )
                        if warped_ncc >= 0.72:
                            return False
            except cv2.error:
                pass

        # 同背景正反打（结构完全重构）或中等色彩+结构联合跳变
        if struct_ncc < 0.45 and aligned_mae >= 20.0:
            return True
        if color_corr < 0.72 and struct_ncc < 0.58 and aligned_mae >= 18.0:
            return True

    return False


def split_frames_on_hard_cuts(
    frames_rgb: Sequence[np.ndarray],
    timestamps_sec: Sequence[float],
    *,
    trim_edge_frames: int = 1,
    min_frames: int = 4,
) -> list[tuple[list[np.ndarray], list[float]]]:
    """对单段候选帧序列执行帧级硬切二次校验，若内含硬切则劈开为纯净单镜头子段。

    Args:
        frames_rgb: 候选片段的连续 RGB 帧列表。
        timestamps_sec: 与 ``frames_rgb`` 等长的帧时间戳列表（秒）。
        trim_edge_frames: 在内部硬切边界两侧各缩回的帧数（默认 1 帧，消除闪帧残影）。
        min_frames: 劈分后保留子段所需的最少帧数。

    Returns:
        list[tuple[list[np.ndarray], list[float]]]: 若干纯净单镜头 ``(frames, timestamps)`` 子段。
    """
    n = len(frames_rgb)
    if n != len(timestamps_sec):
        raise ConfigError(
            f"frames_rgb 长度 ({n}) 与 timestamps_sec 长度 ({len(timestamps_sec)}) 不一致"
        )
    if n < min_frames:
        return []

    cut_indices: list[int] = [0]
    for idx in range(1, n):
        if is_hard_cut(frames_rgb[idx - 1], frames_rgb[idx]):
            cut_indices.append(idx)
    cut_indices.append(n)

    # 无内部硬切时原样返回，避免白白切掉首尾有效帧
    if len(cut_indices) == 2:
        return [(list(frames_rgb), list(timestamps_sec))]

    sub_segments: list[tuple[list[np.ndarray], list[float]]] = []
    trim = max(0, trim_edge_frames)
    for seg_i in range(len(cut_indices) - 1):
        raw_start = cut_indices[seg_i]
        raw_end = cut_indices[seg_i + 1]
        clean_start = raw_start + trim if raw_start > 0 else raw_start
        clean_end = raw_end - trim if raw_end < n else raw_end
        if clean_end - clean_start >= min_frames:
            sub_segments.append(
                (
                    list(frames_rgb[clean_start:clean_end]),
                    list(timestamps_sec[clean_start:clean_end]),
                )
            )
    return sub_segments


def _extract_pure_shot_clips(
    shot: _PureShot,
    *,
    min_duration_sec: float,
    max_duration_sec: float,
    motion_threshold: float,
    overlap_ratio: float = 0.35,
    edge_trim_sec: float = 0.08,
) -> list[ActionClip]:
    """从纯净单镜头提取高召回候选片段：短/中镜头整段保留，长镜头重叠滑窗全覆盖。"""
    if len(shot.points) < 2:
        return []

    raw_start = shot.start_sec
    raw_end = shot.end_sec
    if (raw_end - raw_start) < min_duration_sec * 0.6:
        return []

    # 切镜边界内缩少量缓冲，避免夹带前后镜头 1 帧残影
    eff_start = raw_start + (edge_trim_sec if shot.cut_at_start else 0.0)
    eff_end = raw_end - (edge_trim_sec if shot.cut_at_end else 0.0)
    if (eff_end - eff_start) < min_duration_sec:
        eff_start = raw_start
        eff_end = raw_end

    eff_dur = eff_end - eff_start
    if eff_dur < min_duration_sec * 0.6:
        return []

    shot_scores = [
        score for ts, score in shot.points if eff_start - 1e-6 <= ts <= eff_end + 1e-6
    ]
    if not shot_scores:
        shot_scores = [score for _, score in shot.points]

    peak_val = max(shot_scores)
    mean_val = sum(shot_scores) / len(shot_scores)
    if peak_val < motion_threshold:
        return []

    # 情形 1：短/中纯镜头直接整段打包为 1 个完整 GIF，绝不把同一互动场景拆成两半
    if eff_dur <= max_duration_sec + 1e-6:
        return [
            ActionClip(
                scene_index=shot.scene_index,
                start_sec=eff_start,
                end_sec=eff_end,
                peak_motion=peak_val,
                mean_motion=mean_val,
            )
        ]

    # 情形 2：长纯镜头采用重叠滑窗覆盖整段，允许相邻 GIF 帧序列有自然交集（宁全勿漏）
    clamped_overlap = min(0.75, max(0.0, overlap_ratio))
    stride = max(0.5, max_duration_sec * (1.0 - clamped_overlap))
    windows: list[tuple[float, float]] = []
    cursor = eff_start
    while cursor < eff_end - 1e-6:
        win_end = cursor + max_duration_sec
        if win_end >= eff_end - 0.35:
            win_start = max(eff_start, eff_end - max_duration_sec)
            win_end = eff_end
            if not windows or abs(win_start - windows[-1][0]) >= 0.35:
                windows.append((win_start, win_end))
            break
        windows.append((cursor, win_end))
        cursor += stride

    clips: list[ActionClip] = []
    sub_threshold = motion_threshold * 0.6
    for win_start, win_end in windows:
        sub_scores = [
            score for ts, score in shot.points if win_start - 1e-6 <= ts <= win_end + 1e-6
        ]
        if not sub_scores:
            continue
        w_peak = max(sub_scores)
        w_mean = sum(sub_scores) / len(sub_scores)
        if w_peak < sub_threshold:
            continue
        clips.append(
            ActionClip(
                scene_index=shot.scene_index,
                start_sec=win_start,
                end_sec=win_end,
                peak_motion=w_peak,
                mean_motion=w_mean,
            )
        )

    # 若滑窗细分后因阈值刚好全跳过但整镜头达标，保底保留全部窗口防漏
    if not clips and windows:
        for win_start, win_end in windows:
            clips.append(
                ActionClip(
                    scene_index=shot.scene_index,
                    start_sec=win_start,
                    end_sec=win_end,
                    peak_motion=peak_val,
                    mean_motion=mean_val,
                )
            )
    return clips


def _select_timeline_balanced_clips(
    clips: Sequence[ActionClip],
    limit: int,
) -> list[ActionClip]:
    """按时间线分桶均衡挑选候选片段，避免高运动 OP/摇镜头霸占全部名额。"""
    if len(clips) <= limit:
        return list(clips)

    selected: list[ActionClip] = []
    total = len(clips)
    for bucket_idx in range(limit):
        b_start = int(bucket_idx * total / limit)
        b_end = max(b_start + 1, int((bucket_idx + 1) * total / limit))
        bucket = clips[b_start:b_end]
        # 优先选择时长较完整且运动得分较高的片段
        best = max(bucket, key=lambda c: (c.mean_motion, c.peak_motion, c.duration_sec))
        selected.append(best)
    return selected


def _compute_fine_local_motion(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """计算去全局淡入淡出后的 Top-3% 精细局部运动得分（捕捉眨眼/开口/挥手等小面积动作）。"""
    if prev_gray.shape != curr_gray.shape:
        prev_gray = cv2.resize(
            prev_gray,
            (curr_gray.shape[1], curr_gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    ref_f, curr_f = _align_luma_contrast(prev_gray, curr_gray)
    diff = np.abs(curr_f - ref_f).ravel()
    if diff.size == 0:
        return 0.0
    top_k = max(1, int(diff.size * 0.03))
    top_vals = np.partition(diff, diff.size - top_k)[-top_k:]
    return float(min(1.0, float(np.mean(top_vals)) / 255.0))


def select_action_clips(
    video_path: str | Path,
    *,
    scenes: Sequence[SceneSegment] | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    min_duration_sec: float = 0.6,
    max_duration_sec: float = 4.0,
    motion_threshold: float = 0.015,
    overlap_ratio: float = 0.35,
    edge_trim_sec: float = 0.08,
    scan_fps: float = 5.0,
    max_clips: int | None = None,
) -> list[ActionClip]:
    """单遍流式扫描视频，结合硬切二次切分与高召回策略自动挑选纯净单镜头 GIF 候选。

    - 短/中纯单镜头整段保留，不把同一场景拆成两张 GIF；
    - 长单镜头按 ``overlap_ratio`` 生成重叠滑窗，宁可全也不漏精彩片段；
    - 扫描期同步执行帧级硬切检测，及时劈开 PySceneDetect 漏切的动漫正反打镜头。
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
        else detect_scenes(
            metadata.path,
            start_sec=parsed_start,
            end_sec=parsed_end,
            threshold=2.0,
            min_scene_len_sec=0.4,
        )
    )
    if not resolved_scenes:
        return []
    resolved_scenes.sort(key=lambda seg: seg.start_sec)

    quality_cfg = QualityConfig()
    pure_shots: list[_PureShot] = []

    scene_ptr = 0
    active_scene_idx: int | None = None
    current_shot: _PureShot | None = None
    prev_gray: np.ndarray | None = None
    prev_rgb: np.ndarray | None = None
    saw_invalid_gap = False
    next_shot_index = 0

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

        scene_changed = active_scene_idx != current_scene.scene_index
        if scene_changed:
            if current_shot is not None:
                current_shot.cut_at_end = True
                pure_shots.append(current_shot)
                current_shot = None
            active_scene_idx = current_scene.scene_index
            prev_gray = None
            prev_rgb = None
            saw_invalid_gap = False

        gray = to_eval_gray(frame.rgb, eval_width=quality_cfg.eval_width)
        quality = evaluate_frame_quality(frame.rgb, quality_cfg, precomputed_gray=gray)
        if not quality.passed:
            # 遇到黑屏/白屏转场间隔时切开前后镜头，防止把淡出黑屏前后的两个场景拼在一起
            if current_shot is not None:
                current_shot.cut_at_end = True
                pure_shots.append(current_shot)
                current_shot = None
            prev_gray = None
            prev_rgb = None
            saw_invalid_gap = True
            continue

        hard_cut_now = prev_rgb is not None and is_hard_cut(prev_rgb, frame.rgb)
        if hard_cut_now and current_shot is not None:
            current_shot.cut_at_end = True
            pure_shots.append(current_shot)
            current_shot = None
            prev_gray = None

        if current_shot is None:
            is_cut_start = scene_ptr > 0 or hard_cut_now or saw_invalid_gap
            shot_start = (
                frame.timestamp_sec
                if (hard_cut_now or saw_invalid_gap)
                else max(current_scene.start_sec, frame.timestamp_sec)
            )
            current_shot = _PureShot(
                scene_index=next_shot_index,
                start_sec=shot_start,
                end_sec=frame.timestamp_sec,
                points=[],
                cut_at_start=is_cut_start,
                cut_at_end=False,
            )
            next_shot_index += 1
            saw_invalid_gap = False

        if prev_gray is None:
            motion = 0.0
        else:
            g_m = compute_frame_motion(prev_gray, gray, ignore_global_fade=True)
            l_m = compute_local_motion(prev_gray, gray, ignore_global_fade=True)
            f_m = _compute_fine_local_motion(prev_gray, gray)
            motion = max(g_m, l_m, f_m)

        prev_gray = gray
        prev_rgb = frame.rgb
        current_shot.end_sec = min(current_scene.end_sec, frame.timestamp_sec + (1.0 / scan_fps))
        current_shot.points.append((frame.timestamp_sec, motion))

    if current_shot is not None:
        pure_shots.append(current_shot)

    clips: list[ActionClip] = []
    for shot in pure_shots:
        clips.extend(
            _extract_pure_shot_clips(
                shot,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                motion_threshold=motion_threshold,
                overlap_ratio=overlap_ratio,
                edge_trim_sec=edge_trim_sec,
            )
        )

    # 兜底：若整段视频极度静止未达阈值，取有效清晰单镜头保底 1 段，避免 0 输出
    if not clips:
        best_fallback: ActionClip | None = None
        for shot in pure_shots:
            if len(shot.points) < 2:
                continue
            peak_val = max(score for _, score in shot.points)
            mean_val = sum(score for _, score in shot.points) / len(shot.points)
            c_start = shot.start_sec
            c_end = min(
                shot.end_sec,
                c_start + min(max_duration_sec, max(min_duration_sec, shot.end_sec - shot.start_sec)),
            )
            if (c_end - c_start) < 0.3:
                continue
            cand = ActionClip(
                scene_index=shot.scene_index,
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
        clips = _select_timeline_balanced_clips(clips, max_clips)

    logger.info(
        "高召回动作选段完成 (%s): 切分纯净单镜头 %d 个 -> 选出 %d 个候选片段",
        metadata.path.name,
        len(pure_shots),
        len(clips),
    )
    return clips
