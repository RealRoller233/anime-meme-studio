"""端到端动图表情包（GIF / Animated WebP / APNG）提取与三层动态裁剪流水线。

串联：
1. 视频探测与动作片段自动选取（或单段精准起止时间截取）；
2. 按目标 ``gif_fps`` 流式解码单段动作帧（处理完立即释放，严禁整片载入内存）；
3. 可选在片段代表帧上运行 ONNX 主体识别，按 ``SelectionProfile.subject_categories`` 过滤；
4. 执行三层动态裁剪（``MotionEnvelope -> CropRegion -> OutputCanvas``）；
5. FFmpeg 两遍调色板编码与文件大小预算自动降级重试，并输出 ``gif_manifest.json``。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from anime_meme.core.config import (
    AnimatedFormat,
    AppConfig,
    GifCropMode,
    SubjectCategory,
)
from anime_meme.core.cropping import (
    CropTargetStrategy,
    apply_crop,
    compute_motion_envelope,
    plan_dynamic_gif_crop,
)
from anime_meme.core.encoding import encode_animated_frames
from anime_meme.core.exceptions import ConfigError, ExportError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.scoring import (
    EmotionCategory,
    ExpressionScore,
    aggregate_clip_expression,
    evaluate_expression_from_analysis,
)
from anime_meme.core.subject import (
    FrameSubjectAnalysis,
    SubjectAnalyzerProtocol,
    SubjectDetection,
)
from anime_meme.core.subtitle import (
    HardSubtitleOcrProtocol,
    SubtitleEvaluation,
    SubtitleRenderConfig,
    SubtitleTrack,
    evaluate_subtitle_for_clip,
    load_subtitle_for_video,
    render_subtitle_on_frame,
    resolve_subtitle_font_path,
)
from anime_meme.core.video.reader import iter_video_frames, probe_video
from anime_meme.core.video.scene_detector import detect_scenes
from anime_meme.core.vision.clip_selector import (
    ActionClip,
    _select_timeline_balanced_clips,
    select_action_clips,
    split_frames_on_hard_cuts,
)

logger = get_logger(__name__)

_ANIMATED_EXT: dict[AnimatedFormat, str] = {
    AnimatedFormat.GIF: "gif",
    AnimatedFormat.WEBP: "webp",
    AnimatedFormat.APNG: "apng",
}


@dataclass(frozen=True)
class ExportedGifCandidate:
    """单个导出完成的动图表情包记录。"""

    file_name: str
    file_path: Path
    scene_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    fps: float
    frame_count: int
    width: int
    height: int
    format: str
    file_size_bytes: int
    degraded_steps: int
    dynamic_crop: dict[str, Any]
    primary_subject: str | None = None
    matched_subjects: tuple[str, ...] = ()
    expression: dict[str, Any] | None = None
    subtitle: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 gif_manifest.json 的字典。"""
        data: dict[str, Any] = {
            "file_name": self.file_name,
            "file_path": str(self.file_path),
            "scene_index": self.scene_index,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "fps": round(self.fps, 2),
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "format": self.format,
            "file_size_bytes": self.file_size_bytes,
            "degraded_steps": self.degraded_steps,
            "dynamic_crop": self.dynamic_crop,
        }
        if self.primary_subject is not None or self.matched_subjects:
            data["subject"] = {
                "primary_subject": self.primary_subject,
                "matched_subjects": list(self.matched_subjects),
            }
        if self.expression is not None:
            data["expression"] = self.expression
        if self.subtitle is not None:
            data["subtitle"] = self.subtitle
        return data


@dataclass(frozen=True)
class GifPipelineReport:
    """动图提取流水线执行完成后的汇总报告。"""

    source_video: Path
    output_dir: Path
    manifest_path: Path | None
    video_width: int
    video_height: int
    video_fps: float
    video_duration_sec: float
    candidate_clip_count: int
    subject_filtered_count: int
    exported_count: int
    items: tuple[ExportedGifCandidate, ...]
    subtitle_filtered_count: int = 0
    subtitle_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为完整可序列化的字典结构。"""
        return {
            "source_video": str(self.source_video),
            "output_dir": str(self.output_dir),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "video": {
                "width": self.video_width,
                "height": self.video_height,
                "fps": round(self.video_fps, 3),
                "duration_sec": round(self.video_duration_sec, 3),
            },
            "stats": {
                "candidate_clip_count": self.candidate_clip_count,
                "subject_filtered_count": self.subject_filtered_count,
                "subtitle_filtered_count": self.subtitle_filtered_count,
                "exported_count": self.exported_count,
            },
            "subtitle_source": self.subtitle_summary,
            "items": [item.to_dict() for item in self.items],
        }

    def to_json(self, indent: int = 2) -> str:
        """序列化为 UTF-8 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", stem).strip("_")
    return cleaned[:48] if cleaned else "video"


def _sample_keyframe_indices(total_frames: int, max_samples: int = 5) -> list[int]:
    """在单段动图帧序列中均匀挑选少量代表帧做 AI 检测，严禁逐帧盲跑大模型。"""
    if total_frames <= max_samples:
        return list(range(total_frames))
    return sorted({int(i) for i in np.linspace(0, total_frames - 1, max_samples)})


@dataclass(frozen=True)
class _RankedGifSegment:
    """开启 max_exports 且启用 AI/字幕评分时的轻量待编码动图元数据（不持有图像帧数组）。"""

    scene_index: int
    start_sec: float
    end_sec: float
    primary_subject: str | None
    matched_subjects: tuple[str, ...]
    frame_detections: tuple[tuple[SubjectDetection, ...], ...] | None
    expression_score: ExpressionScore | None
    subtitle_eval: SubtitleEvaluation | None
    has_front_face: bool
    front_face_score: float


def _normalize_gif_subject_categories(
    categories: tuple[SubjectCategory, ...],
) -> tuple[SubjectCategory, ...]:
    """校验并归一化动图主体类别：动态表情包不支持风景，ALL 自动收窄为人物+动物。"""
    if SubjectCategory.SCENERY in categories:
        raise ConfigError(
            "动态表情包流水线不支持风景（scenery）主体，仅支持人物（human）与动物（animal）。"
        )
    if SubjectCategory.ALL in categories:
        return (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
    deduped: list[SubjectCategory] = []
    for cat in categories:
        if cat not in deduped:
            deduped.append(cat)
    return tuple(deduped)


def _format_gif_subtitle_summary(track: SubtitleTrack | None) -> str | None:
    """格式化动图流水线已加载软字幕轨道的可读摘要。"""
    if track is None:
        return None
    if track.source.value == "embedded":
        idx_str = f"#{track.stream_index}" if track.stream_index is not None else "自动"
        meta = " / ".join(part for part in (track.title, track.language) if part) or "未知语言"
        return f"内嵌软字幕轨 {idx_str} [{meta}]（有效对白 {len(track.cues)} 条）"
    name = track.source_path.name if track.source_path is not None else "外挂字幕"
    return f"外挂软字幕 {name}（有效对白 {len(track.cues)} 条）"


def run_gif_pipeline(
    video_path: str | Path,
    *,
    config: AppConfig | None = None,
    output_dir: str | Path | None = None,
    subject_analyzer: SubjectAnalyzerProtocol | None = None,
    emotions: Sequence[EmotionCategory] | None = None,
    subtitle_path: str | Path | None = None,
    subtitle_stream_index: int | None = None,
    subtitle_track: SubtitleTrack | None = None,
    auto_load_subtitle: bool = True,
    detect_hard_subtitle: bool = False,
    ocr_detector: HardSubtitleOcrProtocol | None = None,
    burn_subtitle: bool = False,
    subtitle_font_path: str | Path | None = None,
    aspect_ratio: str | None = None,
    crop_padding: float | None = None,
    crop_mode: GifCropMode | None = None,
    target_strategy: CropTargetStrategy = CropTargetStrategy.PRIMARY,
    target_index: int = 1,
    single_clip: bool = False,
    min_duration_sec: float = 0.6,
    max_exports: int | None = None,
    write_manifest: bool = True,
) -> GifPipelineReport:
    """执行端到端动图（GIF / Animated WebP / APNG）提取与三层动态裁剪流程。

    Args:
        video_path: 本地视频文件路径。
        config: 可选 ``AppConfig`` 总配置。
        output_dir: 可选导出目录路径。
        subject_analyzer: 可选主体分析器（仅在每段动图的 3~5 帧代表帧上按需推理）。
        aspect_ratio: 严格比例模式下的目标高宽比（如 ``"1:1"``、``"4:3"``）。
        crop_padding: 覆盖第 2 层 ``CropRegion`` 留白边距比例。
        crop_mode: 覆盖第 3 层输出模式（默认 ``motion_priority_flexible_ratio``）。
        target_strategy: 多人主体包络选择策略（``primary`` / ``union`` / ``index``）。
        target_index: ``index`` 模式下选择从左到右第 N 人（1-based）。
        single_clip: 若为 True，跳过自动选段，直接把 ``[start_sec, end_sec]`` 压成 1 个动图。
        min_duration_sec: 自动选段的最短动作片段时长（秒）。
        max_exports: 最多导出的动图数量。
        write_manifest: 是否写出 ``gif_manifest.json`` 清单文件。

    Returns:
        GifPipelineReport: 汇总报告与每条动图的三层裁剪元数据。
    """
    if config is None:
        effective_config = AppConfig()
    elif isinstance(config, AppConfig):
        effective_config = config
    else:
        raise ConfigError("config 必须为 AppConfig 实例")

    if max_exports is not None and (
        isinstance(max_exports, bool) or not isinstance(max_exports, int) or max_exports < 1
    ):
        raise ConfigError(f"max_exports 必须为正整数，当前值: {max_exports!r}")

    target_dir = Path(output_dir) if output_dir is not None else Path(effective_config.output_dir)
    metadata = probe_video(video_path)

    normalized_gif_subjects = _normalize_gif_subject_categories(
        effective_config.selection.subject_categories
    )
    sel = (
        replace(effective_config.selection, subject_categories=normalized_gif_subjects)
        if normalized_gif_subjects != effective_config.selection.subject_categories
        else effective_config.selection
    )
    exp = effective_config.export

    resolved_sub_track: SubtitleTrack | None = subtitle_track
    if resolved_sub_track is None and (
        auto_load_subtitle or subtitle_path is not None or subtitle_stream_index is not None
    ):
        resolved_sub_track = load_subtitle_for_video(
            metadata.path,
            external_subtitle_path=subtitle_path,
            embedded_stream_index=subtitle_stream_index,
            auto_discover_external=auto_load_subtitle,
            allow_embedded=auto_load_subtitle,
        )
    subtitle_active = bool(
        resolved_sub_track is not None or detect_hard_subtitle or ocr_detector is not None
    )
    resolved_render_cfg: SubtitleRenderConfig | None = None
    if burn_subtitle:
        font_path = resolve_subtitle_font_path(subtitle_font_path)
        resolved_render_cfg = SubtitleRenderConfig(font_path=font_path)

    # 1. 确定候选动作片段列表
    if single_clip:
        c_start = sel.start_sec if sel.start_sec is not None else 0.0
        default_end = min(metadata.duration_sec, c_start + exp.gif_max_duration_sec)
        c_end = sel.end_sec if sel.end_sec is not None else default_end
        if c_end - c_start > exp.gif_max_duration_sec:
            c_end = c_start + exp.gif_max_duration_sec
        clips = (
            [
                ActionClip(
                    scene_index=0,
                    start_sec=c_start,
                    end_sec=c_end,
                    peak_motion=1.0,
                    mean_motion=1.0,
                )
            ]
            if c_end > c_start
            else []
        )
    else:
        scenes = detect_scenes(
            metadata.path,
            start_sec=sel.start_sec,
            end_sec=sel.end_sec,
            threshold=2.0,
            min_scene_len_sec=0.4,
        )
        # 高召回入口：先在全时间线上捞出所有纯净单镜头与长镜头重叠滑窗
        clips = select_action_clips(
            metadata.path,
            scenes=scenes,
            start_sec=sel.start_sec,
            end_sec=sel.end_sec,
            min_duration_sec=min_duration_sec,
            max_duration_sec=exp.gif_max_duration_sec,
            max_clips=None,
        )
        # 当用户显式限制 max_exports 且候选极多时，按时间线均匀分桶取余量，避免集中在片头
        if max_exports is not None and len(clips) > max_exports * 3:
            clips = _select_timeline_balanced_clips(clips, max_exports * 3)

    # 2. 逐段处理（每段仅几十帧，处理完立即释放内存）
    exported_items: list[ExportedGifCandidate] = []
    subject_filtered_count = 0
    subtitle_filtered_count = 0
    safe_stem = _sanitize_stem(metadata.path.stem)
    ext = _ANIMATED_EXT[exp.animated_format]
    min_sub_frames = max(3, int(round(min_duration_sec * float(exp.gif_fps) * 0.5)))
    used_file_names: set[str] = set()
    evaluated_clip_count = 0

    def _encode_segment(
        scene_index: int,
        seg_frames: Sequence[np.ndarray],
        seg_timestamps: Sequence[float],
        seg_start_sec: float,
        seg_end_sec: float,
        frame_detections: Sequence[Sequence[SubjectDetection]] | None,
        clip_primary_subject: str | None,
        clip_matched_subjects: tuple[str, ...],
        clip_expression: ExpressionScore | None,
        clip_subtitle: SubtitleEvaluation | None,
    ) -> ExportedGifCandidate:
        src_h, src_w = seg_frames[0].shape[:2]
        envelope = compute_motion_envelope(
            seg_frames,
            frame_detections=frame_detections,
            target_strategy=target_strategy,
            target_index=target_index,
            auto_merge_interactive=True,
        )
        plan = plan_dynamic_gif_crop(
            envelope,
            src_w,
            src_h,
            export_profile=exp,
            aspect_ratio=aspect_ratio,
            padding_ratio=crop_padding,
            crop_mode=crop_mode,
        )
        # 仅在原分辨率上裁剪（保留全清晰度），最终缩放交由 FFmpeg scale=...:flags=lanczos 一步完成
        cropped_frames: list[np.ndarray] = []
        for idx, frame in enumerate(seg_frames):
            cropped = apply_crop(
                frame,
                plan.crop_region,
                padding_fill_mode=plan.output_canvas.padding_fill_mode,
            )
            if burn_subtitle:
                frame_text = ""
                if resolved_sub_track is not None and idx < len(seg_timestamps):
                    live_cues = resolved_sub_track.query_at(seg_timestamps[idx])
                    seen_lines: list[str] = []
                    for cue in live_cues:
                        t = cue.text.strip()
                        if t and t not in seen_lines:
                            seen_lines.append(t)
                    frame_text = " / ".join(seen_lines)
                elif clip_subtitle is not None and clip_subtitle.semantic.text:
                    frame_text = clip_subtitle.semantic.text
                if frame_text:
                    cropped = render_subtitle_on_frame(
                        cropped,
                        frame_text,
                        config=resolved_render_cfg,
                    )
            cropped_frames.append(cropped)

        start_ms = int(round(seg_start_sec * 1000))
        end_ms = int(round(seg_end_sec * 1000))
        base_name = f"{safe_stem}_s{scene_index:03d}_{start_ms:07d}_{end_ms:07d}"
        file_name = f"{base_name}.{ext}"
        suffix = 2
        while file_name in used_file_names:
            file_name = f"{base_name}_p{suffix}.{ext}"
            suffix += 1
        used_file_names.add(file_name)
        out_path = target_dir / file_name

        exported = encode_animated_frames(
            cropped_frames,
            out_path,
            profile=exp,
            fps=float(exp.gif_fps),
            target_size=(plan.output_canvas.width, plan.output_canvas.height),
        )
        return ExportedGifCandidate(
            file_name=file_name,
            file_path=exported.path,
            scene_index=scene_index,
            start_sec=seg_start_sec,
            end_sec=seg_end_sec,
            duration_sec=exported.duration_sec,
            fps=exported.fps,
            frame_count=exported.frame_count,
            width=exported.width,
            height=exported.height,
            format=exported.format.value,
            file_size_bytes=exported.file_size_bytes,
            degraded_steps=exported.degraded_steps,
            dynamic_crop=plan.to_dict(),
            primary_subject=clip_primary_subject,
            matched_subjects=clip_matched_subjects,
            expression=clip_expression.to_dict() if clip_expression is not None else None,
            subtitle=clip_subtitle.to_dict() if clip_subtitle is not None else None,
        )

    def _eval_segment_subtitle(
        seg_start_sec: float,
        seg_end_sec: float,
        seg_frames: Sequence[np.ndarray],
        frame_detections: Sequence[Sequence[SubjectDetection]] | None,
        clip_expression: ExpressionScore | None,
    ) -> SubtitleEvaluation | None:
        if not subtitle_active:
            return None
        flat_dets: list[SubjectDetection] = []
        if frame_detections:
            for dets in frame_detections:
                flat_dets.extend(dets)
        sample_idx = _sample_keyframe_indices(len(seg_frames), max_samples=3)
        sample_rgbs = [seg_frames[idx] for idx in sample_idx]
        return evaluate_subtitle_for_clip(
            seg_start_sec,
            seg_end_sec,
            profile=sel,
            track=resolved_sub_track,
            sample_frames_rgb=sample_rgbs,
            detections=flat_dets,
            expression_score=clip_expression,
            detect_hard_subtitle=detect_hard_subtitle,
            ocr_detector=ocr_detector,
        )

    def _analyze_segment_ai(
        seg_frames: Sequence[np.ndarray],
    ) -> tuple[
        tuple[tuple[SubjectDetection, ...], ...],
        str | None,
        tuple[str, ...],
        ExpressionScore,
        bool,
        float,
    ] | None:
        assert subject_analyzer is not None
        key_indices = _sample_keyframe_indices(len(seg_frames), max_samples=5)
        analyses: list[FrameSubjectAnalysis] = [
            subject_analyzer.analyze(seg_frames[idx]) for idx in key_indices
        ]
        matched_analyses = [a for a in analyses if a.matches_profile(sel)]
        if not matched_analyses:
            return None

        frame_expr_scores = [
            evaluate_expression_from_analysis(a, sel) for a in matched_analyses
        ]
        clip_expression = aggregate_clip_expression(frame_expr_scores, sel)
        if not clip_expression.matches_emotions(emotions):
            return None

        frame_detections = tuple(tuple(a.detections) for a in analyses)
        best_analysis = max(
            matched_analyses,
            key=lambda a: (1 if a.has_front_face else 0, a.front_face_score, len(a.detections)),
        )
        clip_primary_subject = (
            best_analysis.primary_category.value
            if best_analysis.primary_category is not None
            else None
        )
        all_cats: list[str] = []
        for a in matched_analyses:
            for cat in a.matched_categories:
                if cat.value not in all_cats:
                    all_cats.append(cat.value)
        return (
            frame_detections,
            clip_primary_subject,
            tuple(all_cats),
            clip_expression,
            best_analysis.has_front_face,
            best_analysis.front_face_score,
        )

    # 启用 AI 或字幕评估且设有 max_exports（非 single_clip）时：先轻量评分精排，再流式重解 Top-K 编码
    rank_before_encode = (
        (subject_analyzer is not None or subtitle_active)
        and max_exports is not None
        and not single_clip
        and len(clips) > 1
    )

    if rank_before_encode:
        ranked_segments: list[_RankedGifSegment] = []
        for clip in clips:
            decoded_frames = list(
                iter_video_frames(
                    metadata.path,
                    start_sec=clip.start_sec,
                    end_sec=clip.end_sec,
                    sample_fps=float(exp.gif_fps),
                )
            )
            if len(decoded_frames) < 2:
                continue
            raw_frames = [f.rgb for f in decoded_frames]
            raw_timestamps = [f.timestamp_sec for f in decoded_frames]
            pure_segments = split_frames_on_hard_cuts(
                raw_frames,
                raw_timestamps,
                trim_edge_frames=1,
                min_frames=min_sub_frames,
            )
            for seg_frames, seg_timestamps in pure_segments:
                if len(seg_frames) < 2:
                    continue
                evaluated_clip_count += 1
                seg_start_sec = seg_timestamps[0]
                seg_end_sec = seg_timestamps[-1] + (1.0 / max(1.0, float(exp.gif_fps)))

                frame_dets: tuple[tuple[SubjectDetection, ...], ...] | None = None
                p_subj: str | None = None
                m_subjs: tuple[str, ...] = ()
                clip_expr: ExpressionScore | None = None
                has_face = False
                face_score = 0.0

                if subject_analyzer is not None:
                    ai_res = _analyze_segment_ai(seg_frames)
                    if ai_res is None:
                        subject_filtered_count += 1
                        continue
                    (
                        frame_dets,
                        p_subj,
                        m_subjs,
                        clip_expr,
                        has_face,
                        face_score,
                    ) = ai_res

                clip_sub = _eval_segment_subtitle(
                    seg_start_sec, seg_end_sec, seg_frames, frame_dets, clip_expr
                )
                if (
                    clip_sub is not None
                    and sel.subtitle_strict_filter
                    and not clip_sub.passed_strict_filter
                ):
                    subtitle_filtered_count += 1
                    continue

                ranked_segments.append(
                    _RankedGifSegment(
                        scene_index=clip.scene_index,
                        start_sec=seg_start_sec,
                        end_sec=seg_end_sec,
                        primary_subject=p_subj,
                        matched_subjects=m_subjs,
                        frame_detections=frame_dets,
                        expression_score=clip_expr,
                        subtitle_eval=clip_sub,
                        has_front_face=has_face,
                        front_face_score=face_score,
                    )
                )

        def _gif_rank_key(seg: _RankedGifSegment) -> float:
            expr = seg.expression_score
            sub = seg.subtitle_eval
            if expr is not None and sub is not None:
                return (
                    expr.match_score * 0.42
                    + sub.combined_score * 0.35
                    + (0.13 if seg.has_front_face else 0.0)
                    + seg.front_face_score * 0.06
                    + min(0.04, expr.dynamic_contrast * 0.1)
                )
            if expr is not None:
                return (
                    expr.match_score * 0.65
                    + (0.20 if seg.has_front_face else 0.0)
                    + seg.front_face_score * 0.10
                    + min(0.05, expr.dynamic_contrast * 0.1)
                )
            if sub is not None:
                return sub.combined_score
            return 0.0

        assert max_exports is not None
        if len(ranked_segments) > max_exports:
            ranked_segments.sort(key=_gif_rank_key, reverse=True)
            ranked_segments = ranked_segments[:max_exports]
            ranked_segments.sort(key=lambda seg: seg.start_sec)

        for seg in ranked_segments:
            re_decoded = list(
                iter_video_frames(
                    metadata.path,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    sample_fps=float(exp.gif_fps),
                )
            )
            if len(re_decoded) < 2:
                continue
            re_frames = [f.rgb for f in re_decoded]
            re_timestamps = [f.timestamp_sec for f in re_decoded]
            exported_items.append(
                _encode_segment(
                    seg.scene_index,
                    re_frames,
                    re_timestamps,
                    seg.start_sec,
                    seg.end_sec,
                    seg.frame_detections,
                    seg.primary_subject,
                    seg.matched_subjects,
                    seg.expression_score,
                    seg.subtitle_eval,
                )
            )
    else:
        for clip in clips:
            if max_exports is not None and len(exported_items) >= max_exports:
                break

            decoded_frames = list(
                iter_video_frames(
                    metadata.path,
                    start_sec=clip.start_sec,
                    end_sec=clip.end_sec,
                    sample_fps=float(exp.gif_fps),
                )
            )
            if len(decoded_frames) < 2:
                continue

            raw_frames = [f.rgb for f in decoded_frames]
            raw_timestamps = [f.timestamp_sec for f in decoded_frames]

            # 帧级硬切二次守门：自动选段模式下若片段内仍暗藏硬切，当场劈开成纯净单镜头子段
            if single_clip:
                pure_segments = [(raw_frames, raw_timestamps)]
            else:
                pure_segments = split_frames_on_hard_cuts(
                    raw_frames,
                    raw_timestamps,
                    trim_edge_frames=1,
                    min_frames=min_sub_frames,
                )

            for seg_frames, seg_timestamps in pure_segments:
                if max_exports is not None and len(exported_items) >= max_exports:
                    break
                if len(seg_frames) < 2:
                    continue

                evaluated_clip_count += 1
                seg_start_sec = seg_timestamps[0]
                seg_end_sec = seg_timestamps[-1] + (1.0 / max(1.0, float(exp.gif_fps)))

                frame_detections: Sequence[Sequence[SubjectDetection]] | None = None
                clip_primary_subject: str | None = None
                clip_matched_subjects: tuple[str, ...] = ()
                clip_expression: ExpressionScore | None = None

                if subject_analyzer is not None:
                    ai_res = _analyze_segment_ai(seg_frames)
                    if ai_res is None:
                        subject_filtered_count += 1
                        continue
                    (
                        frame_detections,
                        clip_primary_subject,
                        clip_matched_subjects,
                        clip_expression,
                        _has_face,
                        _face_score,
                    ) = ai_res

                clip_sub = _eval_segment_subtitle(
                    seg_start_sec, seg_end_sec, seg_frames, frame_detections, clip_expression
                )
                if (
                    clip_sub is not None
                    and sel.subtitle_strict_filter
                    and not clip_sub.passed_strict_filter
                ):
                    subtitle_filtered_count += 1
                    continue

                exported_items.append(
                    _encode_segment(
                        clip.scene_index,
                        seg_frames,
                        seg_timestamps,
                        seg_start_sec,
                        seg_end_sec,
                        frame_detections,
                        clip_primary_subject,
                        clip_matched_subjects,
                        clip_expression,
                        clip_sub,
                    )
                )

    manifest_path: Path | None = (target_dir / "gif_manifest.json") if write_manifest else None
    report = GifPipelineReport(
        source_video=metadata.path,
        output_dir=target_dir,
        manifest_path=manifest_path,
        video_width=metadata.width,
        video_height=metadata.height,
        video_fps=metadata.fps,
        video_duration_sec=metadata.duration_sec,
        candidate_clip_count=max(len(clips), evaluated_clip_count),
        subject_filtered_count=subject_filtered_count,
        exported_count=len(exported_items),
        items=tuple(exported_items),
        subtitle_filtered_count=subtitle_filtered_count,
        subtitle_summary=_format_gif_subtitle_summary(resolved_sub_track),
    )

    if manifest_path is not None:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(report.to_json(indent=2), encoding="utf-8")
        except OSError as exc:
            raise ExportError(f"写入动图清单文件失败 ({manifest_path}): {exc}") from exc

    logger.info(
        "动图流水线完成: 候选片段 %d 个，主体过滤 %d 个，导出 %d 个 -> %s",
        report.candidate_clip_count,
        report.subject_filtered_count,
        report.exported_count,
        target_dir,
    )
    return report
