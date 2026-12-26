"""零 AI MVP 端到端静态表情包提取流水线。

采用「低清流式初筛与去重 + 原画质按需流式回取导出」两阶段架构：
1. 探测视频元信息并切分镜头（PyAV + PySceneDetect）；
2. 单遍低清流式扫描：便宜质检 + 混合自适应抽帧 + 两级粗去重（仅保留轻量元数据）；
3. 按升序时间戳回取原分辨率帧，按 MediaExportProfile 编码导出并写入 manifest.json。

全程保持常量级内存占用，属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anime_meme.core.config import AppConfig, ImageFormat
from anime_meme.core.cropping import (
    CropRegion,
    StaticCropConfig,
    apply_crop,
    plan_static_crops,
)
from anime_meme.core.dedup.coarse import CoarseDeduplicator
from anime_meme.core.encoding.image_encoder import save_static_image
from anime_meme.core.exceptions import ConfigError, ExportError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.pipeline.models import ExportedCandidate, MvpPipelineReport
from anime_meme.core.progress import ProgressCallback, ProgressTracker, TaskControl
from anime_meme.core.scoring import (
    EmotionCategory,
    ExpressionScore,
    evaluate_expression_from_analysis,
)
from anime_meme.core.subject.analyzer import SubjectAnalyzerProtocol
from anime_meme.core.subject.models import FrameSubjectAnalysis
from anime_meme.core.subtitle import (
    HardSubtitleOcrProtocol,
    SubtitleEvaluation,
    SubtitleRenderConfig,
    SubtitleTrack,
    evaluate_subtitle_for_frame,
    load_subtitle_for_video,
    render_subtitle_on_frame,
    resolve_subtitle_font_path,
)
from anime_meme.core.video.reader import iter_frames_at_timestamps, probe_video
from anime_meme.core.video.scene_detector import detect_scenes
from anime_meme.core.vision.models import SamplingConfig
from anime_meme.core.vision.sampler import iter_adaptive_frames

logger = get_logger(__name__)

_FORMAT_EXTENSIONS: dict[ImageFormat, str] = {
    ImageFormat.PNG: "png",
    ImageFormat.JPEG: "jpg",
    ImageFormat.WEBP: "webp",
    ImageFormat.AVIF: "avif",
}


@dataclass(frozen=True)
class _PendingExportMeta:
    """第一阶段初筛+去重后保留的轻量待导出元数据（不持有图像数组）。"""

    scene_index: int
    frame_index: int
    timestamp_sec: float
    sample_reason: str
    sharpness: float
    motion_score: float
    sha256: str
    phash_hex: str


def _sanitize_stem(stem: str) -> str:
    """清理视频文件名主干中的不安全路径字符，生成跨平台安全前缀。"""
    cleaned = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", stem).strip("_")
    return cleaned[:48] if cleaned else "video"


def _format_subtitle_summary(track: SubtitleTrack | None) -> str | None:
    """格式化已加载软字幕轨道的可读摘要，便于终端展示与排查。"""
    if track is None:
        return None
    if track.source.value == "embedded":
        idx_str = f"#{track.stream_index}" if track.stream_index is not None else "自动"
        meta = " / ".join(part for part in (track.title, track.language) if part) or "未知语言"
        return f"内嵌软字幕轨 {idx_str} [{meta}]（有效对白 {len(track.cues)} 条）"
    name = track.source_path.name if track.source_path is not None else "外挂字幕"
    return f"外挂软字幕 {name}（有效对白 {len(track.cues)} 条）"


def _analyze_frames_batch(
    analyzer: SubjectAnalyzerProtocol,
    rgbs: Sequence[object],
    *,
    batch_size: int = 8,
) -> list[FrameSubjectAnalysis]:
    """优先调用分析器的微批推理接口，向下兼容仅实现单帧 ``analyze()`` 的自定义分析器。"""
    if not rgbs:
        return []
    batch_fn = getattr(analyzer, "analyze_batch", None)
    if callable(batch_fn):
        return list(batch_fn(rgbs, batch_size=batch_size))
    return [analyzer.analyze(rgb) for rgb in rgbs]  # type: ignore[arg-type]


def run_mvp_pipeline(
    video_path: str | Path,
    *,
    config: AppConfig | None = None,
    output_dir: str | Path | None = None,
    sampling_config: SamplingConfig | None = None,
    subject_analyzer: SubjectAnalyzerProtocol | None = None,
    crop_config: StaticCropConfig | None = None,
    emotions: Sequence[EmotionCategory] | None = None,
    subtitle_path: str | Path | None = None,
    subtitle_stream_index: int | None = None,
    subtitle_track: SubtitleTrack | None = None,
    auto_load_subtitle: bool = True,
    detect_hard_subtitle: bool = False,
    ocr_detector: HardSubtitleOcrProtocol | None = None,
    burn_subtitle: bool = False,
    subtitle_font_path: str | Path | None = None,
    max_exports: int | None = None,
    write_manifest: bool = True,
    progress_callback: ProgressCallback | None = None,
    ai_batch_size: int = 8,
    task_control: TaskControl | None = None,
) -> MvpPipelineReport:
    """执行端到端静态表情包提取流程（支持可选 ONNX 主体识别与智能居中留白裁剪）。

    Args:
        video_path: 输入本地视频路径。
        config: 可选 ``AppConfig`` 总配置；为 None 时采用默认配置。
        output_dir: 可选导出目录路径（优先级高于 ``config.output_dir``）。
        sampling_config: 可选自定义抽帧阈值配置；为 None 时联动 ``config.selection.analysis_preset``。
        subject_analyzer: 可选主体分析器（如 ``OnnxSubjectAnalyzer``）；仅对通过质检与去重
            的少量候选帧执行，严禁逐帧调用。
        crop_config: 可选静态智能裁剪配置（支持自定义高宽比、真实原图留白与多人策略）。
        max_exports: 可选最大导出张数上限（正整数）；达到上限即停止或按正脸优先级截断。
        write_manifest: 是否在输出目录生成 ``manifest.json`` 清单文件，默认 True。

    Returns:
        MvpPipelineReport: 包含统计摘要与每张导出图元数据的完整报告对象。

    Raises:
        ConfigError: 配置对象或参数非法时抛出。
        VideoReadError: 视频打开、切分或解码失败时抛出。
        ExportError: 导出图片或写入清单文件失败时抛出。
    """
    if config is None:
        effective_config = AppConfig()
    elif isinstance(config, AppConfig):
        effective_config = config
    else:
        raise ConfigError("config 必须为 AppConfig 实例")

    if crop_config is not None and not isinstance(crop_config, StaticCropConfig):
        raise ConfigError("crop_config 必须为 StaticCropConfig 实例")

    if max_exports is not None:
        if isinstance(max_exports, bool) or not isinstance(max_exports, int) or max_exports < 1:
            raise ConfigError(f"max_exports 必须为正整数，当前值: {max_exports!r}")

    if not isinstance(write_manifest, bool):
        raise ConfigError(
            f"write_manifest 必须为布尔值，实际为 {type(write_manifest).__name__}"
        )

    target_dir = Path(output_dir) if output_dir is not None else Path(effective_config.output_dir)

    def _checkpoint() -> None:
        if task_control is not None:
            task_control.checkpoint()

    # 1. 探测原视频元信息
    _checkpoint()
    tracker = ProgressTracker(
        progress_callback,
        stage_weights=(
            ("scene_detect", "镜头切分与字幕加载", 0.15),
            ("sampling", "低清流式抽帧与去重", 0.35),
            ("ai_analyze", "AI 主体与表情微批分析", 0.35),
            ("export", "高清回取与编码导出", 0.15),
        ),
        task_control=task_control,
    )
    tracker.update("scene_detect", 0, 2, message="正在探测视频与切分镜头...", force=True)
    metadata = probe_video(video_path)
    logger.info(
        "开始零 AI MVP 流水线: %s (%dx%d, %.2f fps, %.2fs)",
        metadata.path.name,
        metadata.width,
        metadata.height,
        metadata.fps,
        metadata.duration_sec,
    )

    # 2. 镜头切分与软字幕加载（优先外挂 > 同目录自动发现 > 容器内嵌软字幕）
    scenes = detect_scenes(
        metadata.path,
        start_sec=effective_config.selection.start_sec,
        end_sec=effective_config.selection.end_sec,
    )
    tracker.update("scene_detect", 1, 2, message=f"已识别 {len(scenes)} 个镜头，正在检查字幕...", force=True)
    _checkpoint()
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
    tracker.update("scene_detect", 2, 2, message="准备开始流式初筛", force=True)

    # 3 & 4. 第一阶段：低清流式抽帧 + 便宜质检 + 两级粗去重（不缓存原图）
    deduplicator = CoarseDeduplicator.from_selection_profile(effective_config.selection)
    pending_exports: list[_PendingExportMeta] = []
    sampled_count = 0
    dedup_dropped_count = 0
    eff_start = effective_config.selection.start_sec or 0.0
    eff_end = (
        effective_config.selection.end_sec
        if effective_config.selection.end_sec is not None
        else metadata.duration_sec
    )
    eff_span = max(0.1, eff_end - eff_start)

    for sample in iter_adaptive_frames(
        metadata.path,
        scenes=scenes,
        config=sampling_config,
        selection_profile=effective_config.selection,
        keep_rgb=True,
    ):
        _checkpoint()
        assert sample.rgb is not None
        sampled_count += 1
        rel_progress = int(max(0.0, min(1000.0, ((sample.timestamp_sec - eff_start) / eff_span) * 1000.0)))
        tracker.update(
            "sampling",
            rel_progress,
            1000,
            message=f"已初筛 {sampled_count} 帧（保留 {len(pending_exports)} 帧）",
        )
        candidate_id = f"s{sample.scene_index:03d}_f{sample.frame_index:06d}"
        dedup_res = deduplicator.check_and_add(candidate_id, sample.rgb)
        if dedup_res.is_duplicate:
            dedup_dropped_count += 1
            continue

        pending_exports.append(
            _PendingExportMeta(
                scene_index=sample.scene_index,
                frame_index=sample.frame_index,
                timestamp_sec=sample.timestamp_sec,
                sample_reason=sample.reason.value,
                sharpness=sample.quality.sharpness,
                motion_score=sample.motion_score,
                sha256=dedup_res.fingerprint.sha256,
                phash_hex=dedup_res.fingerprint.phash_hex,
            )
        )
        if (
            subject_analyzer is None
            and not subtitle_active
            and max_exports is not None
            and len(pending_exports) >= max_exports
        ):
            logger.info("已达到 max_exports=%d 上限，提前结束初筛扫描。", max_exports)
            break

    # 5. 第二阶段：按升序时间戳回取原分辨率帧（可选 AI 主体/表情 + 字幕双维度筛选）并编码导出
    exported_items: list[ExportedCandidate] = []
    subject_filtered_count = 0
    subtitle_filtered_count = 0
    safe_stem = _sanitize_stem(metadata.path.stem)
    file_ext = _FORMAT_EXTENSIONS[effective_config.export.image_format]

    def _export_one(
        pending: _PendingExportMeta,
        hq_rgb: object,
        analysis: FrameSubjectAnalysis | None,
        expression_score: ExpressionScore | None = None,
        subtitle_eval: SubtitleEvaluation | None = None,
        crop_region: CropRegion | None = None,
        suffix: str = "",
    ) -> ExportedCandidate:
        ts_ms = int(round(pending.timestamp_sec * 1000))
        file_name = (
            f"{safe_stem}_s{pending.scene_index:03d}"
            f"_t{ts_ms:07d}_f{pending.frame_index:06d}{suffix}.{file_ext}"
        )
        file_path = target_dir / file_name
        png_metadata = {
            "generator": "anime-meme-studio",
            "source_video": metadata.path.name,
            "scene_index": str(pending.scene_index),
            "frame_index": str(pending.frame_index),
            "timestamp_sec": f"{pending.timestamp_sec:.4f}",
            "sample_reason": pending.sample_reason,
            "sharpness": f"{pending.sharpness:.2f}",
            "phash": pending.phash_hex,
            "sha256": pending.sha256,
        }
        if analysis is not None:
            if analysis.primary_category is not None:
                png_metadata["primary_subject"] = analysis.primary_category.value
            png_metadata["has_front_face"] = "true" if analysis.has_front_face else "false"
        if expression_score is not None:
            png_metadata["expression_intensity"] = f"{expression_score.intensity:.4f}"
            png_metadata["expression_match"] = f"{expression_score.match_score:.4f}"
            png_metadata["primary_emotion"] = expression_score.primary_emotion.value
        if subtitle_eval is not None:
            png_metadata["subtitle_mode"] = subtitle_eval.mode.value
            png_metadata["subtitle_score"] = f"{subtitle_eval.combined_score:.4f}"
            if subtitle_eval.semantic.text:
                png_metadata["subtitle_text"] = subtitle_eval.semantic.text

        img_to_save = hq_rgb
        if crop_region is not None:
            assert crop_config is not None
            img_to_save = apply_crop(
                hq_rgb,  # type: ignore[arg-type]
                crop_region,
                padding_fill_mode=crop_config.padding_fill_mode,
            )
            png_metadata["crop_target"] = crop_region.target_label
            png_metadata["crop_box"] = (
                f"{crop_region.x1},{crop_region.y1},{crop_region.x2},{crop_region.y2}"
            )

        # 先裁剪再烧录软字幕：确保即使 1:1 头像裁剪，台词也完整居中显示在底部不被裁掉
        if (
            burn_subtitle
            and subtitle_eval is not None
            and subtitle_eval.semantic.text
        ):
            img_to_save = render_subtitle_on_frame(
                img_to_save,  # type: ignore[arg-type]
                subtitle_eval.semantic.text,
                config=resolved_render_cfg,
            )
            png_metadata["subtitle_burned"] = "true"

        saved = save_static_image(
            img_to_save,  # type: ignore[arg-type]
            file_path,
            profile=effective_config.export,
            metadata=png_metadata,
        )
        return ExportedCandidate(
            file_name=file_name,
            file_path=saved.path,
            scene_index=pending.scene_index,
            frame_index=pending.frame_index,
            timestamp_sec=pending.timestamp_sec,
            sample_reason=pending.sample_reason,
            sharpness=pending.sharpness,
            motion_score=pending.motion_score,
            sha256=pending.sha256,
            phash_hex=pending.phash_hex,
            format=saved.format.value,
            width=saved.width,
            height=saved.height,
            file_size_bytes=saved.file_size_bytes,
            primary_subject=(
                analysis.primary_category.value
                if analysis is not None and analysis.primary_category is not None
                else None
            ),
            matched_subjects=(
                tuple(cat.value for cat in analysis.matched_categories)
                if analysis is not None
                else ()
            ),
            has_front_face=analysis.has_front_face if analysis is not None else False,
            front_face_score=analysis.front_face_score if analysis is not None else 0.0,
            detections=(
                tuple(det.to_dict() for det in analysis.detections)
                if analysis is not None
                else ()
            ),
            top_tags=analysis.top_tags if analysis is not None else (),
            crop_region=crop_region.to_dict() if crop_region is not None else None,
            expression=expression_score.to_dict() if expression_score is not None else None,
            subtitle=subtitle_eval.to_dict() if subtitle_eval is not None else None,
        )

    def _export_frame_with_crop(
        pending: _PendingExportMeta,
        hq_rgb: object,
        analysis: FrameSubjectAnalysis | None,
        expression_score: ExpressionScore | None = None,
        subtitle_eval: SubtitleEvaluation | None = None,
    ) -> int:
        """按 crop_config 导出一帧的 0/1/N 张图，返回因严格目标未命中而跳过的计数。"""
        if crop_config is None:
            exported_items.append(
                _export_one(
                    pending,
                    hq_rgb,
                    analysis,
                    expression_score=expression_score,
                    subtitle_eval=subtitle_eval,
                )
            )
            return 0

        hq_h, hq_w = hq_rgb.shape[:2]  # type: ignore[attr-defined]
        dets = analysis.detections if analysis is not None else ()
        regions = plan_static_crops(hq_w, hq_h, dets, config=crop_config)
        if not regions:
            return 1

        multi = len(regions) > 1
        for region in regions:
            suffix = f"_{region.target_label}" if multi else ""
            exported_items.append(
                _export_one(
                    pending,
                    hq_rgb,
                    analysis,
                    expression_score=expression_score,
                    subtitle_eval=subtitle_eval,
                    crop_region=region,
                    suffix=suffix,
                )
            )
            if max_exports is not None and len(exported_items) >= max_exports:
                break
        return 0

    def _eval_frame_subtitle(
        pending: _PendingExportMeta,
        hq_rgb: object,
        analysis: FrameSubjectAnalysis | None,
        expression_score: ExpressionScore | None,
    ) -> SubtitleEvaluation | None:
        if not subtitle_active:
            return None
        return evaluate_subtitle_for_frame(
            pending.timestamp_sec,
            profile=effective_config.selection,
            track=resolved_sub_track,
            frame_rgb=hq_rgb,  # type: ignore[arg-type]
            detections=analysis.detections if analysis is not None else (),
            expression_score=expression_score,
            detect_hard_subtitle=detect_hard_subtitle,
            ocr_detector=ocr_detector,
        )

    tracker.update(
        "sampling",
        1000,
        1000,
        message=f"初筛完成，待分析候选 {len(pending_exports)} 帧",
        force=True,
    )
    if pending_exports:
        target_timestamps = [item.timestamp_sec for item in pending_exports]
        hq_frames = iter_frames_at_timestamps(metadata.path, target_timestamps)
        batch_cap = max(1, int(ai_batch_size))
        total_pending = len(pending_exports)

        if subject_analyzer is None and not subtitle_active:
            tracker.update("ai_analyze", 1, 1, message="零 AI 模式，直接导出", force=True)
            for idx_p, (pending, hq_frame) in enumerate(zip(pending_exports, hq_frames), start=1):
                _checkpoint()
                subject_filtered_count += _export_frame_with_crop(pending, hq_frame.rgb, None)
                tracker.update(
                    "export",
                    idx_p,
                    total_pending,
                    message=f"已导出 {len(exported_items)} 张",
                )
                if max_exports is not None and len(exported_items) >= max_exports:
                    break
        elif max_exports is None:
            # 无需按上限重排时：按微批（默认 8 帧）滚动执行 AI 推理并边裁边落盘，严格控内存
            processed_cnt = 0
            pair_iter = zip(pending_exports, hq_frames)
            while True:
                _checkpoint()
                chunk_pairs = []
                for _ in range(batch_cap):
                    nxt = next(pair_iter, None)
                    if nxt is None:
                        break
                    chunk_pairs.append(nxt)
                if not chunk_pairs:
                    break

                chunk_rgbs = [hq.rgb for _, hq in chunk_pairs]
                chunk_analyses: list[FrameSubjectAnalysis | None] = (
                    _analyze_frames_batch(subject_analyzer, chunk_rgbs, batch_size=batch_cap)
                    if subject_analyzer is not None
                    else [None] * len(chunk_pairs)
                )

                for (pending, hq_frame), analysis in zip(chunk_pairs, chunk_analyses):
                    _checkpoint()
                    processed_cnt += 1
                    expr_score: ExpressionScore | None = None
                    if subject_analyzer is not None and analysis is not None:
                        if not analysis.matches_profile(effective_config.selection):
                            subject_filtered_count += 1
                            continue
                        expr_score = evaluate_expression_from_analysis(
                            analysis, effective_config.selection
                        )
                        if not expr_score.matches_emotions(emotions):
                            subject_filtered_count += 1
                            continue

                    sub_eval = _eval_frame_subtitle(pending, hq_frame.rgb, analysis, expr_score)
                    if (
                        sub_eval is not None
                        and effective_config.selection.subtitle_strict_filter
                        and not sub_eval.passed_strict_filter
                    ):
                        subtitle_filtered_count += 1
                        continue

                    subject_filtered_count += _export_frame_with_crop(
                        pending,
                        hq_frame.rgb,
                        analysis,
                        expression_score=expr_score,
                        subtitle_eval=sub_eval,
                    )
                tracker.update(
                    "ai_analyze",
                    processed_cnt,
                    total_pending,
                    message=f"已分析 {processed_cnt}/{total_pending} 帧，已导出 {len(exported_items)} 张",
                )
            tracker.update("export", 1, 1, message=f"共导出 {len(exported_items)} 张", force=True)
        else:
            # 启用 AI 或字幕评估且设有 max_exports 时：微批推理仅缓存轻量元数据，再按综合分精排回取
            matched_records: list[
                tuple[
                    _PendingExportMeta,
                    FrameSubjectAnalysis | None,
                    ExpressionScore | None,
                    SubtitleEvaluation | None,
                ]
            ] = []
            processed_cnt = 0
            pair_iter = zip(pending_exports, hq_frames)
            while True:
                _checkpoint()
                chunk_pairs = []
                for _ in range(batch_cap):
                    nxt = next(pair_iter, None)
                    if nxt is None:
                        break
                    chunk_pairs.append(nxt)
                if not chunk_pairs:
                    break

                chunk_rgbs = [hq.rgb for _, hq in chunk_pairs]
                chunk_analyses = (
                    _analyze_frames_batch(subject_analyzer, chunk_rgbs, batch_size=batch_cap)
                    if subject_analyzer is not None
                    else [None] * len(chunk_pairs)
                )

                for (pending, hq_frame), analysis in zip(chunk_pairs, chunk_analyses):
                    _checkpoint()
                    processed_cnt += 1
                    expr_score = None
                    if subject_analyzer is not None and analysis is not None:
                        if not analysis.matches_profile(effective_config.selection):
                            subject_filtered_count += 1
                            continue
                        expr_score = evaluate_expression_from_analysis(
                            analysis, effective_config.selection
                        )
                        if not expr_score.matches_emotions(emotions):
                            subject_filtered_count += 1
                            continue

                    sub_eval = _eval_frame_subtitle(pending, hq_frame.rgb, analysis, expr_score)
                    if (
                        sub_eval is not None
                        and effective_config.selection.subtitle_strict_filter
                        and not sub_eval.passed_strict_filter
                    ):
                        subtitle_filtered_count += 1
                        continue
                    matched_records.append((pending, analysis, expr_score, sub_eval))
                tracker.update(
                    "ai_analyze",
                    processed_cnt,
                    total_pending,
                    message=f"微批分析 {processed_cnt}/{total_pending} 帧（命中 {len(matched_records)} 帧）",
                )

            def _rank_key(
                rec: tuple[
                    _PendingExportMeta,
                    FrameSubjectAnalysis | None,
                    ExpressionScore | None,
                    SubtitleEvaluation | None,
                ],
            ) -> tuple[float, float]:
                pend, ana, expr, sub = rec
                if expr is not None and sub is not None and ana is not None:
                    composite = (
                        expr.match_score * 0.40
                        + sub.combined_score * 0.35
                        + (0.15 if ana.has_front_face else 0.0)
                        + ana.front_face_score * 0.10
                    )
                elif expr is not None and ana is not None:
                    composite = (
                        expr.match_score * 0.60
                        + (0.25 if ana.has_front_face else 0.0)
                        + ana.front_face_score * 0.15
                    )
                elif sub is not None:
                    composite = sub.combined_score
                else:
                    composite = 0.0
                return (composite, pend.sharpness)

            if len(matched_records) > max_exports:
                matched_records.sort(key=_rank_key, reverse=True)
                matched_records = matched_records[:max_exports]
                matched_records.sort(key=lambda rec: rec[0].timestamp_sec)

            if matched_records:
                final_timestamps = [rec[0].timestamp_sec for rec in matched_records]
                final_frames = iter_frames_at_timestamps(metadata.path, final_timestamps)
                total_final = len(matched_records)
                for exp_idx, ((pending, analysis, expr_score, sub_eval), hq_frame) in enumerate(
                    zip(matched_records, final_frames), start=1
                ):
                    _checkpoint()
                    subject_filtered_count += _export_frame_with_crop(
                        pending,
                        hq_frame.rgb,
                        analysis,
                        expression_score=expr_score,
                        subtitle_eval=sub_eval,
                    )
                    tracker.update(
                        "export",
                        exp_idx,
                        total_final,
                        message=f"正在导出精选静图 {exp_idx}/{total_final}",
                    )
                    if len(exported_items) >= max_exports:
                        break

    manifest_path: Path | None = (target_dir / "manifest.json") if write_manifest else None
    report = MvpPipelineReport(
        source_video=metadata.path,
        output_dir=target_dir,
        manifest_path=manifest_path,
        video_width=metadata.width,
        video_height=metadata.height,
        video_fps=metadata.fps,
        video_duration_sec=metadata.duration_sec,
        scene_count=len(scenes),
        sampled_count=sampled_count,
        dedup_dropped_count=dedup_dropped_count,
        exported_count=len(exported_items),
        items=tuple(exported_items),
        subject_filtered_count=subject_filtered_count,
        subtitle_filtered_count=subtitle_filtered_count,
        subtitle_summary=_format_subtitle_summary(resolved_sub_track),
    )

    if manifest_path is not None:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(report.to_json(indent=2), encoding="utf-8")
        except OSError as exc:
            raise ExportError(f"写入清单文件失败 ({manifest_path}): {exc}") from exc

    logger.info(
        "零 AI MVP 流水线完成: 镜头 %d 个，初筛 %d 帧，去重拦截 %d 帧，导出 %d 张 -> %s",
        report.scene_count,
        report.sampled_count,
        report.dedup_dropped_count,
        report.exported_count,
        target_dir,
    )
    tracker.finish(message=f"静态图提取完成，共导出 {report.exported_count} 张")
    return report
