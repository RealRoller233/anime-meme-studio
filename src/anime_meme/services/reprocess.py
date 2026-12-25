"""基于 SQLite 素材库元数据的秒级重新裁剪与重新编码服务。

直接根据数据库保存的「源视频路径 + 时间戳/时间区间 + 已识别人脸框/运动包络框 + 字幕文本」，
只回取目标单帧或数秒片段进行重裁、改比例、补烧字幕或重压动图，**完全无需重跑全片扫描与 ONNX 模型**。

严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from anime_meme.core.config import (
    AnimatedFormat,
    GifCropMode,
    ImageFormat,
    MediaExportProfile,
    PaddingFillMode,
)
from anime_meme.core.cropping import (
    CropRegion,
    CropTargetStrategy,
    MotionEnvelope,
    StaticCropConfig,
    apply_crop,
    compute_motion_envelope,
    plan_dynamic_gif_crop,
    plan_static_crops,
)
from anime_meme.core.encoding import (
    ExportedAnimation,
    ExportedImage,
    encode_animated_frames,
    save_static_image,
)
from anime_meme.core.exceptions import ConfigError, VideoReadError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.subject import BoundingBox, SubjectDetection
from anime_meme.core.subtitle import (
    SubtitleRenderConfig,
    SubtitleTrack,
    load_subtitle_for_video,
    render_subtitle_on_frame,
    resolve_subtitle_font_path,
)
from anime_meme.core.video.reader import iter_frames_at_timestamps, iter_video_frames
from anime_meme.storage.database import LibraryStore
from anime_meme.storage.models import AssetKind

logger = get_logger(__name__)

_EXT_TO_IMAGE_FORMAT: dict[str, ImageFormat] = {
    ".png": ImageFormat.PNG,
    ".jpg": ImageFormat.JPEG,
    ".jpeg": ImageFormat.JPEG,
    ".webp": ImageFormat.WEBP,
    ".avif": ImageFormat.AVIF,
}
_EXT_TO_ANIMATED_FORMAT: dict[str, AnimatedFormat] = {
    ".gif": AnimatedFormat.GIF,
    ".webp": AnimatedFormat.WEBP,
    ".apng": AnimatedFormat.APNG,
}


def _reconstruct_detections(
    raw_dets: Sequence[dict[str, Any]],
) -> tuple[SubjectDetection, ...]:
    """从 SQLite JSON 恢复 ``SubjectDetection`` 边界框列表，无需重跑 ONNX 模型。"""
    restored: list[SubjectDetection] = []
    for item in raw_dets:
        bbox_raw = item.get("bbox")
        if not isinstance(bbox_raw, dict):
            continue
        try:
            box = BoundingBox(
                x1=float(bbox_raw["x1"]),
                y1=float(bbox_raw["y1"]),
                x2=float(bbox_raw["x2"]),
                y2=float(bbox_raw["y2"]),
            )
            restored.append(
                SubjectDetection(
                    kind=str(item.get("kind") or "head"),
                    confidence=float(item.get("confidence") or 0.9),
                    bbox=box,
                    character_id=item.get("character_id"),
                )
            )
        except (KeyError, TypeError, ValueError, ConfigError):
            continue
    return tuple(restored)


def _reconstruct_motion_envelope(
    crop_info: dict[str, Any] | None,
    frame_count: int,
) -> MotionEnvelope | None:
    """从库内保存的 ``dynamic_crop`` JSON 恢复第 1 层 ``MotionEnvelope``。"""
    if not isinstance(crop_info, dict):
        return None
    env_raw = crop_info.get("motion_envelope")
    if not isinstance(env_raw, dict) or not isinstance(env_raw.get("bbox"), dict):
        return None

    def _parse_box(raw: Any) -> BoundingBox | None:
        if not isinstance(raw, dict):
            return None
        try:
            return BoundingBox(
                x1=float(raw["x1"]),
                y1=float(raw["y1"]),
                x2=float(raw["x2"]),
                y2=float(raw["y2"]),
            )
        except (KeyError, TypeError, ValueError, ConfigError):
            return None

    main_box = _parse_box(env_raw.get("bbox"))
    if main_box is None:
        return None
    return MotionEnvelope(
        bbox=main_box,
        subject_box=_parse_box(env_raw.get("subject_box")),
        motion_hotspot_box=_parse_box(env_raw.get("motion_hotspot_box")),
        sample_frame_count=frame_count,
    )


def reprocess_image_asset(
    store: LibraryStore,
    asset_id: int,
    output_path: str | Path,
    *,
    crop_subject: bool = True,
    aspect_ratio: str | float | None = None,
    crop_padding: float = 0.35,
    target_strategy: CropTargetStrategy = CropTargetStrategy.PRIMARY,
    target_index: int = 1,
    allow_overflow_padding: bool = False,
    padding_fill_mode: PaddingFillMode = PaddingFillMode.BLUR,
    image_format: ImageFormat | None = None,
    burn_subtitle: bool = False,
    subtitle_text: str | None = None,
    subtitle_font_path: str | Path | None = None,
    update_record: bool = False,
) -> ExportedImage:
    """秒级重新裁剪并重新编码库内某条静态图素材（不重跑视频扫描与 AI）。"""
    asset = store.get_asset(asset_id)
    if asset is None:
        raise ConfigError(f"素材库中不存在记录 #{asset_id}")
    if asset.kind is not AssetKind.IMAGE:
        raise ConfigError(f"素材 #{asset_id} 类型为 {asset.kind.value}，请改用 reprocess_gif_asset")
    if asset.timestamp_sec is None:
        raise ConfigError(f"素材 #{asset_id} 缺少 timestamp_sec，无法回取原视频帧")
    if not asset.source_video_path.exists():
        raise VideoReadError(
            f"原视频文件已移动或不存在，无法秒级重裁: {asset.source_video_path}"
        )

    out_path = Path(output_path)
    resolved_fmt = (
        image_format
        if image_format is not None
        else _EXT_TO_IMAGE_FORMAT.get(out_path.suffix.lower(), ImageFormat.PNG)
    )

    render_cfg: SubtitleRenderConfig | None = None
    if burn_subtitle:
        render_cfg = SubtitleRenderConfig(
            font_path=resolve_subtitle_font_path(subtitle_font_path)
        )

    frames = list(iter_frames_at_timestamps(asset.source_video_path, [asset.timestamp_sec]))
    if not frames:
        raise VideoReadError(
            f"无法从原视频 {asset.source_video_path.name} 回取 t={asset.timestamp_sec:.3f}s 帧"
        )
    rgb = frames[0].rgb
    h, w = rgb.shape[:2]

    chosen_region: CropRegion | None = None
    img_to_save: np.ndarray = rgb
    if crop_subject or aspect_ratio is not None:
        dets = _reconstruct_detections(asset.detections)
        crop_cfg = StaticCropConfig(
            aspect_ratio=aspect_ratio,
            padding_ratio=crop_padding,
            target_strategy=target_strategy,
            target_index=target_index,
            strict_target=False,
            allow_overflow_padding=allow_overflow_padding,
            padding_fill_mode=padding_fill_mode,
        )
        regions = plan_static_crops(w, h, dets, config=crop_cfg)
        if regions:
            chosen_region = regions[0]
            img_to_save = apply_crop(
                rgb,
                chosen_region,
                padding_fill_mode=padding_fill_mode,
            )

    text_to_burn = subtitle_text if subtitle_text is not None else asset.subtitle_text
    if burn_subtitle and text_to_burn:
        img_to_save = render_subtitle_on_frame(img_to_save, text_to_burn, config=render_cfg)

    meta: dict[str, str] = {
        "generator": "anime-meme-studio",
        "reprocessed_from_asset_id": str(asset.asset_id),
        "source_video": asset.source_video_path.name,
        "timestamp_sec": f"{asset.timestamp_sec:.4f}",
    }
    if chosen_region is not None:
        meta["crop_box"] = (
            f"{chosen_region.x1},{chosen_region.y1},{chosen_region.x2},{chosen_region.y2}"
        )
    if burn_subtitle and text_to_burn:
        meta["subtitle_text"] = text_to_burn
        meta["subtitle_burned"] = "true"

    profile = MediaExportProfile(image_format=resolved_fmt)
    saved = save_static_image(img_to_save, out_path, profile=profile, metadata=meta)

    if update_record:
        store.update_asset_output(
            asset.asset_id,
            file_path=saved.path,
            width=saved.width,
            height=saved.height,
            fmt=saved.format.value,
            file_size_bytes=saved.file_size_bytes,
            crop_info=chosen_region.to_dict() if chosen_region is not None else None,
        )

    logger.info(
        "秒级重裁静图完成 (asset #%d -> %s, %dx%d)",
        asset.asset_id,
        saved.path.name,
        saved.width,
        saved.height,
    )
    return saved


def reprocess_gif_asset(
    store: LibraryStore,
    asset_id: int,
    output_path: str | Path,
    *,
    fps: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
    max_size_mb: float | None = None,
    animated_format: AnimatedFormat | None = None,
    crop_mode: GifCropMode | None = None,
    aspect_ratio: str | float | None = None,
    crop_padding: float | None = None,
    burn_subtitle: bool = False,
    subtitle_text: str | None = None,
    subtitle_path: str | Path | None = None,
    subtitle_stream_index: int | None = None,
    subtitle_font_path: str | Path | None = None,
    update_record: bool = False,
) -> ExportedAnimation:
    """秒级重新裁剪并重新编码库内某条动图素材（仅回解该片段，不重跑全片）。"""
    asset = store.get_asset(asset_id)
    if asset is None:
        raise ConfigError(f"素材库中不存在记录 #{asset_id}")
    if asset.kind is not AssetKind.GIF:
        raise ConfigError(f"素材 #{asset_id} 类型为 {asset.kind.value}，请改用 reprocess_image_asset")
    if asset.start_sec is None or asset.end_sec is None or asset.end_sec <= asset.start_sec:
        raise ConfigError(f"素材 #{asset_id} 缺少有效 start_sec / end_sec，无法重编动图")
    if not asset.source_video_path.exists():
        raise VideoReadError(
            f"原视频文件已移动或不存在，无法秒级重编动图: {asset.source_video_path}"
        )

    out_path = Path(output_path)
    resolved_fmt = (
        animated_format
        if animated_format is not None
        else _EXT_TO_ANIMATED_FORMAT.get(out_path.suffix.lower(), AnimatedFormat.GIF)
    )
    effective_fps = int(fps) if fps is not None else max(1, int(round(asset.fps or 15.0)))

    export_profile = MediaExportProfile(
        animated_format=resolved_fmt,
        gif_crop_mode=crop_mode if crop_mode is not None else GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO,
        gif_max_width=max_width if max_width is not None else 640,
        gif_max_height=max_height if max_height is not None else 640,
        gif_fps=effective_fps,
        gif_max_size_mb=max_size_mb,
    )

    render_cfg: SubtitleRenderConfig | None = None
    sub_track: SubtitleTrack | None = None
    if burn_subtitle:
        render_cfg = SubtitleRenderConfig(
            font_path=resolve_subtitle_font_path(subtitle_font_path)
        )
        if subtitle_text is None:
            sub_track = load_subtitle_for_video(
                asset.source_video_path,
                external_subtitle_path=subtitle_path,
                embedded_stream_index=subtitle_stream_index,
                auto_discover_external=True,
                allow_embedded=True,
            )

    decoded = list(
        iter_video_frames(
            asset.source_video_path,
            start_sec=asset.start_sec,
            end_sec=asset.end_sec,
            sample_fps=float(effective_fps),
        )
    )
    if len(decoded) < 2:
        raise VideoReadError(
            f"从原视频 {asset.source_video_path.name} [{asset.start_sec:.2f}s, {asset.end_sec:.2f}s] 解码帧不足"
        )

    frames = [f.rgb for f in decoded]
    timestamps = [f.timestamp_sec for f in decoded]
    src_h, src_w = frames[0].shape[:2]

    envelope = _reconstruct_motion_envelope(asset.crop_info, len(frames))
    if envelope is None:
        envelope = compute_motion_envelope(frames)

    plan = plan_dynamic_gif_crop(
        envelope,
        src_w,
        src_h,
        export_profile=export_profile,
        aspect_ratio=aspect_ratio,
        padding_ratio=crop_padding,
        crop_mode=export_profile.gif_crop_mode,
    )

    cropped_frames: list[np.ndarray] = []
    for frame, ts in zip(frames, timestamps):
        cropped = apply_crop(
            frame,
            plan.crop_region,
            padding_fill_mode=plan.output_canvas.padding_fill_mode,
        )
        if burn_subtitle:
            line_text = ""
            if subtitle_text is not None:
                line_text = subtitle_text
            elif sub_track is not None:
                cues = sub_track.query_at(ts)
                seen: list[str] = []
                for cue in cues:
                    t = cue.text.strip()
                    if t and t not in seen:
                        seen.append(t)
                line_text = " / ".join(seen)
            else:
                line_text = asset.subtitle_text
            if line_text:
                cropped = render_subtitle_on_frame(cropped, line_text, config=render_cfg)
        cropped_frames.append(cropped)

    exported = encode_animated_frames(
        cropped_frames,
        out_path,
        profile=export_profile,
        fps=float(effective_fps),
        target_size=(plan.output_canvas.width, plan.output_canvas.height),
    )

    if update_record:
        store.update_asset_output(
            asset.asset_id,
            file_path=exported.path,
            width=exported.width,
            height=exported.height,
            fmt=exported.format.value,
            file_size_bytes=exported.file_size_bytes,
            crop_info=plan.to_dict(),
            fps=exported.fps,
            frame_count=exported.frame_count,
            duration_sec=exported.duration_sec,
        )

    logger.info(
        "秒级重编动图完成 (asset #%d -> %s, %dx%d, %.1f fps)",
        asset.asset_id,
        exported.path.name,
        exported.width,
        exported.height,
        exported.fps,
    )
    return exported
