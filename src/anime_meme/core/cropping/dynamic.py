"""GIF 三层动态裁剪核心模块（落实核心产品约束 4）。

严格区分三个层次，绝不混为一谈：
1. ``MotionEnvelope``：整段动图全时段内，主体（头/脸/动物）轨迹与去全局平移后的
   肢体运动差分热区的最大外接包络框；
2. ``CropRegion``：在 ``MotionEnvelope`` 外围按留白比例扩展真实原图背景；
3. ``OutputCanvas``：最终输出尺寸与比例策略，默认 ``motion_priority_flexible_ratio``
   （运动完整优先，允许偏离固定高宽比），另支持 ``strict_ratio_with_padding``（严格比例+补边）。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from anime_meme.core.config import GifCropMode, MediaExportProfile, PaddingFillMode
from anime_meme.core.cropping.geometry import (
    apply_crop,
    compute_crop_region,
    group_subject_entities,
)
from anime_meme.core.cropping.models import (
    CropRegion,
    CropTargetStrategy,
    parse_aspect_ratio,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.subject.models import BoundingBox, SubjectDetection
from anime_meme.core.vision.quality import _align_luma_contrast, to_eval_gray


@dataclass(frozen=True)
class MotionEnvelope:
    """GIF 三层裁剪第 1 层：全时段最大运动包络框（原图像素坐标）。"""

    bbox: BoundingBox
    subject_box: BoundingBox | None
    motion_hotspot_box: BoundingBox | None
    sample_frame_count: int

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 gif_manifest.json 的字典。"""
        return {
            "bbox": self.bbox.to_dict(),
            "subject_box": self.subject_box.to_dict() if self.subject_box else None,
            "motion_hotspot_box": (
                self.motion_hotspot_box.to_dict() if self.motion_hotspot_box else None
            ),
            "sample_frame_count": self.sample_frame_count,
        }


@dataclass(frozen=True)
class OutputCanvas:
    """GIF 三层裁剪第 3 层：最终输出画布尺寸与比例策略。"""

    width: int
    height: int
    mode: GifCropMode
    padding_fill_mode: PaddingFillMode

    def __post_init__(self) -> None:
        if self.width < 16 or self.height < 16:
            raise ConfigError(f"OutputCanvas 尺寸过小: {self.width}x{self.height}")

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "width": self.width,
            "height": self.height,
            "mode": self.mode.value,
            "padding_fill_mode": self.padding_fill_mode.value,
        }


@dataclass(frozen=True)
class DynamicCropPlan:
    """完整的 GIF 三层动态裁剪规划方案。"""

    motion_envelope: MotionEnvelope
    crop_region: CropRegion
    output_canvas: OutputCanvas

    def to_dict(self) -> dict[str, Any]:
        """序列化为包含三层完整信息的字典。"""
        return {
            "motion_envelope": self.motion_envelope.to_dict(),
            "crop_region": self.crop_region.to_dict(),
            "output_canvas": self.output_canvas.to_dict(),
        }


def _union_boxes(boxes: Sequence[BoundingBox]) -> BoundingBox:
    return BoundingBox(
        x1=min(b.x1 for b in boxes),
        y1=min(b.y1 for b in boxes),
        x2=max(b.x2 for b in boxes),
        y2=max(b.y2 for b in boxes),
    )


def _boxes_intersect(a: BoundingBox, b: BoundingBox, margin_ratio: float = 0.0) -> bool:
    """判断两个边界框在允许一定外扩余量下是否相交。"""
    pad_x = a.width * margin_ratio
    pad_y = a.height * margin_ratio
    ax1, ay1, ax2, ay2 = a.x1 - pad_x, a.y1 - pad_y, a.x2 + pad_x, a.y2 + pad_y
    return not (ax2 < b.x1 or b.x2 < ax1 or ay2 < b.y1 or b.y2 < ay1)


def extract_motion_hotspot_box(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    *,
    eval_width: int = 320,
    diff_threshold: int = 24,
    min_area_ratio: float = 0.0015,
) -> BoundingBox | None:
    """计算相邻两帧在去除全局相机平移与光暗渐变后的显著运动差分热区外接框。

    Args:
        prev_rgb: 上一帧 RGB 图像（原图分辨率）。
        curr_rgb: 当前帧 RGB 图像（原图分辨率）。
        eval_width: 低清计算宽度（默认 320px）。
        diff_threshold: 像素差分二值化阈值（0~255）。
        min_area_ratio: 过滤细碎噪点的最小轮廓面积占比。

    Returns:
        BoundingBox | None: 映射回原图像素坐标的运动热区外接框；无显著局部运动时返回 None。
    """
    src_h, src_w = curr_rgb.shape[:2]
    prev_g = to_eval_gray(prev_rgb, eval_width=eval_width)
    curr_g = to_eval_gray(curr_rgb, eval_width=eval_width)
    if prev_g.shape != curr_g.shape:
        prev_g = cv2.resize(
            prev_g, (curr_g.shape[1], curr_g.shape[0]), interpolation=cv2.INTER_AREA
        )

    eval_h, eval_w = curr_g.shape

    # 1. 相位相关估算全局相机平移并对齐，避免镜头摇移把静止背景误当成运动热区
    valid_mask = np.full((eval_h, eval_w), 255, dtype=np.uint8)
    try:
        (shift_x, shift_y), response = cv2.phaseCorrelate(
            prev_g.astype(np.float32), curr_g.astype(np.float32)
        )
    except cv2.error:
        shift_x, shift_y, response = 0.0, 0.0, 0.0

    aligned_prev = prev_g
    if response >= 0.25 and 1.0 <= (shift_x * shift_x + shift_y * shift_y) ** 0.5 <= min(eval_w, eval_h) * 0.25:
        matrix = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
        aligned_prev = cv2.warpAffine(
            prev_g, matrix, (eval_w, eval_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        valid_mask = cv2.warpAffine(
            valid_mask, matrix, (eval_w, eval_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

    # 2. 对齐全局亮暗/对比度，避免淡入淡出产生整图假热区
    ref_f, curr_f = _align_luma_contrast(aligned_prev, curr_g)
    diff = np.abs(ref_f - curr_f).astype(np.uint8)
    diff = cv2.bitwise_and(diff, diff, mask=valid_mask)

    _, binary = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
    cleaned = cv2.dilate(cleaned, kernel_dilate, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_pixels = max(6.0, float(eval_w * eval_h) * min_area_ratio)

    xs1: list[float] = []
    ys1: list[float] = []
    xs2: list[float] = []
    ys2: list[float] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_pixels:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        xs1.append(float(x))
        ys1.append(float(y))
        xs2.append(float(x + w))
        ys2.append(float(y + h))

    if not xs1:
        return None

    scale_x = src_w / float(eval_w)
    scale_y = src_h / float(eval_h)
    return BoundingBox(
        x1=max(0.0, min(xs1) * scale_x),
        y1=max(0.0, min(ys1) * scale_y),
        x2=min(float(src_w), max(xs2) * scale_x),
        y2=min(float(src_h), max(ys2) * scale_y),
    )


_HUMAN_ENTITY_KINDS: frozenset[str] = frozenset({"face_head", "face", "head", "person"})
_ANIMAL_ENTITY_KINDS: frozenset[str] = frozenset({"animal"})


def compute_motion_envelope(
    frames_rgb: Sequence[np.ndarray],
    *,
    frame_detections: Sequence[Sequence[SubjectDetection]] | None = None,
    target_strategy: CropTargetStrategy = CropTargetStrategy.PRIMARY,
    target_index: int = 1,
    auto_merge_interactive: bool = True,
) -> MotionEnvelope:
    """计算整段动图全时段的第 1 层最大运动包络框 ``MotionEnvelope``。

    结合主体检测轨迹并集与去全局平移运动热区并集，确保人物挥手/甩头/跳跃等
    大幅肢体动作完整落入包络框内；若片段内同时检测到人物与动物（人宠互动场景），
    在 ``auto_merge_interactive=True`` 下自动升级为联合包络框，不把同一互动场景拆裂。
    """
    if not frames_rgb:
        raise ConfigError("compute_motion_envelope 至少需要 1 帧图像")

    src_h, src_w = frames_rgb[0].shape[:2]
    full_frame_box = BoundingBox(0.0, 0.0, float(src_w), float(src_h))

    # 1. 收集全时段选定主体的边界框并集
    subject_boxes: list[BoundingBox] = []
    if frame_detections:
        grouped_per_frame = [group_subject_entities(dets) for dets in frame_detections]
        all_kinds = {entity.primary_kind for entities in grouped_per_frame for entity in entities}
        is_human_animal_interaction = (
            auto_merge_interactive
            and target_strategy is CropTargetStrategy.PRIMARY
            and bool(all_kinds & _HUMAN_ENTITY_KINDS)
            and bool(all_kinds & _ANIMAL_ENTITY_KINDS)
        )

        for entities in grouped_per_frame:
            if not entities:
                continue
            if (
                target_strategy is CropTargetStrategy.UNION
                or target_strategy is CropTargetStrategy.EACH
                or is_human_animal_interaction
            ):
                subject_boxes.append(_union_boxes([e.bbox for e in entities]))
            elif target_strategy is CropTargetStrategy.INDEX and 1 <= target_index <= len(entities):
                subject_boxes.append(entities[target_index - 1].bbox)
            else:
                # PRIMARY：选择置信度+正脸+面积最优主体
                best = max(
                    entities,
                    key=lambda e: (10.0 if e.has_front_face else 0.0)
                    + (e.bbox.area / max(1.0, float(src_w * src_h))) * 20.0
                    + e.confidence,
                )
                subject_boxes.append(best.bbox)

    subject_union: BoundingBox | None = _union_boxes(subject_boxes) if subject_boxes else None

    # 2. 收集相邻帧与跨步基准帧（首帧）去全局平移后的运动差分热区并集，
    # 同时覆盖快速挥动与慢速平滑抬手/转头轨迹
    hotspot_boxes: list[BoundingBox] = []
    anchor_frame = frames_rgb[0]
    for idx in range(1, len(frames_rgb)):
        candidates = [extract_motion_hotspot_box(frames_rgb[idx - 1], frames_rgb[idx])]
        if idx >= 2:
            candidates.append(extract_motion_hotspot_box(anchor_frame, frames_rgb[idx]))
        for hot in candidates:
            if hot is None:
                continue
            # 若已有主体框，仅合并与主体合理关联的肢体/周边运动，避免无关角落杂波把框拉满整屏
            if subject_union is not None:
                if not _boxes_intersect(subject_union, hot, margin_ratio=1.2):
                    continue
            hotspot_boxes.append(hot)

    hotspot_union: BoundingBox | None = _union_boxes(hotspot_boxes) if hotspot_boxes else None

    # 3. 合成最终 MotionEnvelope
    if subject_union is not None and hotspot_union is not None:
        envelope_box = _union_boxes([subject_union, hotspot_union])
    elif subject_union is not None:
        envelope_box = subject_union
    elif hotspot_union is not None:
        envelope_box = hotspot_union
    else:
        envelope_box = full_frame_box

    return MotionEnvelope(
        bbox=envelope_box,
        subject_box=subject_union,
        motion_hotspot_box=hotspot_union,
        sample_frame_count=len(frames_rgb),
    )


def _even_size(val: int, min_val: int = 16) -> int:
    """对齐到不小于 min_val 的偶数像素尺寸，提升 FFmpeg 编解码兼容性。"""
    clamped = max(min_val, val)
    return clamped if clamped % 2 == 0 else clamped - 1


def plan_dynamic_gif_crop(
    envelope: MotionEnvelope,
    image_width: int,
    image_height: int,
    *,
    export_profile: MediaExportProfile | None = None,
    aspect_ratio: str | float | None = None,
    padding_ratio: float | None = None,
    crop_mode: GifCropMode | None = None,
) -> DynamicCropPlan:
    """严格按三层架构规划 GIF 动态裁剪方案：``MotionEnvelope -> CropRegion -> OutputCanvas``。"""
    profile = export_profile if export_profile is not None else MediaExportProfile()
    effective_mode = crop_mode if crop_mode is not None else profile.gif_crop_mode
    effective_padding = (
        padding_ratio if padding_ratio is not None else profile.crop_padding_ratio
    )
    max_w = profile.gif_max_width
    max_h = profile.gif_max_height

    if effective_mode is GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO:
        # 运动完整优先（默认）：留空时纯柔性比例；用户显式指定高宽比时优先扩展真实原图凑近目标比例，
        # 绝不裁掉动作肢体、绝不强加假补边（撞满原图边界时允许柔性偏离）
        preferred_ratio = (
            parse_aspect_ratio(aspect_ratio) if aspect_ratio is not None else None
        )
        crop_region = compute_crop_region(
            envelope.bbox,
            image_width,
            image_height,
            padding_ratio=effective_padding,
            aspect_ratio=preferred_ratio,
            allow_overflow_padding=False,
            target_label="motion_priority",
        )
        scale = min(1.0, max_w / crop_region.width, max_h / crop_region.height)
        out_w = _even_size(int(round(crop_region.width * scale)))
        out_h = _even_size(int(round(crop_region.height * scale)))
    else:
        # 严格比例 + 补边模式：优先扩展真实原图凑足目标高宽比，撞满原图边长时允许补边
        target_ratio = (
            parse_aspect_ratio(aspect_ratio)
            if aspect_ratio is not None
            else (max_w / max_h)
        )
        crop_region = compute_crop_region(
            envelope.bbox,
            image_width,
            image_height,
            padding_ratio=effective_padding,
            aspect_ratio=target_ratio,
            allow_overflow_padding=True,
            target_label="strict_ratio",
        )
        if (max_w / max_h) >= target_ratio:
            canvas_h = min(max_h, crop_region.height)
            canvas_w = int(round(canvas_h * target_ratio))
        else:
            canvas_w = min(max_w, crop_region.width)
            canvas_h = int(round(canvas_w / target_ratio))
        out_w = _even_size(min(max_w, canvas_w))
        out_h = _even_size(min(max_h, canvas_h))

    output_canvas = OutputCanvas(
        width=out_w,
        height=out_h,
        mode=effective_mode,
        padding_fill_mode=profile.padding_fill_mode,
    )
    return DynamicCropPlan(
        motion_envelope=envelope,
        crop_region=crop_region,
        output_canvas=output_canvas,
    )


def render_dynamic_crop_frame(
    frame_rgb: np.ndarray,
    plan: DynamicCropPlan,
) -> np.ndarray:
    """将单帧原图按 ``DynamicCropPlan`` 裁剪并高质量缩放到 ``OutputCanvas`` 尺寸。"""
    cropped = apply_crop(
        frame_rgb,
        plan.crop_region,
        padding_fill_mode=plan.output_canvas.padding_fill_mode,
    )
    target_w = plan.output_canvas.width
    target_h = plan.output_canvas.height
    if cropped.shape[1] == target_w and cropped.shape[0] == target_h:
        return cropped

    interp = (
        cv2.INTER_AREA
        if (target_w < cropped.shape[1] or target_h < cropped.shape[0])
        else cv2.INTER_LANCZOS4
    )
    return np.ascontiguousarray(cv2.resize(cropped, (target_w, target_h), interpolation=interp))
