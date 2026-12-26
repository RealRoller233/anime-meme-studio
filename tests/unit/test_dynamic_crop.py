"""GIF 三层动态裁剪（MotionEnvelope -> CropRegion -> OutputCanvas）单元测试。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from anime_meme.core.config import GifCropMode, MediaExportProfile, PaddingFillMode
from anime_meme.core.cropping import (
    compute_motion_envelope,
    extract_motion_hotspot_box,
    plan_dynamic_gif_crop,
    render_dynamic_crop_frame,
)
from anime_meme.core.subject.models import BoundingBox, SubjectDetection


def _make_waving_character_sequence(
    width: int = 640, height: int = 360, count: int = 8
) -> tuple[list[np.ndarray], list[list[SubjectDetection]]]:
    """合成一段人物头部居中且右手大幅向右上方挥动的帧序列。"""
    frames: list[np.ndarray] = []
    detections: list[list[SubjectDetection]] = []

    for idx in range(count):
        img = np.full((height, width, 3), (220, 230, 240), dtype=np.uint8)
        # 人物头部固定在中心偏左 (220..340, 100..220)
        cv2.circle(img, (280, 160), 55, (250, 224, 210), thickness=-1)
        cv2.circle(img, (280, 160), 55, (25, 25, 30), thickness=3)
        # 挥动的手臂向右外扩至 x=470（明显超出头部框范围！）
        arm_x = 340 + idx * 18
        arm_y = 190 - idx * 10
        cv2.line(img, (320, 200), (arm_x, arm_y), (40, 80, 210), thickness=16)
        cv2.circle(img, (arm_x, arm_y), 14, (250, 215, 195), thickness=-1)

        frames.append(img)
        detections.append(
            [
                SubjectDetection(
                    kind="head",
                    confidence=0.94,
                    bbox=BoundingBox(225.0, 105.0, 335.0, 215.0),
                )
            ]
        )

    return frames, detections


def test_motion_envelope_covers_both_head_and_waving_arm() -> None:
    """验证第 1 层 MotionEnvelope 能同时包住人头与挥出头框外的手臂动作轨迹。"""
    frames, detections = _make_waving_character_sequence()

    hotspot = extract_motion_hotspot_box(frames[0], frames[-1])
    assert hotspot is not None
    assert hotspot.x2 > 420.0

    envelope = compute_motion_envelope(frames, frame_detections=detections)
    assert envelope.subject_box is not None
    assert envelope.motion_hotspot_box is not None
    # 最终包络框必须既包住左侧头部，又完整包住右侧挥出的手臂末端
    assert envelope.bbox.x1 <= 230.0
    assert envelope.bbox.x2 >= 420.0
    assert envelope.bbox.y1 <= 110.0


def test_dynamic_crop_flexible_ratio_vs_strict_ratio_with_padding() -> None:
    """验证三层动态裁剪的两种 OutputCanvas 模式：运动完整优先 vs 严格比例+补边。"""
    frames, detections = _make_waving_character_sequence(640, 360)
    envelope = compute_motion_envelope(frames, frame_detections=detections)

    # 模式 1（默认）：motion_priority_flexible_ratio，允许偏离 1:1 比例，完整保动作不补边
    flex_profile = MediaExportProfile(
        gif_crop_mode=GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO,
        crop_padding_ratio=0.12,
        gif_max_width=320,
        gif_max_height=320,
    )
    flex_plan = plan_dynamic_gif_crop(envelope, 640, 360, export_profile=flex_profile)
    assert flex_plan.crop_region.used_overflow_padding is False
    assert flex_plan.output_canvas.width <= 320
    assert flex_plan.output_canvas.height <= 320
    # 宽动作画布宽度应大于高度（保持动作原始宽高比）
    assert flex_plan.output_canvas.width > flex_plan.output_canvas.height

    rendered_flex = render_dynamic_crop_frame(frames[0], flex_plan)
    assert rendered_flex.shape == (
        flex_plan.output_canvas.height,
        flex_plan.output_canvas.width,
        3,
    )

    # 模式 2：strict_ratio_with_padding，严格 1:1 正方形输出
    strict_profile = MediaExportProfile(
        gif_crop_mode=GifCropMode.STRICT_RATIO_WITH_PADDING,
        crop_padding_ratio=0.15,
        padding_fill_mode=PaddingFillMode.BLUR,
        gif_max_width=300,
        gif_max_height=300,
    )
    strict_plan = plan_dynamic_gif_crop(
        envelope,
        640,
        360,
        export_profile=strict_profile,
        aspect_ratio="1:1",
    )
    assert strict_plan.output_canvas.width == strict_plan.output_canvas.height
    assert strict_plan.output_canvas.width <= 300

    rendered_strict = render_dynamic_crop_frame(frames[0], strict_plan)
    assert rendered_strict.shape == (
        strict_plan.output_canvas.height,
        strict_plan.output_canvas.width,
        3,
    )


def test_extract_motion_hotspot_ignores_pure_fade() -> None:
    """纯全局淡出暗化不应产生整图虚假运动热区。"""
    img = np.full((180, 320, 3), (200, 210, 220), dtype=np.uint8)
    cv2.circle(img, (160, 90), 40, (40, 50, 90), thickness=-1)
    faded = np.clip(img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)

    hot = extract_motion_hotspot_box(img, faded)
    assert hot is None


def test_motion_envelope_auto_merges_human_and_animal_interaction() -> None:
    """同一镜头内同时检测到人物与动物时，PRIMARY 默认自动合框保护互动场景。"""
    base = np.full((360, 640, 3), (225, 232, 240), dtype=np.uint8)
    frames = [base.copy(), base.copy(), base.copy()]
    detections = [
        [
            SubjectDetection(
                kind="head",
                confidence=0.95,
                bbox=BoundingBox(90.0, 100.0, 200.0, 210.0),
            ),
            SubjectDetection(
                kind="animal",
                confidence=0.88,
                bbox=BoundingBox(420.0, 180.0, 530.0, 280.0),
            ),
        ]
        for _ in frames
    ]

    envelope = compute_motion_envelope(frames, frame_detections=detections)
    assert envelope.subject_box is not None
    # 必须同时把左侧人物与右侧动物完整包在同一个包络框中
    assert envelope.subject_box.x1 <= 95.0
    assert envelope.subject_box.x2 >= 525.0
    assert envelope.bbox.x1 <= 95.0
    assert envelope.bbox.x2 >= 525.0


def test_flexible_gif_mode_respects_explicit_aspect_ratio_without_clipping_motion() -> None:
    """运动完整优先模式下若显式设定高宽比，应优先扩展真实原图凑近目标比例且不裁肢体、不补假边。"""
    base = np.full((360, 640, 3), (220, 230, 240), dtype=np.uint8)
    frames = [base.copy(), base.copy()]
    detections = [
        [
            SubjectDetection(
                kind="head",
                confidence=0.95,
                bbox=BoundingBox(250.0, 120.0, 390.0, 220.0),
            )
        ]
        for _ in frames
    ]
    envelope = compute_motion_envelope(frames, frame_detections=detections)
    plan = plan_dynamic_gif_crop(
        envelope,
        640,
        360,
        export_profile=MediaExportProfile(
            gif_crop_mode=GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO,
            crop_padding_ratio=0.15,
            gif_max_width=400,
            gif_max_height=400,
        ),
        aspect_ratio="1:1",
    )
    assert plan.crop_region.used_overflow_padding is False
    assert 0 <= plan.crop_region.x1 < plan.crop_region.x2 <= 640
    assert 0 <= plan.crop_region.y1 < plan.crop_region.y2 <= 360
    assert abs(plan.output_canvas.width - plan.output_canvas.height) <= 2
    assert plan.crop_region.x1 <= envelope.bbox.x1 and plan.crop_region.x2 >= envelope.bbox.x2
    assert plan.crop_region.y1 <= envelope.bbox.y1 and plan.crop_region.y2 >= envelope.bbox.y2
