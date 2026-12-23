"""静态智能居中留白裁剪与多人策略的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from anime_meme.core.config import PaddingFillMode
from anime_meme.core.cropping import (
    CropTargetStrategy,
    StaticCropConfig,
    apply_crop,
    compute_crop_region,
    group_subject_entities,
    parse_aspect_ratio,
    plan_static_crops,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.subject.models import BoundingBox, SubjectDetection


def test_parse_aspect_ratio_valid_and_invalid() -> None:
    """验证常见比例字符串与小数解析，非法输入抛 ConfigError。"""
    assert parse_aspect_ratio("1:1") == pytest.approx(1.0)
    assert parse_aspect_ratio("4:3") == pytest.approx(4.0 / 3.0)
    assert parse_aspect_ratio("3:4") == pytest.approx(0.75)
    assert parse_aspect_ratio("16：9") == pytest.approx(16.0 / 9.0)
    assert parse_aspect_ratio("1.5") == pytest.approx(1.5)

    for bad in ("", "0:1", "-4:3", "1:2:3", "abc", True, 0.01):
        with pytest.raises(ConfigError):
            parse_aspect_ratio(bad)  # type: ignore[arg-type]


def test_group_subject_entities_merges_face_head_and_orders_left_to_right() -> None:
    """同框 2 人共 4 个检测框应合并为 2 个独立实体，且严格按从左到右排成 1/2 号。"""
    dets = [
        # 右侧大主角（同时有 head 和 face）
        SubjectDetection(
            kind="head", confidence=0.95, bbox=BoundingBox(1180, 180, 1520, 560)
        ),
        SubjectDetection(
            kind="face", confidence=0.93, bbox=BoundingBox(1240, 260, 1460, 480)
        ),
        # 左侧次要人物（仅有 head）
        SubjectDetection(
            kind="head", confidence=0.88, bbox=BoundingBox(200, 260, 420, 500)
        ),
    ]

    entities = group_subject_entities(dets)
    assert len(entities) == 2
    assert entities[0].entity_index == 1
    assert entities[0].has_front_face is False
    assert entities[0].bbox.center_x < entities[1].bbox.center_x

    assert entities[1].entity_index == 2
    assert entities[1].has_front_face is True
    assert entities[1].primary_kind == "face_head"


def test_compute_crop_region_aspect_ratio_padding_and_edge_shift() -> None:
    """验证按原图背景留白扩展、指定高宽比不变形，以及人物靠边时自动顺移保证 100% 真原图。"""
    # 人物贴近最左上方，期望 1:1 正方形 + 0.4 原图背景留白
    edge_box = BoundingBox(x1=20.0, y1=10.0, x2=220.0, y2=210.0)
    region = compute_crop_region(
        edge_box,
        image_width=1920,
        image_height=1080,
        padding_ratio=0.40,
        aspect_ratio="1:1",
        allow_overflow_padding=False,
    )

    # 100% 落在真实原图内，绝不越界
    assert region.used_overflow_padding is False
    assert region.x1 == 0 and region.y1 == 0
    assert region.x2 <= 1920 and region.y2 <= 1080
    assert region.width == region.height
    # 应完整包住原人物框
    assert region.x1 <= edge_box.x1 and region.x2 >= edge_box.x2
    assert region.y1 <= edge_box.y1 and region.y2 >= edge_box.y2

    # 测试 4:3 与 3:4 比例精确且保持在原图内
    center_box = BoundingBox(x1=800.0, y1=340.0, x2=1100.0, y2=640.0)
    r43 = compute_crop_region(
        center_box, 1920, 1080, padding_ratio=0.35, aspect_ratio="4:3"
    )
    assert r43.aspect_ratio == pytest.approx(4.0 / 3.0, abs=0.02)
    assert r43.used_overflow_padding is False

    r34 = compute_crop_region(
        center_box, 1920, 1080, padding_ratio=0.35, aspect_ratio="3:4"
    )
    assert r34.aspect_ratio == pytest.approx(0.75, abs=0.02)
    assert r34.used_overflow_padding is False


def test_multi_person_strategies_primary_union_index_and_each() -> None:
    """验证 4 种多人策略：单人主角、全体合框、指定序号/角色、逐人拆单。"""
    # 左侧小路人（仅 head）+ 右侧近景大正脸主角
    dets = [
        SubjectDetection(
            kind="head",
            confidence=0.85,
            bbox=BoundingBox(160, 300, 340, 480),
            character_id="char_side",
        ),
        SubjectDetection(
            kind="face",
            confidence=0.95,
            bbox=BoundingBox(1150, 220, 1470, 540),
            character_id="char_main",
        ),
    ]

    # 1. PRIMARY：应自动选中右侧清晰正脸大主角（2 号实体）
    primary_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            aspect_ratio="1:1",
            padding_ratio=0.30,
            target_strategy=CropTargetStrategy.PRIMARY,
        ),
    )
    assert len(primary_regions) == 1
    assert primary_regions[0].target_label == "primary_p2"
    assert primary_regions[0].x1 <= 1150 and primary_regions[0].x2 >= 1470

    # 2. UNION：全体合框应同时包住左侧与右侧两位人物
    union_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            padding_ratio=0.10,
            target_strategy=CropTargetStrategy.UNION,
        ),
    )
    assert len(union_regions) == 1
    assert union_regions[0].target_label == "union"
    assert union_regions[0].x1 <= 160 and union_regions[0].x2 >= 1470

    # 3. INDEX：指定从左数第 1 人（左侧人物），以及按预留 character_id 精确选择
    idx1_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            aspect_ratio="1:1",
            target_strategy=CropTargetStrategy.INDEX,
            target_index=1,
        ),
    )
    assert len(idx1_regions) == 1
    assert idx1_regions[0].target_label == "index_p1"
    assert idx1_regions[0].x1 <= 160 and idx1_regions[0].x2 >= 340

    # INDEX 人数不足：默认回退主角，strict_target=True 时跳过
    fallback_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            target_strategy=CropTargetStrategy.INDEX,
            target_index=3,
            strict_target=False,
        ),
    )
    assert len(fallback_regions) == 1
    assert fallback_regions[0].target_label == "fallback_primary_p2"

    strict_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            target_strategy=CropTargetStrategy.INDEX,
            target_index=3,
            strict_target=True,
        ),
    )
    assert strict_regions == []

    char_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            target_strategy=CropTargetStrategy.INDEX,
            target_character_id="char_side",
        ),
    )
    assert len(char_regions) == 1
    assert char_regions[0].target_label == "char_char_side"

    # 4. EACH：每人各裁 1 张，共返回 2 个独立裁剪框
    each_regions = plan_static_crops(
        1920,
        1080,
        dets,
        config=StaticCropConfig(
            aspect_ratio="1:1",
            target_strategy=CropTargetStrategy.EACH,
        ),
    )
    assert len(each_regions) == 2
    assert [r.target_label for r in each_regions] == ["person_1", "person_2"]


def test_apply_crop_real_and_overflow_padding_modes() -> None:
    """验证正常真原图切片零变形，以及显式允许越界补边时的模糊/纯色/透明输出。"""
    img = np.full((360, 640, 3), (40, 120, 220), dtype=np.uint8)
    img[100:260, 220:420] = (240, 200, 180)

    # 1. 常规真原图切片
    normal_region = compute_crop_region(
        BoundingBox(220, 100, 420, 260),
        640,
        360,
        padding_ratio=0.25,
        aspect_ratio="1:1",
    )
    cropped = apply_crop(img, normal_region)
    assert cropped.shape == (normal_region.height, normal_region.width, 3)
    assert cropped.shape[0] == cropped.shape[1]

    # 2. 极端超大留白 + allow_overflow_padding=True 触发补边
    overflow_region = compute_crop_region(
        BoundingBox(220, 60, 420, 300),
        640,
        360,
        padding_ratio=0.80,
        aspect_ratio="1:1",
        allow_overflow_padding=True,
    )
    assert overflow_region.used_overflow_padding is True

    blur_out = apply_crop(img, overflow_region, padding_fill_mode=PaddingFillMode.BLUR)
    assert blur_out.shape == (overflow_region.height, overflow_region.width, 3)

    solid_out = apply_crop(img, overflow_region, padding_fill_mode=PaddingFillMode.SOLID)
    assert solid_out.shape == (overflow_region.height, overflow_region.width, 3)

    trans_out = apply_crop(img, overflow_region, padding_fill_mode=PaddingFillMode.TRANSPARENT)
    assert trans_out.shape == (overflow_region.height, overflow_region.width, 4)
    assert trans_out[0, 0, 3] == 0  # 越界区透明
    assert trans_out[overflow_region.height // 2, overflow_region.width // 2, 3] == 255  # 原图区不透明
