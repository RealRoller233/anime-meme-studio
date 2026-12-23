"""智能居中原图留白与自定义高宽比裁剪的核心几何引擎。

本模块负责：
1. 人物/动物检测框实体聚合（合并同一人物的 face + head，从左到右编号）；
2. 多人策略路由（单人视觉主角 / 全体合框 / 指定特定人物 / 逐人分别裁剪）；
3. 真实原图背景留白扩展、自定义高宽比“只扩不压”计算与撞边顺移保护；
4. 真实原图零变形切片及可选越界补边（模糊 / 纯色 / 透明）。

本模块几何原语同样可供 Phase 3C GIF 三层动态裁剪直接复用。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from anime_meme.core.config import PaddingFillMode
from anime_meme.core.cropping.models import (
    CropRegion,
    CropTargetStrategy,
    StaticCropConfig,
    SubjectEntity,
    parse_aspect_ratio,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.subject.models import BoundingBox, SubjectDetection


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """计算两个边界框的交并比 IoU（0.0 ~ 1.0）。"""
    xx1 = max(a.x1, b.x1)
    yy1 = max(a.y1, b.y1)
    xx2 = min(a.x2, b.x2)
    yy2 = min(a.y2, b.y2)
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    union = a.area + b.area - inter
    return (inter / union) if union > 0.0 else 0.0


def _union_boxes(boxes: Sequence[BoundingBox]) -> BoundingBox:
    """求多个边界框的外接并集框。"""
    return BoundingBox(
        x1=min(b.x1 for b in boxes),
        y1=min(b.y1 for b in boxes),
        x2=max(b.x2 for b in boxes),
        y2=max(b.y2 for b in boxes),
    )


def _point_inside_box(px: float, py: float, box: BoundingBox) -> bool:
    """判断点 (px, py) 是否落在矩形框内。"""
    return box.x1 <= px <= box.x2 and box.y1 <= py <= box.y2


def group_subject_entities(
    detections: Sequence[SubjectDetection],
) -> list[SubjectEntity]:
    """将重叠的 ``face`` 与 ``head`` 框合并为独立主体实体，并按从左到右编号。

    Args:
        detections: 当前帧检出的所有主体目标框（``face`` / ``head`` / ``animal`` 等）。

    Returns:
        list[SubjectEntity]: 按 ``center_x`` 从左到右排序并赋予 1-based ``entity_index`` 的实体列表。
    """
    faces = [det for det in detections if det.kind == "face"]
    heads = [det for det in detections if det.kind == "head"]
    others = [det for det in detections if det.kind not in ("face", "head")]

    matched_head_indices: set[int] = set()
    raw_entities: list[tuple[BoundingBox, bool, float, str, str | None]] = []

    for face in faces:
        best_head_idx: int | None = None
        best_score = -1.0
        for idx, head in enumerate(heads):
            if idx in matched_head_indices:
                continue
            iou = _box_iou(face.bbox, head.bbox)
            center_in = _point_inside_box(
                face.bbox.center_x, face.bbox.center_y, head.bbox
            )
            if center_in or iou >= 0.15:
                pair_score = (1.0 if center_in else 0.0) + iou
                if pair_score > best_score:
                    best_score = pair_score
                    best_head_idx = idx

        if best_head_idx is not None:
            matched_head_indices.add(best_head_idx)
            paired_head = heads[best_head_idx]
            merged_box = _union_boxes([face.bbox, paired_head.bbox])
            char_id = face.character_id or paired_head.character_id
            raw_entities.append(
                (
                    merged_box,
                    True,
                    max(face.confidence, paired_head.confidence),
                    "face_head",
                    char_id,
                )
            )
        else:
            raw_entities.append(
                (face.bbox, True, face.confidence, "face", face.character_id)
            )

    for idx, head in enumerate(heads):
        if idx in matched_head_indices:
            continue
        raw_entities.append(
            (head.bbox, False, head.confidence, "head", head.character_id)
        )

    for other in others:
        raw_entities.append(
            (other.bbox, False, other.confidence, other.kind, other.character_id)
        )

    # 按从左到右（center_x 升序，次键 y 升序）排序，使 1/2/3 号人物直觉清晰
    raw_entities.sort(key=lambda item: (item[0].center_x, item[0].center_y))

    return [
        SubjectEntity(
            entity_index=idx + 1,
            bbox=box,
            has_front_face=has_face,
            confidence=conf,
            primary_kind=kind,
            character_id=char_id,
        )
        for idx, (box, has_face, conf, kind, char_id) in enumerate(raw_entities)
    ]


def _score_primary_entity(
    entity: SubjectEntity,
    image_width: int,
    image_height: int,
) -> float:
    """为单帧视觉主角选择计算综合得分。

    优先级：清晰正脸（最高权） > 画面占比（近景大头） > 靠近画面中心 + 置信度。
    """
    front_face_bonus = 10.0 if entity.has_front_face else 0.0
    area_ratio = entity.bbox.area / max(1.0, float(image_width * image_height))
    dx = (entity.bbox.center_x - image_width * 0.5) / max(1.0, float(image_width))
    dy = (entity.bbox.center_y - image_height * 0.5) / max(1.0, float(image_height))
    center_bonus = max(0.0, 1.0 - math.hypot(dx, dy))
    return front_face_bonus + area_ratio * 20.0 + center_bonus * 0.8 + entity.confidence * 0.5


def compute_crop_region(
    anchor_box: BoundingBox | None,
    image_width: int,
    image_height: int,
    *,
    padding_ratio: float = 0.35,
    aspect_ratio: str | float | None = None,
    allow_overflow_padding: bool = False,
    face_only_protect: bool = False,
    target_label: str = "primary",
) -> CropRegion:
    """根据主体锚点框、原图留白比例和目标高宽比，计算无变形的整数裁剪区域。

    计算流程：
    1. 若仅有 face 框（无 head 框），先向上多预留 15% 保头顶发丝、向下预留 10% 保下巴；
    2. 按 ``padding_ratio`` 向四周等比例外扩真实原图背景作为留白边框；
    3. 若指定 ``aspect_ratio``，采用“只扩不压”原则补足较短边，绝不拉伸或裁脸；
    4. 撞到原图边缘时自动向原图内侧顺移，保证默认 100% 切自真实原图（零假灰边）。
    """
    if image_width < 1 or image_height < 1:
        raise ConfigError(f"原图尺寸无效: {image_width}x{image_height}")

    target_ratio = (
        parse_aspect_ratio(aspect_ratio) if aspect_ratio is not None else None
    )

    # 无主体框（例如风景或零 AI 居中按比例裁剪）
    if anchor_box is None:
        if target_ratio is None:
            return CropRegion(
                x1=0,
                y1=0,
                x2=image_width,
                y2=image_height,
                image_width=image_width,
                image_height=image_height,
                used_overflow_padding=False,
                target_label=target_label,
            )
        img_ratio = image_width / image_height
        if img_ratio > target_ratio:
            crop_h = image_height
            crop_w = max(1, min(image_width, int(round(crop_h * target_ratio))))
        else:
            crop_w = image_width
            crop_h = max(1, min(image_height, int(round(crop_w / target_ratio))))
        x1 = (image_width - crop_w) // 2
        y1 = (image_height - crop_h) // 2
        return CropRegion(
            x1=x1,
            y1=y1,
            x2=x1 + crop_w,
            y2=y1 + crop_h,
            image_width=image_width,
            image_height=image_height,
            used_overflow_padding=False,
            target_label=target_label,
        )

    # 1. 保护仅脸部框的头顶呆毛与下巴
    ax1, ay1, ax2, ay2 = anchor_box.x1, anchor_box.y1, anchor_box.x2, anchor_box.y2
    if face_only_protect:
        fh = max(1.0, ay2 - ay1)
        ay1 -= fh * 0.15
        ay2 += fh * 0.10

    bw = max(1.0, ax2 - ax1)
    bh = max(1.0, ay2 - ay1)
    cx = (ax1 + ax2) * 0.5
    cy = (ay1 + ay2) * 0.5

    # 2. 按用户设定的原图背景留白比例四周外扩
    crop_w_f = bw * (1.0 + 2.0 * padding_ratio)
    crop_h_f = bh * (1.0 + 2.0 * padding_ratio)

    # 3. 按目标高宽比“只扩不压”扩展较短边
    if target_ratio is not None:
        cur_ratio = crop_w_f / max(1e-6, crop_h_f)
        if cur_ratio < target_ratio:
            crop_w_f = crop_h_f * target_ratio
        elif cur_ratio > target_ratio:
            crop_h_f = crop_w_f / target_ratio

    # 4. 边界保护与撞边自动顺移
    used_overflow = False
    if not allow_overflow_padding:
        if crop_w_f > image_width or crop_h_f > image_height:
            if target_ratio is not None:
                shrink = min(image_width / crop_w_f, image_height / crop_h_f)
                crop_w_f *= shrink
                crop_h_f *= shrink
            else:
                crop_w_f = min(crop_w_f, float(image_width))
                crop_h_f = min(crop_h_f, float(image_height))

        crop_w = max(1, min(image_width, int(round(crop_w_f))))
        crop_h = max(1, min(image_height, int(round(crop_h_f))))

        x1 = int(round(cx - crop_w * 0.5))
        y1 = int(round(cy - crop_h * 0.5))
        # 撞边顺移，确保 100% 落在真实原图内
        x1 = max(0, min(x1, image_width - crop_w))
        y1 = max(0, min(y1, image_height - crop_h))
        return CropRegion(
            x1=x1,
            y1=y1,
            x2=x1 + crop_w,
            y2=y1 + crop_h,
            image_width=image_width,
            image_height=image_height,
            used_overflow_padding=False,
            target_label=target_label,
        )

    # 允许越界补边模式：未超原图边长时仍优先内移减少不必要补边，仅真实超出时补边
    crop_w = max(1, int(round(crop_w_f)))
    crop_h = max(1, int(round(crop_h_f)))

    if crop_w <= image_width:
        x1 = max(0, min(int(round(cx - crop_w * 0.5)), image_width - crop_w))
    else:
        x1 = int(round(cx - crop_w * 0.5))
        used_overflow = True

    if crop_h <= image_height:
        y1 = max(0, min(int(round(cy - crop_h * 0.5)), image_height - crop_h))
    else:
        y1 = int(round(cy - crop_h * 0.5))
        used_overflow = True

    x2 = x1 + crop_w
    y2 = y1 + crop_h
    if x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
        used_overflow = True

    return CropRegion(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        image_width=image_width,
        image_height=image_height,
        used_overflow_padding=used_overflow,
        target_label=target_label,
    )


def plan_static_crops(
    image_width: int,
    image_height: int,
    detections: Sequence[SubjectDetection],
    *,
    config: StaticCropConfig,
) -> list[CropRegion]:
    """根据当前帧检测框与多人裁剪策略，规划要导出的一个或多个 ``CropRegion``。

    - ``PRIMARY``：返回 1 个主角裁剪框；
    - ``UNION``：返回 1 个包含画面全部检出主体的合框；
    - ``INDEX``：按角色 ID 或从左到右 1-based 序号返回 1 个特定人物框（人数不足时按 ``strict_target`` 决定跳过或回退主角）；
    - ``EACH``：为画面内每个人物/动物实体各返回 1 个独立裁剪框。
    """
    entities = group_subject_entities(detections)

    if not entities:
        if config.target_strategy is CropTargetStrategy.INDEX and config.strict_target:
            return []
        fallback_label = "center_fallback" if config.aspect_ratio else "full_frame"
        return [
            compute_crop_region(
                None,
                image_width,
                image_height,
                padding_ratio=config.padding_ratio,
                aspect_ratio=config.aspect_ratio,
                allow_overflow_padding=config.allow_overflow_padding,
                target_label=fallback_label,
            )
        ]

    def _pick_primary() -> SubjectEntity:
        return max(
            entities,
            key=lambda ent: _score_primary_entity(ent, image_width, image_height),
        )

    def _region_for_entity(entity: SubjectEntity, label: str) -> CropRegion:
        return compute_crop_region(
            entity.bbox,
            image_width,
            image_height,
            padding_ratio=config.padding_ratio,
            aspect_ratio=config.aspect_ratio,
            allow_overflow_padding=config.allow_overflow_padding,
            face_only_protect=(entity.primary_kind == "face"),
            target_label=label,
        )

    if config.target_strategy is CropTargetStrategy.PRIMARY:
        primary = _pick_primary()
        return [_region_for_entity(primary, f"primary_p{primary.entity_index}")]

    if config.target_strategy is CropTargetStrategy.UNION:
        merged = _union_boxes([ent.bbox for ent in entities])
        all_face_only = all(ent.primary_kind == "face" for ent in entities)
        return [
            compute_crop_region(
                merged,
                image_width,
                image_height,
                padding_ratio=config.padding_ratio,
                aspect_ratio=config.aspect_ratio,
                allow_overflow_padding=config.allow_overflow_padding,
                face_only_protect=all_face_only,
                target_label="union",
            )
        ]

    if config.target_strategy is CropTargetStrategy.EACH:
        return [
            _region_for_entity(ent, f"person_{ent.entity_index}") for ent in entities
        ]

    # CropTargetStrategy.INDEX（支持按预留角色 ID 或从左到右 1-based 序号精准选择）
    chosen: SubjectEntity | None = None
    if config.target_character_id is not None:
        for ent in entities:
            if ent.character_id == config.target_character_id:
                chosen = ent
                break
    elif 1 <= config.target_index <= len(entities):
        chosen = entities[config.target_index - 1]

    if chosen is None:
        if config.strict_target:
            return []
        fallback = _pick_primary()
        return [_region_for_entity(fallback, f"fallback_primary_p{fallback.entity_index}")]

    label = (
        f"char_{chosen.character_id}"
        if config.target_character_id is not None and chosen.character_id
        else f"index_p{chosen.entity_index}"
    )
    return [_region_for_entity(chosen, label)]


def apply_crop(
    image_rgb: np.ndarray,
    region: CropRegion,
    *,
    padding_fill_mode: PaddingFillMode = PaddingFillMode.BLUR,
    solid_color: tuple[int, int, int] = (20, 20, 20),
) -> np.ndarray:
    """按 ``CropRegion`` 从原图切出真实画面；若存在越界区域则按补边策略填充。"""
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] not in (3, 4):
        raise ConfigError("apply_crop 仅支持形状为 (H, W, 3) 或 (H, W, 4) 的图像数组")

    src_h, src_w = image_rgb.shape[:2]

    # 最常见路径：裁剪框 100% 落在真实原图内，直接零变形切片
    if (
        region.x1 >= 0
        and region.y1 >= 0
        and region.x2 <= src_w
        and region.y2 <= src_h
    ):
        return np.ascontiguousarray(image_rgb[region.y1 : region.y2, region.x1 : region.x2])

    out_w, out_h = region.width, region.height
    src_x1 = max(0, region.x1)
    src_y1 = max(0, region.y1)
    src_x2 = min(src_w, region.x2)
    src_y2 = min(src_h, region.y2)

    dst_x1 = src_x1 - region.x1
    dst_y1 = src_y1 - region.y1
    dst_x2 = dst_x1 + max(0, src_x2 - src_x1)
    dst_y2 = dst_y1 + max(0, src_y2 - src_y1)

    rgb_only = image_rgb[:, :, :3]

    if padding_fill_mode is PaddingFillMode.TRANSPARENT:
        canvas = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        if src_x2 > src_x1 and src_y2 > src_y1:
            canvas[dst_y1:dst_y2, dst_x1:dst_x2, :3] = rgb_only[src_y1:src_y2, src_x1:src_x2]
            canvas[dst_y1:dst_y2, dst_x1:dst_x2, 3] = 255
        return canvas

    if padding_fill_mode is PaddingFillMode.SOLID:
        canvas = np.full((out_h, out_w, 3), solid_color, dtype=np.uint8)
    else:
        # PaddingFillMode.BLUR：以原图柔和模糊作为边缘过渡背景
        resized_bg = cv2.resize(rgb_only, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        ksize = max(15, (min(out_w, out_h) // 10) | 1)
        canvas = cv2.GaussianBlur(resized_bg, (ksize, ksize), sigmaX=0)

    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = rgb_only[src_y1:src_y2, src_x1:src_x2]
    return np.ascontiguousarray(canvas)
