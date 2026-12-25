"""字幕双维度筛选与评分引擎（落实核心产品约束 2）。

核心设计：
- 维度 A（存在性与遮挡度）：判断画面/片段有无字幕、遮挡比例与是否压住人物正脸框；
  支持外挂/内嵌软字幕时间轴查询、零模型传统 CV 底部硬字幕带估算以及可选 RapidOCR 适配器；
- 维度 B（语义与反差价值）：结合短句精炼度、标点语气、动漫吐槽/梗词库以及与 Phase 4A
  表情夸张度的「反差加分」，透明可解释地评估台词表情包价值；
- 三种模式（``special_priority`` / ``no_subtitle_priority`` / ``unlimited``）默认采用
  软排序（``subtitle_strict_filter=False``），防止全硬字幕或密台词番剧出现 0 输出。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

import cv2
import numpy as np

from anime_meme.core.config import SelectionProfile, SubtitleMode
from anime_meme.core.exceptions import DependencyError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.scoring.models import ExpressionScore
from anime_meme.core.subject.models import BoundingBox, SubjectDetection
from anime_meme.core.subtitle.loader import clean_subtitle_text, is_non_dialogue_cue
from anime_meme.core.subtitle.models import (
    SubtitleCue,
    SubtitleEvaluation,
    SubtitlePresenceMetrics,
    SubtitleSemanticMetrics,
    SubtitleSource,
    SubtitleTrack,
)

logger = get_logger(__name__)

# 高频动漫吐槽、震惊、情绪与名台词关键词（中/日/英）
MEME_KEYWORDS: tuple[str, ...] = (
    "什么",
    "纳尼",
    "哈？",
    "哈!",
    "哈！",
    "住手",
    "别过来",
    "不可能",
    "完了",
    "救命",
    "离谱",
    "真的假的",
    "你谁啊",
    "笨蛋",
    "八嘎",
    "岂可修",
    "不行",
    "好耶",
    "无语",
    "达咩",
    "闭嘴",
    "胡说",
    "骗人",
    "太强了",
    "绝了",
    "笑死",
    "破防",
    "绷不住",
    "为什么",
    "怎么会",
    "可恶",
    "讨厌",
    "好可爱",
    "太棒了",
    "拜托",
    "求求",
    "放开",
    "快逃",
    "快跑",
    "原来如此",
    "懂了",
    "开什么玩笑",
    "搞什么",
    "认真的吗",
    "不要啊",
    "糟糕",
    "惨了",
    "完蛋",
    "なに",
    "なぬ",
    "バカ",
    "やめて",
    "うそ",
    "マジ",
    "ムリ",
    "what",
    "nani",
    "no way",
    "stop",
    "help",
    "impossible",
    "seriously",
    "wait what",
    "wtf",
)

# 极度冷静/敷衍短句词库（当角色呈高夸张颜艺却说出这类冷淡台词时触发“反差加分”）
CALM_DISMISSAL_KEYWORDS: tuple[str, ...] = (
    "没事",
    "我没事",
    "冷静",
    "很冷静",
    "哦",
    "嗯",
    "行吧",
    "还好",
    "无所谓",
    "就这样",
    "没关系",
    "问题不大",
    "还好吧",
    "fine",
    "i'm fine",
    "ok",
    "okay",
    "calm",
    "whatever",
    "nothing",
)

_STRONG_PUNCT_RE = re.compile(r"([!！?？]{2,}|[?!！？]{2,})")
_NORMAL_PUNCT_RE = re.compile(r"[!！?？…~～—]")


class HardSubtitleOcrProtocol(Protocol):
    """可选硬字幕 OCR 识别器协议（便于单元测试注入 Mock 或接入 RapidOCR）。"""

    def detect_text(
        self, rgb: np.ndarray
    ) -> tuple[str, float, BoundingBox | None]:
        """识别画面字幕区文字，返回 ``(清洗后文本, 遮挡面积比例, 合并像素框或 None)``。"""
        ...


class RapidOcrHardSubtitleDetector:
    """基于 RapidOCR（ONNX Runtime，Apache-2.0）的可选硬字幕识别器。

    仅在用户主动安装 ``.[ocr]`` 并开启 ``--use-ocr`` 时实例化，不强绑核心依赖。
    """

    def __init__(self, *, bottom_band_ratio: float = 0.30) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DependencyError(
                "未安装可选硬字幕 OCR 依赖 rapidocr-onnxruntime。"
                "如需启用 --use-ocr，请先在项目虚拟环境执行: "
                '`uv pip install --python .venv/bin/python -e ".[ocr]"`'
            ) from exc

        self._engine = RapidOCR()
        self._bottom_band_ratio = bottom_band_ratio

    def detect_text(
        self, rgb: np.ndarray
    ) -> tuple[str, float, BoundingBox | None]:
        """仅在画面底部字幕带运行 RapidOCR，降低计算量并避免误读背景招牌。"""
        img_h, img_w = rgb.shape[:2]
        band_y1 = int(round(img_h * (1.0 - self._bottom_band_ratio)))
        band = rgb[band_y1:img_h, :]
        if band.size == 0:
            return ("", 0.0, None)

        # RapidOCR 默认接受 BGR
        bgr = cv2.cvtColor(band, cv2.COLOR_RGB2BGR)
        result, _ = self._engine(bgr)
        if not result:
            return ("", 0.0, None)

        texts: list[str] = []
        xs1: list[float] = []
        ys1: list[float] = []
        xs2: list[float] = []
        ys2: list[float] = []
        box_area_sum = 0.0

        for item in result:
            poly, raw_text, score = item[0], str(item[1]), float(item[2])
            if score < 0.50:
                continue
            cleaned = clean_subtitle_text(raw_text)
            if not cleaned or is_non_dialogue_cue(cleaned):
                continue
            texts.append(cleaned)
            pts_x = [float(p[0]) for p in poly]
            pts_y = [float(p[1]) + float(band_y1) for p in poly]
            x1, x2 = max(0.0, min(pts_x)), min(float(img_w), max(pts_x))
            y1, y2 = max(0.0, min(pts_y)), min(float(img_h), max(pts_y))
            xs1.append(x1)
            ys1.append(y1)
            xs2.append(x2)
            ys2.append(y2)
            box_area_sum += max(0.0, x2 - x1) * max(0.0, y2 - y1)

        if not texts:
            return ("", 0.0, None)

        merged_text = " ".join(texts)
        union_box = BoundingBox(min(xs1), min(ys1), max(xs2), max(ys2))
        occlusion = min(1.0, box_area_sum / max(1.0, float(img_w * img_h)))
        return (merged_text, occlusion, union_box)


def detect_hard_subtitle_cv(
    rgb: np.ndarray,
    *,
    bottom_start_ratio: float = 0.76,
    bottom_end_ratio: float = 0.98,
) -> tuple[bool, float, BoundingBox | None]:
    """零模型传统 CV 底部硬字幕带存在性与遮挡率估算（OpenCV 笔画边缘密度）。

    适用于无外挂/内嵌软字幕且未安装 RapidOCR 的硬字幕番剧，可在毫秒级判断底部
    是否存在典型水平排布的高对比度字幕条，支撑 ``no_subtitle_priority`` 避让硬字幕。
    """
    if rgb.ndim != 3 or rgb.shape[0] < 40 or rgb.shape[1] < 80:
        return (False, 0.0, None)

    img_h, img_w = rgb.shape[:2]
    y_start = int(round(img_h * bottom_start_ratio))
    y_end = max(y_start + 8, int(round(img_h * bottom_end_ratio)))
    band = rgb[y_start:y_end, :]
    band_h, band_w = band.shape[:2]

    # 归一化宽度提升速度与跨分辨率一致性
    target_w = min(band_w, 480)
    scale = target_w / float(band_w)
    target_h = max(12, int(round(band_h * scale)))
    small = cv2.resize(band, (target_w, target_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    # 字幕笔画具备强烈的局部高频边缘（尤其是垂直笔画的水平梯度 Sobel-X）
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    grad_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad_mag = cv2.addWeighted(grad_x, 0.65, grad_y, 0.35, 0.0)

    # 仅保留高对比度锐利笔画边缘
    _, edge_bin = cv2.threshold(grad_mag, 70.0, 255.0, cv2.THRESH_BINARY)
    edge_u8 = edge_bin.astype(np.uint8)

    # 水平方向闭运算，将同一行字幕文字聚合成连续水平条块
    kernel_w = max(9, int(round(target_w * 0.045)))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    merged = cv2.morphologyEx(edge_u8, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_boxes: list[tuple[int, int, int, int]] = []
    area_sum_small = 0.0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        w_ratio = w / float(target_w)
        h_ratio = h / float(target_h)
        aspect = w / max(1.0, float(h))
        center_x_ratio = (x + w * 0.5) / float(target_w)

        # 字幕行几何特征：宽条状、高度适中、大致居于画面水平中段
        if not (0.10 <= w_ratio <= 0.92):
            continue
        if not (0.10 <= h_ratio <= 0.72):
            continue
        if aspect < 2.2:
            continue
        if not (0.18 <= center_x_ratio <= 0.82):
            continue

        # 核验条块内原始锐利笔画密度与亮度对比度，过滤纯横线/渐变阴影
        roi_edges = edge_u8[y : y + h, x : x + w]
        edge_density = float(np.count_nonzero(roi_edges)) / max(1.0, float(w * h))
        roi_gray = gray[y : y + h, x : x + w]
        contrast = float(np.percentile(roi_gray, 98) - np.percentile(roi_gray, 2))
        if edge_density >= 0.14 and contrast >= 45.0:
            valid_boxes.append((x, y, x + w, y + h))
            area_sum_small += float(w * h)

    if not valid_boxes:
        return (False, 0.0, None)

    inv_scale = 1.0 / scale
    x1 = max(0.0, min(b[0] for b in valid_boxes) * inv_scale)
    y1 = max(0.0, float(y_start) + min(b[1] for b in valid_boxes) * inv_scale)
    x2 = min(float(img_w), max(b[2] for b in valid_boxes) * inv_scale)
    y2 = min(float(img_h), float(y_start) + max(b[3] for b in valid_boxes) * inv_scale)

    full_area_est = area_sum_small * (inv_scale * inv_scale)
    occlusion = min(0.85, full_area_est / max(1.0, float(img_w * img_h)))
    return (True, round(occlusion, 4), BoundingBox(x1, y1, x2, y2))


def _box_overlap_ratio_with_subject(
    sub_box: BoundingBox,
    detections: Sequence[SubjectDetection],
) -> bool:
    """判断字幕区域是否明显压住人物正脸/头部（或动物主体）框。"""
    for det in detections:
        if det.kind not in ("face", "head", "animal"):
            continue
        target = det.bbox
        if target.area <= 1.0:
            continue
        xx1 = max(sub_box.x1, target.x1)
        yy1 = max(sub_box.y1, target.y1)
        xx2 = min(sub_box.x2, target.x2)
        yy2 = min(sub_box.y2, target.y2)
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        # 压住正脸面积 >= 12% 或头部/动物面积 >= 20% 即视为明显遮挡主体
        threshold = 0.12 if det.kind == "face" else 0.20
        if (inter / target.area) >= threshold:
            return True
    return False


def evaluate_subtitle_semantics(
    text: str,
    *,
    expression_score: ExpressionScore | None = None,
) -> SubtitleSemanticMetrics:
    """字幕维度 B：透明可解释地评估台词的表情包语义价值与表情反差加分。"""
    cleaned = clean_subtitle_text(text)
    if not cleaned:
        return SubtitleSemanticMetrics(
            text="",
            semantic_value=0.0,
            contrast_bonus=0.0,
            is_special=False,
            reasons=(),
        )

    compact_len = len(re.sub(r"\s+", "", cleaned))
    lower_text = cleaned.lower()
    score = 0.0
    reasons: list[str] = []

    # 1. 短句精炼度（表情包黄金长度：1~14 字）
    if 1 <= compact_len <= 14:
        score += 0.34
        reasons.append("short_punchy")
    elif 15 <= compact_len <= 24:
        score += 0.18
        reasons.append("medium_sentence")
    elif compact_len > 30:
        score -= 0.15
        reasons.append("too_long")

    # 2. 语气与标点表现力
    has_strong_punct = bool(_STRONG_PUNCT_RE.search(cleaned))
    has_normal_punct = bool(_NORMAL_PUNCT_RE.search(cleaned))
    if has_strong_punct:
        score += 0.26
        reasons.append("strong_punctuation")
    elif has_normal_punct:
        score += 0.14
        reasons.append("punctuation_emphasis")

    # 3. 动漫常见吐槽/情绪梗词命中
    hit_meme_kw = any(kw in lower_text for kw in MEME_KEYWORDS)
    if hit_meme_kw:
        score += 0.26
        reasons.append("meme_keyword")

    # 4. 表情-台词反差与共鸣加分（联动 Phase 4A 表情夸张度评分）
    contrast_bonus = 0.0
    if expression_score is not None and expression_score.is_applicable:
        intensity = expression_score.intensity
        is_loud_text = has_strong_punct or hit_meme_kw or ("!" in cleaned) or ("！" in cleaned)
        is_calm_dismissal = compact_len <= 8 and any(
            kw in lower_text for kw in CALM_DISMISSAL_KEYWORDS
        )

        if intensity <= 0.28 and is_loud_text:
            # 反差萌：三无平静脸 + 震惊/吐槽/感叹台词
            contrast_bonus = 0.25
            reasons.append("calm_face_loud_text_contrast")
        elif intensity >= 0.72 and is_calm_dismissal:
            # 反向反差：崩溃颜艺脸 + “我没事/我很冷静”冷淡短句
            contrast_bonus = 0.25
            reasons.append("genga_face_calm_text_contrast")
        elif intensity >= 0.70 and (has_strong_punct or hit_meme_kw):
            # 情绪共鸣：夸张颜艺 + 强烈吐槽
            contrast_bonus = 0.12
            reasons.append("expression_text_synergy")

    final_semantic = max(0.0, min(1.0, score + contrast_bonus))
    is_special = final_semantic >= 0.55
    return SubtitleSemanticMetrics(
        text=cleaned,
        semantic_value=final_semantic,
        contrast_bonus=contrast_bonus,
        is_special=is_special,
        reasons=tuple(reasons),
    )


def _combine_subtitle_dimensions(
    presence: SubtitlePresenceMetrics,
    semantic: SubtitleSemanticMetrics,
    profile: SelectionProfile,
) -> SubtitleEvaluation:
    """根据用户 ``SubtitleMode`` 合并维度 A（遮挡）与维度 B（语义反差），输出排序得分与严格通过标志。"""
    mode = profile.subtitle_mode

    if mode is SubtitleMode.UNLIMITED:
        combined = 0.85 if presence.exceeds_max_occlusion else 1.0
        return SubtitleEvaluation(
            mode=mode,
            presence=presence,
            semantic=semantic,
            combined_score=combined,
            passed_strict_filter=True,
        )

    if mode is SubtitleMode.NO_SUBTITLE_PRIORITY:
        if not presence.has_subtitle:
            return SubtitleEvaluation(
                mode=mode,
                presence=presence,
                semantic=semantic,
                combined_score=1.0,
                passed_strict_filter=True,
            )
        penalty = presence.occlusion_ratio * 1.2 + (0.20 if presence.overlaps_subject else 0.0)
        soft_score = max(0.05, 0.45 - penalty)
        return SubtitleEvaluation(
            mode=mode,
            presence=presence,
            semantic=semantic,
            combined_score=soft_score,
            passed_strict_filter=False,
        )

    # 默认模式：SubtitleMode.SPECIAL_PRIORITY（特殊高价值字幕优先，无字幕居中保底，平淡废话/压脸字幕降权）
    if not presence.has_subtitle:
        return SubtitleEvaluation(
            mode=mode,
            presence=presence,
            semantic=semantic,
            combined_score=0.55,
            passed_strict_filter=False,
        )

    base = 0.25 + 0.75 * semantic.semantic_value
    if presence.exceeds_max_occlusion:
        base -= 0.30
    if presence.overlaps_subject:
        base -= 0.25
    combined = max(0.05, min(1.0, base))
    passed_strict = (
        semantic.is_special
        and (not presence.exceeds_max_occlusion)
        and (not presence.overlaps_subject)
    )
    return SubtitleEvaluation(
        mode=mode,
        presence=presence,
        semantic=semantic,
        combined_score=combined,
        passed_strict_filter=passed_strict,
    )


def _merge_unique_cue_texts(cues: Sequence[SubtitleCue]) -> str:
    """合并同一画面/片段命中的多条字幕文本并保持顺序去重。"""
    seen: set[str] = set()
    parts: list[str] = []
    for cue in cues:
        t = cue.text.strip()
        if t and t not in seen:
            seen.add(t)
            parts.append(t)
    return " / ".join(parts)


def evaluate_subtitle_for_frame(
    timestamp_sec: float,
    *,
    profile: SelectionProfile | None = None,
    track: SubtitleTrack | None = None,
    frame_rgb: np.ndarray | None = None,
    image_size: tuple[int, int] | None = None,
    detections: Sequence[SubjectDetection] = (),
    expression_score: ExpressionScore | None = None,
    detect_hard_subtitle: bool = False,
    ocr_detector: HardSubtitleOcrProtocol | None = None,
) -> SubtitleEvaluation:
    """对单帧静态图执行完整字幕双维度评估（外挂/内嵌软字幕优先，按需回退硬字幕 OCR/CV）。"""
    effective_profile = profile if profile is not None else SelectionProfile()
    max_occ = effective_profile.subtitle_max_occlusion

    resolved_size: tuple[int, int] | None = image_size
    if resolved_size is None and frame_rgb is not None:
        resolved_size = (int(frame_rgb.shape[1]), int(frame_rgb.shape[0]))

    # 1. 维度 A：存在性、来源、遮挡率与压脸检测
    matched_cues = track.query_at(timestamp_sec) if track is not None else []
    text = ""
    sub_box: BoundingBox | None = None

    if matched_cues:
        source = matched_cues[0].source
        has_sub = True
        text = _merge_unique_cue_texts(matched_cues)
        occlusion = min(
            0.85,
            sum(
                cue.estimated_occlusion if cue.estimated_occlusion is not None else 0.06
                for cue in matched_cues
            ),
        )
        if resolved_size is not None:
            w, h = resolved_size
            # 若软字幕无精确坐标框，按动漫底部标准字幕带（78%~96%）估算压脸风险
            cue_boxes = [cue.bbox for cue in matched_cues if cue.bbox is not None]
            if cue_boxes:
                sub_box = BoundingBox(
                    min(b.x1 for b in cue_boxes),
                    min(b.y1 for b in cue_boxes),
                    max(b.x2 for b in cue_boxes),
                    max(b.y2 for b in cue_boxes),
                )
            else:
                sub_box = BoundingBox(w * 0.10, h * 0.78, w * 0.90, h * 0.96)
    elif track is None and ocr_detector is not None and frame_rgb is not None:
        ocr_text, ocr_occ, ocr_box = ocr_detector.detect_text(frame_rgb)
        if ocr_text:
            source = SubtitleSource.HARD_OCR
            has_sub = True
            text = ocr_text
            occlusion = ocr_occ
            sub_box = ocr_box
        else:
            source = SubtitleSource.NONE
            has_sub = False
            occlusion = 0.0
    elif track is None and detect_hard_subtitle and frame_rgb is not None:
        has_hard, hard_occ, hard_box = detect_hard_subtitle_cv(frame_rgb)
        if has_hard:
            source = SubtitleSource.HARD_CV
            has_sub = True
            occlusion = hard_occ
            sub_box = hard_box
        else:
            source = SubtitleSource.NONE
            has_sub = False
            occlusion = 0.0
    else:
        source = SubtitleSource.NONE
        has_sub = False
        occlusion = 0.0

    overlaps_subject = (
        _box_overlap_ratio_with_subject(sub_box, detections)
        if (has_sub and sub_box is not None and detections)
        else False
    )
    presence = SubtitlePresenceMetrics(
        has_subtitle=has_sub,
        source=source,
        occlusion_ratio=occlusion,
        overlaps_subject=overlaps_subject,
        exceeds_max_occlusion=(has_sub and occlusion > max_occ),
    )

    # 2. 维度 B：台词语义与表情反差价值
    semantic = evaluate_subtitle_semantics(text, expression_score=expression_score)

    # 3. 按模式合并并输出软排序分 + 严格开关标志
    return _combine_subtitle_dimensions(presence, semantic, effective_profile)


def evaluate_subtitle_for_clip(
    start_sec: float,
    end_sec: float,
    *,
    profile: SelectionProfile | None = None,
    track: SubtitleTrack | None = None,
    sample_frames_rgb: Sequence[np.ndarray] = (),
    detections: Sequence[SubjectDetection] = (),
    expression_score: ExpressionScore | None = None,
    detect_hard_subtitle: bool = False,
    ocr_detector: HardSubtitleOcrProtocol | None = None,
) -> SubtitleEvaluation:
    """对一段动图时间区间 ``[start_sec, end_sec]`` 执行字幕双维度聚合评估。"""
    effective_profile = profile if profile is not None else SelectionProfile()
    max_occ = effective_profile.subtitle_max_occlusion

    matched_cues = track.query_range(start_sec, end_sec) if track is not None else []
    text = ""
    sub_box: BoundingBox | None = None
    source = SubtitleSource.NONE
    has_sub = False
    occlusion = 0.0

    if matched_cues:
        source = matched_cues[0].source
        has_sub = True
        text = _merge_unique_cue_texts(matched_cues)
        occlusion = max(
            (cue.estimated_occlusion if cue.estimated_occlusion is not None else 0.06)
            for cue in matched_cues
        )
        if sample_frames_rgb:
            h, w = sample_frames_rgb[0].shape[:2]
            sub_box = BoundingBox(w * 0.10, h * 0.78, w * 0.90, h * 0.96)
    elif track is None and ocr_detector is not None and sample_frames_rgb:
        texts: list[str] = []
        boxes: list[BoundingBox] = []
        for frame in sample_frames_rgb:
            ocr_text, ocr_occ, ocr_box = ocr_detector.detect_text(frame)
            if ocr_text:
                has_sub = True
                source = SubtitleSource.HARD_OCR
                occlusion = max(occlusion, ocr_occ)
                if ocr_text not in texts:
                    texts.append(ocr_text)
                if ocr_box is not None:
                    boxes.append(ocr_box)
        text = " / ".join(texts)
        if boxes:
            sub_box = BoundingBox(
                min(b.x1 for b in boxes),
                min(b.y1 for b in boxes),
                max(b.x2 for b in boxes),
                max(b.y2 for b in boxes),
            )
    elif track is None and detect_hard_subtitle and sample_frames_rgb:
        boxes_cv: list[BoundingBox] = []
        for frame in sample_frames_rgb:
            has_hard, hard_occ, hard_box = detect_hard_subtitle_cv(frame)
            if has_hard:
                has_sub = True
                source = SubtitleSource.HARD_CV
                occlusion = max(occlusion, hard_occ)
                if hard_box is not None:
                    boxes_cv.append(hard_box)
        if boxes_cv:
            sub_box = BoundingBox(
                min(b.x1 for b in boxes_cv),
                min(b.y1 for b in boxes_cv),
                max(b.x2 for b in boxes_cv),
                max(b.y2 for b in boxes_cv),
            )

    overlaps_subject = (
        _box_overlap_ratio_with_subject(sub_box, detections)
        if (has_sub and sub_box is not None and detections)
        else False
    )
    presence = SubtitlePresenceMetrics(
        has_subtitle=has_sub,
        source=source,
        occlusion_ratio=occlusion,
        overlaps_subject=overlaps_subject,
        exceeds_max_occlusion=(has_sub and occlusion > max_occ),
    )

    # 若片段内包含多句台词，取单句最高语义/反差价值代表整段表现力，避免长合并文本拉低短句加分
    if matched_cues:
        best_sem = max(
            (
                evaluate_subtitle_semantics(cue.text, expression_score=expression_score)
                for cue in matched_cues
            ),
            key=lambda item: item.semantic_value,
        )
        semantic = SubtitleSemanticMetrics(
            text=text,
            semantic_value=best_sem.semantic_value,
            contrast_bonus=best_sem.contrast_bonus,
            is_special=best_sem.is_special,
            reasons=best_sem.reasons,
        )
    else:
        semantic = evaluate_subtitle_semantics(text, expression_score=expression_score)

    return _combine_subtitle_dimensions(presence, semantic, effective_profile)
