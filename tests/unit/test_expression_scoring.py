"""Phase 4A 表情夸张度偏好与钟形匹配评分单元测试（核心产品约束 1）。"""

from __future__ import annotations

import math

import pytest

from anime_meme.core.config import (
    ExpressionPreset,
    SelectionProfile,
    SubjectCategory,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.scoring import (
    EmotionCategory,
    aggregate_clip_expression,
    compute_expression_match_score,
    evaluate_expression_from_analysis,
    evaluate_expression_from_tags,
    parse_emotion_categories,
)
from anime_meme.core.subject.models import FrameSubjectAnalysis


def test_bell_curve_match_score_symmetry_and_validation() -> None:
    """验证钟形匹配曲线公式精度、对称性与非法参数拦截。"""
    assert compute_expression_match_score(0.50, preference=0.50, sigma=0.25) == pytest.approx(1.0)
    left = compute_expression_match_score(0.25, preference=0.50, sigma=0.25)
    right = compute_expression_match_score(0.75, preference=0.50, sigma=0.25)
    assert left == pytest.approx(right)
    assert left == pytest.approx(math.exp(-0.5))

    with pytest.raises(ConfigError):
        compute_expression_match_score(0.5, preference=0.5, sigma=0.0)
    with pytest.raises(ConfigError):
        compute_expression_match_score(float("nan"), preference=0.5, sigma=0.25)
    with pytest.raises(ConfigError):
        compute_expression_match_score(True, preference=0.5, sigma=0.25)  # type: ignore[arg-type]


def test_calm_kuudere_vs_exaggerated_genga_match_user_preset() -> None:
    """验证空银子式平静三无表情在 low 档高分、夸张颜艺在 high 档高分，互不误杀。"""
    low_profile = SelectionProfile.from_expression_preset(ExpressionPreset.LOW)
    med_profile = SelectionProfile.from_expression_preset(ExpressionPreset.MEDIUM)
    high_profile = SelectionProfile.from_expression_preset(ExpressionPreset.HIGH)

    calm_tags = {"1girl": 0.96, "expressionless": 0.92, "closed_mouth": 0.85}
    smile_tags = {"1girl": 0.96, "smile": 0.88, "blush": 0.52}
    genga_tags = {
        "1girl": 0.96,
        "shocked": 0.90,
        "screaming": 0.86,
        "wide-eyed": 0.84,
        "open_mouth": 0.92,
    }

    calm_low = evaluate_expression_from_tags(calm_tags, low_profile)
    calm_high = evaluate_expression_from_tags(calm_tags, high_profile)
    assert calm_low.intensity < 0.20
    assert calm_low.primary_emotion is EmotionCategory.CALM
    assert calm_low.match_score > 0.90
    assert calm_high.match_score < 0.15

    smile_med = evaluate_expression_from_tags(smile_tags, med_profile)
    assert 0.35 <= smile_med.intensity <= 0.60
    assert smile_med.primary_emotion is EmotionCategory.HAPPY
    assert smile_med.match_score > 0.90

    genga_high = evaluate_expression_from_tags(genga_tags, high_profile)
    genga_low = evaluate_expression_from_tags(genga_tags, low_profile)
    assert genga_high.intensity > 0.80
    assert genga_high.primary_emotion is EmotionCategory.SURPRISED
    assert genga_high.match_score > 0.90
    assert genga_low.match_score < 0.15


def test_non_human_animal_and_scenery_are_not_penalized() -> None:
    """表情夸张度滑杆仅作用于人物，纯动物与纯风景画面默认中性满匹配不误伤。"""
    high_profile = SelectionProfile.from_expression_preset(ExpressionPreset.HIGH)
    cat_analysis = FrameSubjectAnalysis(
        primary_category=SubjectCategory.ANIMAL,
        matched_categories=(SubjectCategory.ANIMAL,),
        has_front_face=False,
        front_face_score=0.0,
        detections=(),
        top_tags=(("black_cat", 0.95), ("no_humans", 0.92)),
    )

    score = evaluate_expression_from_analysis(cat_analysis, high_profile)
    assert score.is_applicable is False
    assert score.match_score == 1.0
    assert score.matches_emotions([EmotionCategory.SURPRISED]) is True


def test_expression_analysis_uses_full_tag_scores_not_truncated_top12() -> None:
    """即使 top_tags 被衣着/发色占满前 12 位，仍能从完整 tag_scores 中准确读取表情标签。"""
    low_profile = SelectionProfile.from_expression_preset(ExpressionPreset.LOW)
    filler_tags = tuple((f"hair_tag_{i}", 0.95 - i * 0.01) for i in range(12))
    full_tags = filler_tags + (("expressionless", 0.88), ("closed_mouth", 0.72))

    analysis = FrameSubjectAnalysis(
        primary_category=SubjectCategory.HUMAN,
        matched_categories=(SubjectCategory.HUMAN,),
        has_front_face=True,
        front_face_score=0.92,
        detections=(),
        top_tags=filler_tags,
        tag_scores=full_tags,
    )

    score = evaluate_expression_from_analysis(analysis, low_profile)
    assert score.intensity < 0.20
    assert score.primary_emotion is EmotionCategory.CALM
    assert score.match_score > 0.90
    assert any(tag == "expressionless" for tag, _ in score.matched_tags)


def test_aggregate_clip_expression_captures_calm_to_shocked_contrast() -> None:
    """验证动图多帧聚合能刻画「平静→震惊」反差跨度，并在 high/low 档呈现合理区分。"""
    high_profile = SelectionProfile.from_expression_preset(ExpressionPreset.HIGH)
    low_profile = SelectionProfile.from_expression_preset(ExpressionPreset.LOW)

    calm_tags = {"expressionless": 0.90, "closed_mouth": 0.80}
    shock_tags = {"shocked": 0.92, "screaming": 0.88, "wide-eyed": 0.85}

    frames_high = [
        evaluate_expression_from_tags(calm_tags, high_profile),
        evaluate_expression_from_tags(calm_tags, high_profile),
        evaluate_expression_from_tags(shock_tags, high_profile),
        evaluate_expression_from_tags(shock_tags, high_profile),
    ]
    agg_high = aggregate_clip_expression(frames_high, high_profile)
    assert agg_high.dynamic_contrast > 0.65
    assert agg_high.match_score > 0.75

    frames_low = [
        evaluate_expression_from_tags(calm_tags, low_profile),
        evaluate_expression_from_tags(calm_tags, low_profile),
        evaluate_expression_from_tags(shock_tags, low_profile),
        evaluate_expression_from_tags(shock_tags, low_profile),
    ]
    agg_low = aggregate_clip_expression(frames_low, low_profile)
    # 夹带剧烈颜艺的片段在 low（平静偏好）档不应拿高分
    assert agg_low.match_score < 0.35


def test_parse_emotion_categories_valid_and_invalid() -> None:
    """验证情绪过滤参数解析、去重与非法名称报错。"""
    parsed = parse_emotion_categories("calm, happy, SURPRISED, calm")
    assert parsed == (
        EmotionCategory.CALM,
        EmotionCategory.HAPPY,
        EmotionCategory.SURPRISED,
    )

    with pytest.raises(ConfigError):
        parse_emotion_categories("")
    with pytest.raises(ConfigError):
        parse_emotion_categories("unknown_mood")


def test_unlimited_expression_preset_gives_neutral_full_match() -> None:
    """验证 ExpressionPreset.UNLIMITED（不区分）平等对待平静与颜艺，均给满分 1.0 且保留真实强度。"""
    unlim = SelectionProfile.from_expression_preset(ExpressionPreset.UNLIMITED)
    calm = evaluate_expression_from_tags({"expressionless": 0.92, "closed_mouth": 0.85}, unlim)
    genga = evaluate_expression_from_tags(
        {"shocked": 0.92, "screaming": 0.88, "wide-eyed": 0.85}, unlim
    )

    assert calm.intensity < 0.20
    assert genga.intensity > 0.80
    assert calm.match_score == pytest.approx(1.0)
    assert genga.match_score == pytest.approx(1.0)

    agg = aggregate_clip_expression([calm, genga], unlim)
    assert agg.match_score == pytest.approx(1.0)
    assert agg.dynamic_contrast > 0.65
