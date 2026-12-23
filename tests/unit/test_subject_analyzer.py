"""主体类别多选路由（人物 / 动物 / 风景）与正脸优先判定单元测试。"""

from __future__ import annotations

import pytest

from anime_meme.core.config import SelectionProfile, SubjectCategory
from anime_meme.core.subject.analyzer import classify_subject_from_signals
from anime_meme.core.subject.models import BoundingBox, SubjectDetection


def _box(x1: float = 100, y1: float = 80, x2: float = 220, y2: float = 200) -> BoundingBox:
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def test_classify_human_front_face_vs_head_only() -> None:
    """区分清晰正脸（face+head）与仅人头背影（仅 head），两者均属于 human。"""
    front = classify_subject_from_signals(
        detections=[
            SubjectDetection(kind="face", confidence=0.92, bbox=_box()),
            SubjectDetection(kind="head", confidence=0.95, bbox=_box()),
        ],
        tags={"1girl": 0.96, "looking_at_viewer": 0.85},
    )
    assert front.primary_category is SubjectCategory.HUMAN
    assert front.has_front_face is True
    assert front.front_face_score == pytest.approx(0.92)
    assert front.matches_profile(SelectionProfile(subject_categories=(SubjectCategory.HUMAN,)))

    back_head = classify_subject_from_signals(
        detections=[SubjectDetection(kind="head", confidence=0.88, bbox=_box())],
        tags={"1girl": 0.82},
    )
    assert back_head.primary_category is SubjectCategory.HUMAN
    assert back_head.has_front_face is False
    assert back_head.front_face_score == pytest.approx(0.0)


def test_classify_multilabel_human_and_animal() -> None:
    """少女抱猫画面应主类别为 human，同时在 matched_categories 中保留 animal 次标签。"""
    analysis = classify_subject_from_signals(
        detections=[SubjectDetection(kind="face", confidence=0.90, bbox=_box())],
        tags={"1girl": 0.94, "cat": 0.86, "pet": 0.72},
    )
    assert analysis.primary_category is SubjectCategory.HUMAN
    assert set(analysis.matched_categories) == {
        SubjectCategory.HUMAN,
        SubjectCategory.ANIMAL,
    }
    assert analysis.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.ANIMAL,))
    )
    assert analysis.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.HUMAN,))
    )
    assert not analysis.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.SCENERY,))
    )


def test_classify_pure_animal_and_pure_scenery() -> None:
    """验证纯动物画面与纯风景画面准确路由及 all 模式全匹配。"""
    animal_only = classify_subject_from_signals(
        detections=[],
        tags={"cat": 0.93, "animal_focus": 0.88, "no_humans": 0.91},
    )
    assert animal_only.primary_category is SubjectCategory.ANIMAL
    assert animal_only.has_front_face is False
    assert animal_only.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.ANIMAL,))
    )
    assert not animal_only.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.HUMAN,))
    )

    scenery_only = classify_subject_from_signals(
        detections=[],
        tags={"scenery": 0.95, "no_humans": 0.97, "sky": 0.89},
    )
    assert scenery_only.primary_category is SubjectCategory.SCENERY
    assert scenery_only.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.SCENERY,))
    )
    assert scenery_only.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.ALL,))
    )
    assert not scenery_only.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.HUMAN,))
    )


def test_classify_rejects_anthropomorphic_cat_false_positive_as_human() -> None:
    """模拟《日常》坂本先生等拟人化大眼黑猫：即使轻量检测器误框 face/head，也不应判为 human。"""
    sakamoto = classify_subject_from_signals(
        detections=[
            SubjectDetection(kind="face", confidence=0.58, bbox=_box()),
            SubjectDetection(kind="head", confidence=0.64, bbox=_box()),
        ],
        tags={
            "cat": 0.96,
            "black_cat": 0.92,
            "no_humans": 0.91,
            "solo": 0.85,
            "looking_at_viewer": 0.80,
            "red_scarf": 0.78,
        },
    )

    assert sakamoto.primary_category is SubjectCategory.ANIMAL
    assert sakamoto.matched_categories == (SubjectCategory.ANIMAL,)
    assert sakamoto.has_front_face is False
    assert sakamoto.front_face_score == pytest.approx(0.0)
    assert not sakamoto.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.HUMAN,))
    )
    assert sakamoto.matches_profile(
        SelectionProfile(subject_categories=(SubjectCategory.ANIMAL,))
    )
    # 误检框应自动重标为 animal，供 --subjects animal --crop-subject 居中裁剪复用
    assert len(sakamoto.detections) == 2
    assert all(det.kind == "animal" for det in sakamoto.detections)


def test_classify_preserves_catgirl_and_human_holding_cat() -> None:
    """验证猫耳娘与少女抱猫（如博士抱坂本）绝不被 no_humans/animal 规则误杀。"""
    catgirl = classify_subject_from_signals(
        detections=[SubjectDetection(kind="face", confidence=0.93, bbox=_box())],
        tags={"1girl": 0.97, "cat_ears": 0.94, "solo": 0.92},
    )
    assert catgirl.primary_category is SubjectCategory.HUMAN
    assert catgirl.matched_categories == (SubjectCategory.HUMAN,)
    assert catgirl.has_front_face is True

    girl_with_cat = classify_subject_from_signals(
        detections=[SubjectDetection(kind="face", confidence=0.91, bbox=_box())],
        tags={"1girl": 0.94, "cat": 0.89, "black_cat": 0.82},
    )
    assert girl_with_cat.primary_category is SubjectCategory.HUMAN
    assert set(girl_with_cat.matched_categories) == {
        SubjectCategory.HUMAN,
        SubjectCategory.ANIMAL,
    }
    assert girl_with_cat.has_front_face is True
