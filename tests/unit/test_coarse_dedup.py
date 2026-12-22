"""粗去重模块（SHA-256 + 64 位 pHash）的单元测试。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from anime_meme.core.config import SelectionProfile
from anime_meme.core.dedup.coarse import (
    CoarseDeduplicator,
    compute_phash,
    compute_sha256,
    phash_distance,
    phash_similarity,
)
from anime_meme.core.dedup.models import DedupReason
from anime_meme.core.exceptions import ConfigError


def _make_scene_image(variant: str = "a") -> np.ndarray:
    """构造具有清晰视觉结构的合成动漫风格测试图。"""
    img = np.full((180, 320, 3), (225, 232, 240), dtype=np.uint8)
    if variant == "a":
        cv2.circle(img, (110, 90), 55, (250, 220, 200), thickness=-1)
        cv2.circle(img, (110, 90), 55, (20, 20, 25), thickness=3)
        cv2.rectangle(img, (200, 30), (300, 150), (45, 90, 200), thickness=-1)
    else:
        # 构图完全不同的场景：深色背景 + 亮黄斜条与右下角大圆
        img[:, :] = (25, 35, 70)
        cv2.line(img, (0, 179), (319, 0), (245, 220, 40), thickness=24)
        cv2.circle(img, (240, 130), 45, (230, 60, 80), thickness=-1)
    return img


def test_coarse_dedup_exact_perceptual_and_unique_flow() -> None:
    """验证精确去重、轻微扰动感知哈希去重以及不同构图保留逻辑。"""
    dedup = CoarseDeduplicator(similarity_threshold=0.90)

    img_a = _make_scene_image("a")
    first = dedup.check_and_add("frame_001", img_a)
    assert first.is_duplicate is False
    assert first.reason is DedupReason.UNIQUE
    assert first.matched_id is None
    assert len(first.fingerprint.sha256) == 64
    assert len(first.fingerprint.phash_hex) == 16
    assert dedup.unique_count == 1

    # 1. 完全相同图像：命中 SHA-256 精确去重
    exact = dedup.check_and_add("frame_002", img_a.copy())
    assert exact.is_duplicate is True
    assert exact.reason is DedupReason.EXACT_SHA256
    assert exact.matched_id == "frame_001"
    assert exact.similarity == pytest.approx(1.0)
    assert exact.hamming_distance == 0
    assert dedup.unique_count == 1

    # 2. 轻微亮度偏移 + 轻微压缩扰动：SHA-256 不同，但 pHash 命中近似去重
    perturbed = np.clip(img_a.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    perturbed[0:2, 0:2] = (10, 10, 10)
    assert compute_sha256(perturbed) != compute_sha256(img_a)
    near_dup = dedup.check_and_add("frame_003", perturbed)
    assert near_dup.is_duplicate is True
    assert near_dup.reason is DedupReason.PERCEPTUAL_PHASH
    assert near_dup.matched_id == "frame_001"
    assert near_dup.similarity >= 0.90
    assert dedup.unique_count == 1

    # 3. 构图截然不同的画面：应保留为 UNIQUE
    img_b = _make_scene_image("b")
    unique_b = dedup.check_and_add("frame_004", img_b)
    assert unique_b.is_duplicate is False
    assert unique_b.reason is DedupReason.UNIQUE
    assert dedup.unique_count == 2


def test_phash_distance_similarity_and_profile_integration() -> None:
    """验证汉明距离换算与 SelectionProfile.dedup_threshold 联动。"""
    img_a = _make_scene_image("a")
    img_b = _make_scene_image("b")

    h_a = compute_phash(img_a)
    h_b = compute_phash(img_b)
    assert phash_distance(h_a, h_a) == 0
    assert phash_similarity(h_a, h_a) == pytest.approx(1.0)
    assert phash_distance(h_a, h_b) > 6
    assert phash_similarity(h_a, h_b) < 0.90

    profile = SelectionProfile(dedup_threshold=0.85)
    dedup = CoarseDeduplicator.from_selection_profile(profile)
    assert dedup.similarity_threshold == pytest.approx(0.85)
    dedup.check_and_add("f1", img_a)
    assert dedup.unique_count == 1
    dedup.reset()
    assert dedup.unique_count == 0


def test_coarse_dedup_local_diff_protects_face_change_on_same_background() -> None:
    """验证同一复杂背景下仅人物脸部五官发生明显变化时，局部差分保护能防止全图 pHash 误杀。"""
    # 构造强低频结构背景（主导全图 8x8 DCT），模拟真实番剧同一场景
    bg_side = np.zeros((180, 320, 3), dtype=np.uint8)
    bg_side[:, :160] = (40, 60, 140)
    bg_side[:, 160:] = (220, 210, 180)
    bg_side[90:, :] = np.clip(bg_side[90:, :].astype(np.int16) - 30, 0, 255).astype(np.uint8)
    # 脸部轮廓（占画面约 8%）
    cv2.circle(bg_side, (160, 90), 32, (248, 224, 210), thickness=-1)
    cv2.circle(bg_side, (160, 90), 32, (30, 30, 35), thickness=2)
    # 原始：闭眼微抿嘴
    cv2.line(bg_side, (145, 84), (155, 84), (40, 40, 40), thickness=2)
    cv2.line(bg_side, (165, 84), (175, 84), (40, 40, 40), thickness=2)

    bg_front = bg_side.copy()
    # 同背景同脸部轮廓，仅脸部内部切换为大睁眼+张大嘴的明显正面表情
    cv2.circle(bg_front, (149, 82), 8, (15, 15, 25), thickness=-1)
    cv2.circle(bg_front, (171, 82), 8, (15, 15, 25), thickness=-1)
    cv2.ellipse(bg_front, (160, 105), (14, 10), 0, 0, 360, (25, 20, 35), thickness=-1)

    # 关闭局部差分保护时，背景主导的全图 pHash 会把正脸误判为重复
    unprotected = CoarseDeduplicator(
        similarity_threshold=0.80,
        local_diff_protect_threshold=None,
    )
    unprotected.check_and_add("side", bg_side)
    dropped = unprotected.check_and_add("front", bg_front)
    assert dropped.is_duplicate is True
    assert dropped.reason is DedupReason.PERCEPTUAL_PHASH

    # 开启局部差分保护后，同一背景下脸部局部明显变化应被放行保留
    protected = CoarseDeduplicator(
        similarity_threshold=0.80,
        local_diff_protect_threshold=0.14,
    )
    protected.check_and_add("side", bg_side)
    kept = protected.check_and_add("front", bg_front)
    assert kept.is_duplicate is False
    assert kept.reason is DedupReason.UNIQUE
    assert protected.unique_count == 2


def test_coarse_dedup_merges_fade_to_black_and_fade_to_white_frames() -> None:
    """验证同一画面线性淡出变黑/变白时不会被局部差分保护误放行，应合并去重。"""
    dedup = CoarseDeduplicator(
        similarity_threshold=0.90,
        local_diff_protect_threshold=0.14,
    )
    base = _make_scene_image("a")
    faded_dark = np.clip(base.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
    faded_white = np.clip(base.astype(np.float32) * 0.4 + 150.0, 0, 255).astype(np.uint8)

    assert dedup.check_and_add("orig", base).is_duplicate is False
    dark_res = dedup.check_and_add("fade_dark", faded_dark)
    white_res = dedup.check_and_add("fade_white", faded_white)

    assert dark_res.is_duplicate is True
    assert dark_res.reason is DedupReason.PERCEPTUAL_PHASH
    assert white_res.is_duplicate is True
    assert white_res.reason is DedupReason.PERCEPTUAL_PHASH
    assert dedup.unique_count == 1


def test_coarse_dedup_invalid_inputs() -> None:
    """验证非法阈值、空标识或非法图像数组抛出 ConfigError。"""
    with pytest.raises(ConfigError):
        CoarseDeduplicator(similarity_threshold=1.5)
    with pytest.raises(ConfigError):
        CoarseDeduplicator(similarity_threshold=True)  # type: ignore[arg-type]

    dedup = CoarseDeduplicator()
    with pytest.raises(ConfigError):
        dedup.check_and_add("", _make_scene_image("a"))
    with pytest.raises(ConfigError):
        dedup.check_and_add("f1", np.zeros((100, 100), dtype=np.uint8))
