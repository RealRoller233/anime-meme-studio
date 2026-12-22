"""传统 CV 低清便宜质检与帧间运动差分计算的单元测试。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from anime_meme.core.exceptions import ConfigError
from anime_meme.core.vision.models import QualityConfig, QualityRejectReason
from anime_meme.core.vision.quality import (
    compute_frame_motion,
    compute_local_motion,
    evaluate_frame_quality,
    to_eval_gray,
)


def _make_clean_anime_style_frame(width: int = 640, height: int = 360) -> np.ndarray:
    """构造一张类似动漫赛璐璐平涂风格的清晰静态构图（大面积浅色背景 + 锐利线条）。"""
    img = np.full((height, width, 3), (225, 232, 240), dtype=np.uint8)
    # 模拟平静人物轮廓与清晰黑线
    cv2.circle(img, (width // 2, height // 2), 90, (250, 228, 212), thickness=-1)
    cv2.circle(img, (width // 2, height // 2), 90, (25, 25, 30), thickness=3)
    # 眼睛与嘴部简洁线条
    cv2.circle(img, (width // 2 - 32, height // 2 - 12), 10, (40, 45, 80), thickness=-1)
    cv2.circle(img, (width // 2 + 32, height // 2 - 12), 10, (40, 45, 80), thickness=-1)
    cv2.line(
        img,
        (width // 2 - 18, height // 2 + 34),
        (width // 2 + 18, height // 2 + 34),
        (45, 35, 35),
        thickness=3,
    )
    return img


def test_quality_rejects_black_white_flat_and_blurry_frames() -> None:
    """验证黑屏、白屏、纯色及严重模糊帧都能被准确识别并剔除。"""
    black = np.zeros((180, 320, 3), dtype=np.uint8)
    black_res = evaluate_frame_quality(black)
    assert black_res.passed is False
    assert black_res.reject_reason is QualityRejectReason.TOO_DARK

    white = np.full((180, 320, 3), 253, dtype=np.uint8)
    white_res = evaluate_frame_quality(white)
    assert white_res.passed is False
    assert white_res.reject_reason is QualityRejectReason.TOO_BRIGHT

    flat_gray = np.full((180, 320, 3), 120, dtype=np.uint8)
    flat_res = evaluate_frame_quality(flat_gray)
    assert flat_res.passed is False
    assert flat_res.reject_reason is QualityRejectReason.FLAT_COLOR

    # 有一定亮度起伏但极度模糊的画面（如大幅高斯模糊）
    sharp_base = _make_clean_anime_style_frame(320, 180)
    heavy_blur = cv2.GaussianBlur(sharp_base, (51, 51), sigmaX=18.0)
    blur_res = evaluate_frame_quality(heavy_blur)
    assert blur_res.passed is False
    assert blur_res.reject_reason is QualityRejectReason.TOO_BLURRY


def test_quality_preserves_clean_anime_flat_shading_frame() -> None:
    """验证干净的动漫平涂/平静表情构图不会被误判为模糊或纯色。"""
    anime_frame = _make_clean_anime_style_frame(640, 360)
    res = evaluate_frame_quality(anime_frame)

    assert res.passed is True
    assert res.reject_reason is QualityRejectReason.NONE
    assert res.sharpness >= QualityConfig().min_sharpness


def test_compute_frame_motion_distinguishes_static_and_dynamic() -> None:
    """验证静止帧运动得分接近 0，显著位移/突变帧运动得分显著升高。"""
    frame_a = _make_clean_anime_style_frame(320, 180)
    gray_a = to_eval_gray(frame_a, eval_width=320)

    static_score = compute_frame_motion(gray_a, gray_a.copy())
    assert static_score == pytest.approx(0.0)

    frame_b = frame_a.copy()
    cv2.rectangle(frame_b, (20, 20), (300, 160), (20, 30, 220), thickness=-1)
    gray_b = to_eval_gray(frame_b, eval_width=320)

    dynamic_score = compute_frame_motion(gray_a, gray_b)
    assert dynamic_score > 0.2


def test_compute_local_motion_catches_face_turn_on_static_background() -> None:
    """背景 85% 静止而仅局部人脸区域变化时，局部运动得分应远高于全图平均差分。"""
    frame_side = _make_clean_anime_style_frame(320, 180)
    frame_front = frame_side.copy()
    # 仅改变中心约 12% 区域（模拟人物侧脸转正/换表情，背景完全不变）
    cv2.rectangle(frame_front, (125, 55), (195, 130), (30, 30, 60), thickness=-1)
    cv2.circle(frame_front, (148, 82), 8, (250, 250, 250), thickness=-1)
    cv2.circle(frame_front, (172, 82), 8, (250, 250, 250), thickness=-1)

    gray_a = to_eval_gray(frame_side, eval_width=320)
    gray_b = to_eval_gray(frame_front, eval_width=320)

    global_score = compute_frame_motion(gray_a, gray_b)
    local_score = compute_local_motion(gray_a, gray_b, top_ratio=0.15)

    assert global_score < 0.08
    assert local_score > 0.15
    assert local_score > global_score * 3.0


def test_motion_ignores_linear_fade_to_black_and_white() -> None:
    """验证纯全局淡出黑屏或淡出白屏不会触发虚假的高运动得分。"""
    base = _make_clean_anime_style_frame(320, 180)
    faded_dark = np.clip(base.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    faded_white = np.clip(base.astype(np.float32) * 0.45 + 140.0, 0, 255).astype(np.uint8)

    gray_base = to_eval_gray(base, eval_width=320)
    gray_dark = to_eval_gray(faded_dark, eval_width=320)
    gray_white = to_eval_gray(faded_white, eval_width=320)

    # 关闭淡入淡出抑制时原始差分很大；默认开启后结构差分应接近 0
    assert compute_frame_motion(gray_base, gray_dark, ignore_global_fade=False) > 0.3
    assert compute_frame_motion(gray_base, gray_dark, ignore_global_fade=True) < 0.03
    assert compute_local_motion(gray_base, gray_dark, ignore_global_fade=True) < 0.05
    assert compute_frame_motion(gray_base, gray_white, ignore_global_fade=True) < 0.03
    assert compute_local_motion(gray_base, gray_white, ignore_global_fade=True) < 0.05


def test_quality_validation_errors() -> None:
    """验证非法图像形状或非法阈值配置抛出 ConfigError。"""
    with pytest.raises(ConfigError):
        evaluate_frame_quality(np.zeros((100, 100), dtype=np.uint8))

    with pytest.raises(ConfigError):
        QualityConfig(dark_luma_threshold=200.0, bright_luma_threshold=100.0)

    with pytest.raises(ConfigError):
        QualityConfig(eval_width=16)
