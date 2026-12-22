"""传统 CV 低清便宜质检与帧间运动差分计算模块。

在纯 CPU 上以毫秒级开销剔除黑屏、白屏、纯色和极模糊帧，并量化帧间变化强度。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import cv2
import numpy as np

from anime_meme.core.exceptions import ConfigError
from anime_meme.core.vision.models import (
    FrameQualityMetrics,
    QualityConfig,
    QualityRejectReason,
)


def _validate_rgb_image(rgb: np.ndarray) -> np.ndarray:
    """校验输入为非空 3 通道 RGB 图像数组。"""
    if not isinstance(rgb, np.ndarray):
        raise ConfigError(f"输入图像必须为 numpy.ndarray，实际为 {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ConfigError(f"输入图像形状必须为 (H, W, 3)，实际为 {rgb.shape}")
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ConfigError("输入图像宽或高不能为 0")
    return rgb


def to_eval_gray(rgb: np.ndarray, eval_width: int = 320) -> np.ndarray:
    """将 RGB 图像转换为统一评估宽度的灰度图。

    统一缩放到固定宽度可确保不同分辨率（480p / 1080p / 4K）的拉普拉斯清晰度
    具备一致的量纲，同时大幅加速 CPU 计算。

    Args:
        rgb: 输入 RGB 图像数组，形状 ``(H, W, 3)``。
        eval_width: 归一化目标宽度（像素），默认 320。

    Returns:
        np.ndarray: 单通道 ``uint8`` 灰度图。
    """
    valid_rgb = _validate_rgb_image(rgb)
    if isinstance(eval_width, bool) or not isinstance(eval_width, int) or eval_width < 32:
        raise ConfigError(f"eval_width 必须为不小于 32 的整数，当前值: {eval_width!r}")

    if valid_rgb.dtype != np.uint8:
        valid_rgb = np.clip(valid_rgb, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(valid_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    if width == eval_width:
        return gray

    scale = eval_width / width
    target_h = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(gray, (eval_width, target_h), interpolation=interpolation)


def evaluate_frame_quality(
    rgb: np.ndarray,
    config: QualityConfig | None = None,
    *,
    precomputed_gray: np.ndarray | None = None,
) -> FrameQualityMetrics:
    """执行单帧低清便宜质检，判定是否为黑屏、白屏、纯色或极度模糊帧。

    Args:
        rgb: 输入 RGB 图像数组，形状 ``(H, W, 3)``。
        config: 质检阈值配置；为 None 时采用默认动漫友好配置。
        precomputed_gray: 可选预计算的归一化灰度图，避免调用方重复转换。

    Returns:
        FrameQualityMetrics: 亮度均值、标准差、清晰度得分与通过/剔除结果。
    """
    cfg = config if config is not None else QualityConfig()
    if precomputed_gray is not None:
        gray = precomputed_gray
    else:
        gray = to_eval_gray(rgb, eval_width=cfg.eval_width)

    mean_luma = float(gray.mean())
    luma_std = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    bright_low_contrast_limit = max(cfg.flat_std_threshold * 2.0, 18.0)

    if mean_luma <= cfg.dark_luma_threshold:
        reject_reason = QualityRejectReason.TOO_DARK
    elif mean_luma >= 252.0 or (
        mean_luma >= cfg.bright_luma_threshold and luma_std < bright_low_contrast_limit
    ):
        reject_reason = QualityRejectReason.TOO_BRIGHT
    elif luma_std < cfg.flat_std_threshold:
        reject_reason = QualityRejectReason.FLAT_COLOR
    elif sharpness < cfg.min_sharpness:
        reject_reason = QualityRejectReason.TOO_BLURRY
    else:
        reject_reason = QualityRejectReason.NONE

    return FrameQualityMetrics(
        mean_luma=mean_luma,
        luma_std=luma_std,
        sharpness=sharpness,
        passed=(reject_reason is QualityRejectReason.NONE),
        reject_reason=reject_reason,
    )


def _align_luma_contrast(
    ref_gray: np.ndarray,
    target_gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将 target_gray 的全局亮度均值与对比度（标准差）线性对齐到 ref_gray。

    用于剥离淡入黑屏、淡出白屏等全局线性光暗渐变，使后续差分仅反映真实的
    画面空间结构与主体动作变化；限制增益区间 [0.2, 5.0] 以避免暗部噪点被过度放大。
    """
    ref = ref_gray.astype(np.float32)
    tgt = target_gray.astype(np.float32)
    ref_mean, tgt_mean = float(ref.mean()), float(tgt.mean())
    ref_std, tgt_std = float(ref.std()), float(tgt.std())

    if ref_std < 3.0 or tgt_std < 3.0:
        aligned_tgt = np.clip(tgt - tgt_mean + ref_mean, 0.0, 255.0)
        return ref, aligned_tgt

    gain = float(np.clip(ref_std / tgt_std, 0.2, 5.0))
    aligned_tgt = np.clip((tgt - tgt_mean) * gain + ref_mean, 0.0, 255.0)
    return ref, aligned_tgt


def compute_frame_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    ignore_global_fade: bool = True,
) -> float:
    """计算两帧低清灰度图之间的归一化平均绝对运动差分强度（0.0 ~ 1.0）。

    Args:
        prev_gray: 上一有效帧的二维灰度数组。
        curr_gray: 当前帧的二维灰度数组。
        ignore_global_fade: 是否先对齐全局亮度与对比度以消除淡入/淡出假运动，默认 True。

    Returns:
        float: 归一化运动强度；完全静止或纯淡入淡出接近 0.0，结构/动作剧烈变化时显著增大。
    """
    if prev_gray.ndim != 2 or curr_gray.ndim != 2:
        raise ConfigError("compute_frame_motion 仅接受二维灰度图像数组")

    if prev_gray.shape != curr_gray.shape:
        target_h, target_w = curr_gray.shape
        prev_gray = cv2.resize(
            prev_gray, (target_w, target_h), interpolation=cv2.INTER_AREA
        )

    if ignore_global_fade:
        ref, aligned_curr = _align_luma_contrast(prev_gray, curr_gray)
        aligned_diff = float(np.abs(ref - aligned_curr).mean() / 255.0)
        # 仅当线性亮暗对齐后全图结构高度一致（纯淡入/淡出）时，以结构残差抑制假运动
        if aligned_diff < 0.06:
            return aligned_diff

    diff = cv2.absdiff(prev_gray, curr_gray)
    return float(diff.mean() / 255.0)


def compute_local_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    top_ratio: float = 0.15,
    ignore_global_fade: bool = True,
) -> float:
    """计算两帧之间变化最剧烈的 Top-K% 局部区域归一化运动强度（0.0 ~ 1.0）。

    在动漫静态背景（占画面 70%~85%）下，人物转头、睁眼或切换表情往往无法显著拉高
    全图均值；本函数使用 O(N) ``np.partition`` 提取变化最大的局部区域均值，
    并默认先对齐全局亮度与对比度以屏蔽淡入/淡出转场的假峰值。

    Args:
        prev_gray: 上一有效帧的二维灰度数组。
        curr_gray: 当前帧的二维灰度数组。
        top_ratio: 统计变化最大像素的占比（0.01 ~ 0.5，默认 0.15）。
        ignore_global_fade: 是否先对齐全局亮度与对比度以消除淡入/淡出假运动，默认 True。

    Returns:
        float: 局部高变化区归一化平均差分强度（0.0 ~ 1.0）。
    """
    if prev_gray.ndim != 2 or curr_gray.ndim != 2:
        raise ConfigError("compute_local_motion 仅接受二维灰度图像数组")
    if isinstance(top_ratio, bool) or not isinstance(top_ratio, (int, float)):
        raise ConfigError("top_ratio 必须为数字")
    ratio = float(top_ratio)
    if ratio < 0.01 or ratio > 0.5:
        raise ConfigError(f"top_ratio 必须在 [0.01, 0.5] 范围内，当前值: {top_ratio!r}")

    if prev_gray.shape != curr_gray.shape:
        target_h, target_w = curr_gray.shape
        prev_gray = cv2.resize(
            prev_gray, (target_w, target_h), interpolation=cv2.INTER_AREA
        )

    if ignore_global_fade:
        ref, aligned_curr = _align_luma_contrast(prev_gray, curr_gray)
        aligned_flat = np.abs(ref - aligned_curr).ravel()
        total_pixels = aligned_flat.size
        if total_pixels == 0:
            return 0.0
        top_k = max(1, int(round(total_pixels * ratio)))
        if top_k >= total_pixels:
            aligned_local = float(aligned_flat.mean() / 255.0)
        else:
            split_idx = total_pixels - top_k
            aligned_local = float(np.partition(aligned_flat, split_idx)[split_idx:].mean() / 255.0)
        if aligned_local < 0.08:
            return aligned_local

    diff = cv2.absdiff(prev_gray, curr_gray).ravel()
    total_pixels = diff.size
    if total_pixels == 0:
        return 0.0

    top_k = max(1, int(round(total_pixels * ratio)))
    if top_k >= total_pixels:
        return float(diff.mean() / 255.0)

    split_idx = total_pixels - top_k
    top_values = np.partition(diff, split_idx)[split_idx:]
    return float(top_values.mean() / 255.0)
