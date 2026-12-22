"""基于 SHA-256 与 64 位 DCT 感知哈希（pHash）的零 AI 粗去重模块。

第一级通过 SHA-256 在 O(1) 时间内瞬间过滤像素完全一致的帧；
第二级通过 OpenCV ``cv2.dct`` 计算 64 位感知哈希并用汉明距离衡量视觉相似度，
兼顾抗压缩噪点能力与极低内存占用（仅保存哈希指纹，不缓存图像数组）。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

from anime_meme.core.config import SelectionProfile
from anime_meme.core.dedup.models import DedupReason, DedupResult, ImageFingerprint
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)

PHASH_BITS = 64
_PHASH_DCT_SIZE = 32
_PHASH_LOW_FREQ_SIZE = 8
_LOCAL_DIFF_THUMB_SIZE = 64
_LOCAL_DIFF_TOP_RATIO = 0.05


def _compute_tiny_gray_thumb(arr: np.ndarray) -> np.ndarray:
    """生成 64x64 极小灰度缩略图（仅 4 KB），用于 pHash 命中时的局部差分保护。"""
    if arr.shape[2] == 4:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    else:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return cv2.resize(
        gray,
        (_LOCAL_DIFF_THUMB_SIZE, _LOCAL_DIFF_THUMB_SIZE),
        interpolation=cv2.INTER_AREA,
    )


def _compute_local_change_score(thumb_a: np.ndarray, thumb_b: np.ndarray) -> float:
    """计算两张 64x64 缩略图对齐全局亮度与对比度后的 Top-5% 局部绝对差分（0.0 ~ 1.0）。

    先对齐均值与标准差，可消除淡入/淡出（乘性变暗或变白）造成的虚假局部差分，
    同时敏锐保留背景不变时的局部转头/五官表情变化。
    """
    a = thumb_a.astype(np.float32)
    b = thumb_b.astype(np.float32)
    a_mean, b_mean = float(a.mean()), float(b.mean())
    a_std, b_std = float(a.std()), float(b.std())

    if a_std < 3.0 or b_std < 3.0:
        b_aligned = np.clip(b - b_mean + a_mean, 0.0, 255.0)
    else:
        gain = float(np.clip(a_std / b_std, 0.2, 5.0))
        b_aligned = np.clip((b - b_mean) * gain + a_mean, 0.0, 255.0)

    diff = np.abs(a - b_aligned).ravel()
    top_k = max(1, int(round(diff.size * _LOCAL_DIFF_TOP_RATIO)))
    split_idx = diff.size - top_k
    top_vals = np.partition(diff, split_idx)[split_idx:]
    return float(min(1.0, top_vals.mean() / 255.0))


def _normalize_image_array(image: np.ndarray) -> np.ndarray:
    """校验并返回连续存储的 uint8 RGB/RGBA 图像数组。"""
    if not isinstance(image, np.ndarray):
        raise ConfigError(f"输入图像必须为 numpy.ndarray，实际为 {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ConfigError(
            f"输入图像形状必须为 (H, W, 3) 或 (H, W, 4)，实际为 {image.shape}"
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ConfigError("输入图像宽或高不能为 0")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def compute_sha256(image: np.ndarray) -> str:
    """计算图像尺寸与像素字节的精确 SHA-256 摘要。

    Args:
        image: RGB 或 RGBA 图像数组。

    Returns:
        str: 64 字符小写十六进制 SHA-256 摘要。
    """
    arr = _normalize_image_array(image)
    h, w, c = arr.shape
    hasher = hashlib.sha256()
    hasher.update(f"{h}x{w}x{c}:".encode("ascii"))
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def compute_phash(image: np.ndarray) -> int:
    """基于 32x32 灰度 2D DCT 低频系数计算标准 64 位感知哈希（pHash）。

    阈值采用去除直流分量 ``(0, 0)`` 后其余 63 个低频交流系数的中位数，
    对整体亮度微调、轻度缩放与视频压缩噪点具备良好鲁棒性。

    Args:
        image: RGB 或 RGBA 图像数组。

    Returns:
        int: 64 位无符号感知哈希整数。
    """
    arr = _normalize_image_array(image)
    if arr.shape[2] == 4:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    else:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    resized = cv2.resize(
        gray,
        (_PHASH_DCT_SIZE, _PHASH_DCT_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    dct_matrix = cv2.dct(resized.astype(np.float32))
    low_freq = dct_matrix[:_PHASH_LOW_FREQ_SIZE, :_PHASH_LOW_FREQ_SIZE].flatten()

    # 跳过直流分量 (0, 0)，提升对整体曝光/亮度偏移的抗干扰能力
    ac_median = float(np.median(low_freq[1:]))

    bits = 0
    for val in low_freq:
        bits = (bits << 1) | (1 if float(val) > ac_median else 0)
    return bits


def phash_distance(hash_a: int, hash_b: int) -> int:
    """计算两个 64 位感知哈希之间的汉明距离（不同二进制位的个数，0~64）。"""
    if (
        isinstance(hash_a, bool)
        or isinstance(hash_b, bool)
        or not isinstance(hash_a, int)
        or not isinstance(hash_b, int)
    ):
        raise ConfigError("感知哈希必须为整数类型")
    if hash_a < 0 or hash_b < 0 or hash_a >= (1 << PHASH_BITS) or hash_b >= (1 << PHASH_BITS):
        raise ConfigError("感知哈希超出 64 位无符号整数范围")
    return (hash_a ^ hash_b).bit_count()


def phash_similarity(hash_a: int, hash_b: int) -> float:
    """将两个 64 位感知哈希的汉明距离换算为归一化相似度（0.0 ~ 1.0）。"""
    return 1.0 - (phash_distance(hash_a, hash_b) / PHASH_BITS)


def compute_fingerprint(image: np.ndarray) -> ImageFingerprint:
    """一次性计算图像的 SHA-256 与 64 位 pHash 轻量指纹。"""
    arr = _normalize_image_array(image)
    return ImageFingerprint(
        sha256=compute_sha256(arr),
        phash=compute_phash(arr),
    )


class CoarseDeduplicator:
    """两级轻量图像粗去重器（SHA-256 精确去重 + 64 位 pHash 近似去重）。

    支持可选的局部差分保护（默认开启）：当全图 pHash 相似但局部主体（如人物转头、
    换表情）发生明显变化时放行保留，避免同一背景下的正脸被侧脸误去重。
    内部仅维护轻量的哈希指纹与 64x64 极小灰度缩略图，可安全用于长视频流式处理。
    """

    def __init__(
        self,
        similarity_threshold: float = 0.90,
        *,
        local_diff_protect_threshold: float | None = 0.14,
    ) -> None:
        if isinstance(similarity_threshold, bool) or not isinstance(
            similarity_threshold, (int, float)
        ):
            raise ConfigError(
                f"similarity_threshold 必须为数字，实际为 {type(similarity_threshold).__name__}"
            )
        threshold = float(similarity_threshold)
        if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
            raise ConfigError(
                f"similarity_threshold 必须在 [0.0, 1.0] 范围内，当前值: {similarity_threshold!r}"
            )

        parsed_protect: float | None = None
        if local_diff_protect_threshold is not None:
            if isinstance(local_diff_protect_threshold, bool) or not isinstance(
                local_diff_protect_threshold, (int, float)
            ):
                raise ConfigError(
                    "local_diff_protect_threshold 必须为数字或 None"
                )
            protect_val = float(local_diff_protect_threshold)
            if not math.isfinite(protect_val) or protect_val <= 0.0 or protect_val > 1.0:
                raise ConfigError(
                    "local_diff_protect_threshold 必须在 (0.0, 1.0] 范围内"
                )
            parsed_protect = protect_val

        self._similarity_threshold = threshold
        self._local_diff_protect_threshold = parsed_protect
        self._sha256_index: dict[str, tuple[str, int]] = {}
        self._phash_entries: list[tuple[str, int, np.ndarray | None]] = []

    @classmethod
    def from_selection_profile(cls, profile: SelectionProfile) -> CoarseDeduplicator:
        """根据 ``SelectionProfile.dedup_threshold`` 创建粗去重器实例。"""
        if not isinstance(profile, SelectionProfile):
            raise ConfigError("profile 必须为 SelectionProfile 实例")
        return cls(similarity_threshold=profile.dedup_threshold)

    @property
    def similarity_threshold(self) -> float:
        """返回当前的感知哈希去重相似度阈值。"""
        return self._similarity_threshold

    @property
    def unique_count(self) -> int:
        """返回当前已保留的唯一图像数量。"""
        return len(self._phash_entries)

    def reset(self) -> None:
        """清空所有已记录的哈希指纹。"""
        self._sha256_index.clear()
        self._phash_entries.clear()

    def check_and_add(self, item_id: str, image: np.ndarray) -> DedupResult:
        """检查候选图像是否与历史已保留图像重复；若唯一则登记指纹。

        Args:
            item_id: 候选帧的唯一标识（如 ``"scene0_f00012"``）。
            image: 候选 RGB 或 RGBA 图像数组。

        Returns:
            DedupResult: 去重判定结果与轻量指纹。

        Raises:
            ConfigError: ``item_id`` 非法或图像数组格式无效时抛出。
        """
        if not isinstance(item_id, str) or not item_id.strip():
            raise ConfigError("item_id 必须为非空字符串")

        arr = _normalize_image_array(image)
        sha256_digest = compute_sha256(arr)

        # 第一级：O(1) SHA-256 精确命中，直接复用已记录的 pHash 跳过 DCT 计算
        if sha256_digest in self._sha256_index:
            matched_id, cached_phash = self._sha256_index[sha256_digest]
            fingerprint = ImageFingerprint(sha256=sha256_digest, phash=cached_phash)
            logger.debug("粗去重精确命中 SHA-256: %s -> %s", item_id, matched_id)
            return DedupResult(
                is_duplicate=True,
                reason=DedupReason.EXACT_SHA256,
                matched_id=matched_id,
                similarity=1.0,
                hamming_distance=0,
                fingerprint=fingerprint,
            )

        # 第二级：64 位 pHash 近似匹配（带可选局部变化差分保护）
        current_phash = compute_phash(arr)
        current_thumb = (
            _compute_tiny_gray_thumb(arr)
            if self._local_diff_protect_threshold is not None
            else None
        )
        fingerprint = ImageFingerprint(sha256=sha256_digest, phash=current_phash)

        best_matched_id: str | None = None
        best_distance: int | None = None
        best_similarity = 0.0
        best_thumb: np.ndarray | None = None

        for existing_id, existing_phash, existing_thumb in self._phash_entries:
            dist = (current_phash ^ existing_phash).bit_count()
            sim = 1.0 - (dist / PHASH_BITS)
            if best_distance is None or dist < best_distance:
                best_distance = dist
                best_matched_id = existing_id
                best_similarity = sim
                best_thumb = existing_thumb
                if dist == 0:
                    break

        if best_distance is not None and best_similarity >= self._similarity_threshold:
            protected_by_local_diff = False
            if (
                self._local_diff_protect_threshold is not None
                and current_thumb is not None
                and best_thumb is not None
            ):
                local_diff = _compute_local_change_score(best_thumb, current_thumb)
                if local_diff >= self._local_diff_protect_threshold:
                    protected_by_local_diff = True
                    logger.debug(
                        "粗去重局部差分保护放行: %s vs %s (phash_sim=%.3f, local_diff=%.3f)",
                        item_id,
                        best_matched_id,
                        best_similarity,
                        local_diff,
                    )

            if not protected_by_local_diff:
                logger.debug(
                    "粗去重感知哈希命中 pHash: %s -> %s (sim=%.3f, dist=%d)",
                    item_id,
                    best_matched_id,
                    best_similarity,
                    best_distance,
                )
                return DedupResult(
                    is_duplicate=True,
                    reason=DedupReason.PERCEPTUAL_PHASH,
                    matched_id=best_matched_id,
                    similarity=best_similarity,
                    hamming_distance=best_distance,
                    fingerprint=fingerprint,
                )

        self._sha256_index[sha256_digest] = (item_id, current_phash)
        self._phash_entries.append((item_id, current_phash, current_thumb))
        return DedupResult(
            is_duplicate=False,
            reason=DedupReason.UNIQUE,
            matched_id=None,
            similarity=best_similarity,
            hamming_distance=best_distance,
            fingerprint=fingerprint,
        )
