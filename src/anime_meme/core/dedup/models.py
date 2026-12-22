"""图像粗去重模块的核心数据结构。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DedupReason(str, Enum):
    """粗去重判定结果原因。"""

    UNIQUE = "unique"
    EXACT_SHA256 = "exact_sha256"
    PERCEPTUAL_PHASH = "perceptual_phash"


@dataclass(frozen=True)
class ImageFingerprint:
    """单张图像的轻量哈希指纹（用于低内存去重索引，不保留原图）。

    Attributes:
        sha256: 像素字节级 SHA-256 十六进制摘要（64 字符）。
        phash: 基于 DCT 低频系数的 64 位感知哈希整数。
    """

    sha256: str
    phash: int

    @property
    def phash_hex(self) -> str:
        """返回 16 位定长十六进制字符串形式的感知哈希。"""
        return f"{self.phash:016x}"


@dataclass(frozen=True)
class DedupResult:
    """单张候选图像经过粗去重检查后的判定结果。

    Attributes:
        is_duplicate: 是否判定为重复帧。
        reason: 判定原因（唯一 / 精确哈希命中 / 感知哈希近似命中）。
        matched_id: 若重复，指向已入库的代表项 ID；唯一时为 None。
        similarity: 与最接近历史项的归一化相似度（0.0 ~ 1.0）。
        hamming_distance: pHash 汉明距离（0 ~ 64）；首个入库项无比较对象时为 None。
        fingerprint: 当前图像的轻量哈希指纹。
    """

    is_duplicate: bool
    reason: DedupReason
    matched_id: str | None
    similarity: float
    hamming_distance: int | None
    fingerprint: ImageFingerprint
