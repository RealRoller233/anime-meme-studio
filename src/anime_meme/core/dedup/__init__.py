"""图像粗去重子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.dedup.coarse import (
    PHASH_BITS,
    CoarseDeduplicator,
    compute_fingerprint,
    compute_phash,
    compute_sha256,
    phash_distance,
    phash_similarity,
)
from anime_meme.core.dedup.models import DedupReason, DedupResult, ImageFingerprint

__all__ = [
    "CoarseDeduplicator",
    "DedupReason",
    "DedupResult",
    "ImageFingerprint",
    "PHASH_BITS",
    "compute_fingerprint",
    "compute_phash",
    "compute_sha256",
    "phash_distance",
    "phash_similarity",
]
