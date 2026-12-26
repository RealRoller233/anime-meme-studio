"""基于 CCIP ONNX 的动漫角色特征提取与纯 NumPy 凝聚层次聚类模块。

适配开源模型 ``deepghs/ccip_onnx``（``ccip-caformer-24-randaug-pruned``，OpenRAIL）：
- 输入单人动漫裁剪图（384×384 ImageNet 标准化），输出 768 维角色特征向量；
- 优先使用配套 ``model_metrics.onnx`` 计算校准距离矩阵（推荐阈值 ``0.1785``），
  缺失时自动回退 L2 余弦距离；
- 使用纯 NumPy 实现平均连接凝聚层次聚类（UPGMA），零 ``scikit-learn`` 额外依赖，
  Windows / Linux / macOS 全平台 CPU/GPU 通用。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import cv2
import numpy as np

from anime_meme.core.anime_ai.detectors import OnnxRunnerProtocol
from anime_meme.core.anime_ai.registry import ModelManager
from anime_meme.core.anime_ai.runtime import (
    OnnxSessionWrapper,
    session_supports_dynamic_batch,
)
from anime_meme.core.config import DevicePreference
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)

CCIP_DEFAULT_INPUT_SIZE = 384
CCIP_DEFAULT_THRESHOLD = 0.1785
CCIP_COSINE_DEFAULT_THRESHOLD = 0.35

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CharacterFeatureExtractorProtocol(Protocol):
    """动漫角色特征提取与距离度量统一协议（便于单元测试注入 Mock）。"""

    @property
    def default_threshold(self) -> float: ...

    def extract_embedding(self, rgb: np.ndarray) -> np.ndarray: ...

    def compute_distance_matrix(self, embeddings: np.ndarray) -> np.ndarray: ...


def preprocess_ccip_image(
    rgb: np.ndarray,
    *,
    target_size: int = CCIP_DEFAULT_INPUT_SIZE,
) -> np.ndarray:
    """将单人动漫 RGB/RGBA 裁剪图预处理为 CCIP ONNX 输入张量 ``(1, 3, H, W)``。"""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
        raise ConfigError("CCIP 预处理输入必须为形状 (H, W, 3) 或 (H, W, 4) 的图像数组")
    if target_size < 32:
        raise ConfigError(f"CCIP target_size 过小: {target_size}")

    src_rgb = rgb[:, :, :3] if rgb.shape[2] == 4 else rgb
    h, w = src_rgb.shape[:2]
    interp = cv2.INTER_AREA if (h > target_size or w > target_size) else cv2.INTER_LINEAR
    resized = cv2.resize(src_rgb, (target_size, target_size), interpolation=interp)

    arr = resized.astype(np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw, dtype=np.float32)


def compute_cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """计算特征向量矩阵 ``(N, D)`` 的两两 L2 余弦距离矩阵 ``(N, N)``（范围 ``[0.0, 2.0]``）。"""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ConfigError(f"embeddings 必须为二维数组 (N, D)，实际形状: {arr.shape}")
    n = arr.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float32)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    unit = arr / safe_norms
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float32)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return dist


class CcipOnnxExtractor:
    """基于 ONNX Runtime 的 CCIP 动漫角色特征提取器。"""

    def __init__(
        self,
        feat_session: OnnxRunnerProtocol,
        *,
        metrics_session: OnnxRunnerProtocol | None = None,
        input_size: int = CCIP_DEFAULT_INPUT_SIZE,
    ) -> None:
        self._feat_session = feat_session
        self._metrics_session = metrics_session
        self._input_size = input_size
        self._dynamic_batch = session_supports_dynamic_batch(feat_session)

    @property
    def default_threshold(self) -> float:
        """返回与当前度量模式匹配的推荐同角色判定距离阈值。"""
        return (
            CCIP_DEFAULT_THRESHOLD
            if self._metrics_session is not None
            else CCIP_COSINE_DEFAULT_THRESHOLD
        )

    @classmethod
    def from_model_manager(
        cls,
        manager: ModelManager,
        *,
        device_preference: DevicePreference | str = DevicePreference.AUTO,
    ) -> CcipOnnxExtractor:
        """从本地 ``models/ccip/`` 加载 CCIP 特征与度量 ONNX 模型。"""
        feat_path = manager.get_model_file("ccip", "model_feat.onnx")
        feat_sess = OnnxSessionWrapper(feat_path, device_preference=device_preference)

        metrics_sess: OnnxSessionWrapper | None = None
        metrics_path = manager.local_file_paths("ccip").get("model_metrics.onnx")
        if metrics_path is not None and metrics_path.exists() and metrics_path.is_file():
            metrics_sess = OnnxSessionWrapper(
                metrics_path, device_preference=device_preference
            )
        else:
            logger.info("未检测到 model_metrics.onnx，将使用 L2 余弦距离进行角色聚类。")

        return cls(feat_sess, metrics_session=metrics_sess)

    def extract_embedding(self, rgb: np.ndarray) -> np.ndarray:
        """提取单张单人角色裁剪图的 1-D ``float32`` 特征向量。"""
        blob = preprocess_ccip_image(rgb, target_size=self._input_size)
        input_name = self._feat_session.input_names[0]
        outputs = self._feat_session.run({input_name: blob})
        feat = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        return np.ascontiguousarray(feat, dtype=np.float32)

    def extract_embeddings_batch(
        self,
        rgbs: Sequence[np.ndarray],
        *,
        batch_size: int = 8,
    ) -> list[np.ndarray]:
        """微批提取多张角色裁剪图特征向量；不支持动态 Batch 时自动退回逐张提取。"""
        n = len(rgbs)
        if n == 0:
            return []
        if n == 1 or not self._dynamic_batch or batch_size <= 1:
            return [self.extract_embedding(rgb) for rgb in rgbs]

        results: list[np.ndarray] = []
        input_name = self._feat_session.input_names[0]
        step = max(1, int(batch_size))

        for start in range(0, n, step):
            chunk = rgbs[start : start + step]
            if len(chunk) == 1:
                results.append(self.extract_embedding(chunk[0]))
                continue
            blobs = [
                preprocess_ccip_image(rgb, target_size=self._input_size)[0]
                for rgb in chunk
            ]
            batch_blob = np.ascontiguousarray(np.stack(blobs, axis=0), dtype=np.float32)
            try:
                outputs = self._feat_session.run({input_name: batch_blob})
                batch_feats = np.asarray(outputs[0], dtype=np.float32)
                if batch_feats.ndim < 2 or batch_feats.shape[0] != len(chunk):
                    raise ValueError(f"非预期的 CCIP 批输出形状: {batch_feats.shape}")
            except Exception as exc:
                logger.info("CCIP 特征模型不支持批输入 (%s)，自动降级为单图提取。", exc)
                self._dynamic_batch = False
                for rgb in chunk:
                    results.append(self.extract_embedding(rgb))
                continue

            for idx in range(len(chunk)):
                vec = batch_feats[idx].reshape(-1)
                results.append(np.ascontiguousarray(vec, dtype=np.float32))
        return results

    def compute_distance_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """计算 ``(N, D)`` 批量特征向量的 ``(N, N)`` 对称角色距离矩阵。"""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ConfigError(f"embeddings 必须为二维数组 (N, D)，实际形状: {arr.shape}")
        n = arr.shape[0]
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32)
        if n == 1:
            return np.zeros((1, 1), dtype=np.float32)

        if self._metrics_session is None:
            return compute_cosine_distance_matrix(arr)

        in_names = self._metrics_session.input_names
        if len(in_names) == 1:
            outputs = self._metrics_session.run({in_names[0]: arr})
            raw = np.asarray(outputs[0], dtype=np.float32)
            if raw.shape == (n, n):
                dist = np.clip(0.5 * (raw + raw.T), 0.0, 10.0)
                np.fill_diagonal(dist, 0.0)
                return dist
        elif len(in_names) >= 2:
            # 兼容双输入成对度量模型 (feat_a, feat_b) -> distance
            dist = np.zeros((n, n), dtype=np.float32)
            for i in range(n):
                for j in range(i + 1, n):
                    out = self._metrics_session.run(
                        {
                            in_names[0]: arr[i : i + 1],
                            in_names[1]: arr[j : j + 1],
                        }
                    )
                    val = float(np.asarray(out[0], dtype=np.float32).reshape(-1)[0])
                    dist[i, j] = dist[j, i] = max(0.0, val)
            return dist

        logger.warning("model_metrics.onnx 输出形态非常规，自动回退 L2 余弦距离。")
        return compute_cosine_distance_matrix(arr)


def cluster_character_embeddings(
    distance_matrix: np.ndarray,
    *,
    threshold: float = CCIP_DEFAULT_THRESHOLD,
    min_cluster_size: int = 2,
) -> list[list[int]]:
    """基于纯 NumPy 的平均连接凝聚层次聚类（UPGMA），输出按人数降序排列的角色簇。

    Args:
        distance_matrix: ``(N, N)`` 非负对称角色距离矩阵。
        threshold: 允许合并两个簇的最大平均距离阈值（越小越严格）。
        min_cluster_size: 保留为独立角色簇所需的最小样本数（默认 2，过滤孤立路人帧）。

    Returns:
        list[list[int]]: 每个元素为一个角色簇包含的样本索引列表，按簇大小降序排列
        （最大簇通常为该集主角，优先排为 ``char_001``）。
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0.0:
        raise ConfigError(f"聚类阈值 threshold 必须为非负有限数值，当前值: {threshold!r}")
    if isinstance(min_cluster_size, bool) or not isinstance(min_cluster_size, int) or min_cluster_size < 1:
        raise ConfigError(f"min_cluster_size 必须为正整数，当前值: {min_cluster_size!r}")

    mat = np.asarray(distance_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ConfigError(f"distance_matrix 必须为方阵 (N, N)，实际形状: {mat.shape}")

    n = mat.shape[0]
    if n == 0:
        return []

    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    # 活跃簇之间的平均距离矩阵（非活跃行列置为 +inf）
    active_dist = np.array(mat, dtype=np.float64, copy=True)
    np.fill_diagonal(active_dist, np.inf)

    while len(clusters) > 1:
        flat_idx = int(np.argmin(active_dist))
        i, j = divmod(flat_idx, n)
        min_val = float(active_dist[i, j])
        if not math.isfinite(min_val) or min_val > threshold:
            break

        if i > j:
            i, j = j, i

        size_i = len(clusters[i])
        size_j = len(clusters[j])
        total_size = size_i + size_j

        # Lance-Williams 平均连接精确更新公式：d(i∪j, k) = (|i|*d(i,k) + |j|*d(j,k)) / (|i|+|j|)
        for k in list(clusters.keys()):
            if k == i or k == j:
                continue
            new_d = (size_i * active_dist[i, k] + size_j * active_dist[j, k]) / total_size
            active_dist[i, k] = active_dist[k, i] = new_d

        clusters[i].extend(clusters[j])
        del clusters[j]
        active_dist[j, :] = np.inf
        active_dist[:, j] = np.inf
        active_dist[i, i] = np.inf

    result = [
        sorted(members)
        for members in clusters.values()
        if len(members) >= min_cluster_size
    ]
    result.sort(key=lambda members: (-len(members), members[0]))
    return result
