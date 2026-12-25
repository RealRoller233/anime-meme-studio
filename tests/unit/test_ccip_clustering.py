"""Phase 4C-2 CCIP 角色特征提取与纯 NumPy 凝聚层次聚类单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from anime_meme.core.anime_ai import (
    BUILTIN_MODELS,
    CCIP_COSINE_DEFAULT_THRESHOLD,
    CCIP_DEFAULT_THRESHOLD,
    CcipOnnxExtractor,
    cluster_character_embeddings,
    compute_cosine_distance_matrix,
    preprocess_ccip_image,
)
from anime_meme.core.exceptions import ConfigError


def test_ccip_model_registered_in_builtin_models() -> None:
    """验证 ccip 已注册到模型注册表且包含特征与度量两个 ONNX 文件。"""
    assert "ccip" in BUILTIN_MODELS
    spec = BUILTIN_MODELS["ccip"]
    assert spec.repo_id == "deepghs/ccip_onnx"
    assert any(f.endswith("model_feat.onnx") for f in spec.files)
    assert any(f.endswith("model_metrics.onnx") for f in spec.files)


def test_preprocess_ccip_image_shape_and_imagenet_normalization() -> None:
    """验证 384x384 ImageNet 标准化输出形状、RGBA 兼容与异常输入校验。"""
    rgb = np.full((200, 300, 3), (255, 0, 128), dtype=np.uint8)
    blob = preprocess_ccip_image(rgb)
    assert blob.shape == (1, 3, 384, 384)
    assert blob.dtype == np.float32
    # 校验 R=1.0 -> (1.0 - 0.485) / 0.229 ≈ 2.2489
    assert float(blob[0, 0, 0, 0]) == pytest.approx((1.0 - 0.485) / 0.229, abs=1e-3)
    # 校验 G=0.0 -> (0.0 - 0.456) / 0.224 ≈ -2.0357
    assert float(blob[0, 1, 0, 0]) == pytest.approx((0.0 - 0.456) / 0.224, abs=1e-3)

    rgba = np.full((120, 120, 4), (100, 150, 200, 255), dtype=np.uint8)
    blob_rgba = preprocess_ccip_image(rgba)
    assert blob_rgba.shape == (1, 3, 384, 384)

    with pytest.raises(ConfigError):
        preprocess_ccip_image(np.zeros((100, 100), dtype=np.uint8))


def test_ccip_extractor_with_mock_feat_and_metrics_sessions() -> None:
    """验证 CcipOnnxExtractor 同时支持配套 model_metrics.onnx 与余弦距离回退。"""

    class _MockFeatSession:
        input_names = ("input",)
        output_names = ("output",)
        input_shapes = ((1, 3, 384, 384),)

        def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            blob = inputs["input"]
            # 用三通道均值构造可区分的 3 维特征向量
            vec = blob[0].mean(axis=(1, 2), dtype=np.float32)
            return [vec[None, :]]

    class _MockMetricsSession:
        input_names = ("embeddings",)
        output_names = ("distances",)
        input_shapes = ((None, 3),)

        def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            embs = inputs["embeddings"]
            return [compute_cosine_distance_matrix(embs) * 0.5]

    ext_metrics = CcipOnnxExtractor(
        _MockFeatSession(), metrics_session=_MockMetricsSession()
    )
    assert ext_metrics.default_threshold == pytest.approx(CCIP_DEFAULT_THRESHOLD)

    ext_cos = CcipOnnxExtractor(_MockFeatSession(), metrics_session=None)
    assert ext_cos.default_threshold == pytest.approx(CCIP_COSINE_DEFAULT_THRESHOLD)

    img_a = np.full((128, 128, 3), (240, 40, 40), dtype=np.uint8)
    img_b = np.full((128, 128, 3), (40, 40, 240), dtype=np.uint8)
    e_a = ext_metrics.extract_embedding(img_a)
    e_b = ext_metrics.extract_embedding(img_b)
    assert e_a.shape == (3,)

    dist_m = ext_metrics.compute_distance_matrix(np.stack([e_a, e_a, e_b]))
    assert dist_m.shape == (3, 3)
    assert dist_m[0, 1] < 1e-5
    assert dist_m[0, 2] > 0.20


def test_cluster_character_embeddings_separates_characters_and_filters_outliers() -> None:
    """验证 UPGMA 平均连接凝聚聚类：3 张角色 A + 2 张角色 B + 1 张路人 C 正确分簇并按数量降序。"""
    # 构造 6 个归一化嵌入：0,1,2 为角色 A；3,4 为角色 B；5 为孤立路人 C
    embs = np.array(
        [
            [1.0, 0.05, 0.0],
            [0.98, 0.12, 0.02],
            [0.99, -0.04, 0.03],
            [0.0, 1.0, 0.05],
            [0.06, 0.99, -0.02],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    dist = compute_cosine_distance_matrix(embs)

    clusters = cluster_character_embeddings(dist, threshold=0.15, min_cluster_size=2)
    assert clusters == [[0, 1, 2], [3, 4]]

    # min_cluster_size=1 时孤立路人也独立成簇
    clusters_all = cluster_character_embeddings(dist, threshold=0.15, min_cluster_size=1)
    assert clusters_all == [[0, 1, 2], [3, 4], [5]]

    with pytest.raises(ConfigError):
        cluster_character_embeddings(dist, threshold=-0.1)
    with pytest.raises(ConfigError):
        cluster_character_embeddings(dist, min_cluster_size=0)
