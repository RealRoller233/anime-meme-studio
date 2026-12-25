"""跨平台 ONNX 动漫视觉推理底座子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.anime_ai.ccip import (
    CCIP_COSINE_DEFAULT_THRESHOLD,
    CCIP_DEFAULT_INPUT_SIZE,
    CCIP_DEFAULT_THRESHOLD,
    CcipOnnxExtractor,
    CharacterFeatureExtractorProtocol,
    cluster_character_embeddings,
    compute_cosine_distance_matrix,
    preprocess_ccip_image,
)
from anime_meme.core.anime_ai.detectors import (
    LetterboxResult,
    OnnxRunnerProtocol,
    WdTaggerOnnx,
    YoloOnnxDetector,
    decode_yolo_output,
    letterbox_image,
    load_wd_tag_names,
    nms_boxes,
    preprocess_wd_tagger,
    unletterbox_boxes,
)
from anime_meme.core.anime_ai.registry import (
    BUILTIN_MODELS,
    ModelManager,
    ModelSpec,
    ModelStatus,
    get_model_spec,
)
from anime_meme.core.anime_ai.runtime import (
    CPU_PROVIDER,
    OnnxSessionWrapper,
    resolve_providers,
)

__all__ = [
    "BUILTIN_MODELS",
    "CCIP_COSINE_DEFAULT_THRESHOLD",
    "CCIP_DEFAULT_INPUT_SIZE",
    "CCIP_DEFAULT_THRESHOLD",
    "CPU_PROVIDER",
    "CcipOnnxExtractor",
    "CharacterFeatureExtractorProtocol",
    "LetterboxResult",
    "ModelManager",
    "ModelSpec",
    "ModelStatus",
    "OnnxRunnerProtocol",
    "OnnxSessionWrapper",
    "WdTaggerOnnx",
    "YoloOnnxDetector",
    "cluster_character_embeddings",
    "compute_cosine_distance_matrix",
    "decode_yolo_output",
    "get_model_spec",
    "letterbox_image",
    "load_wd_tag_names",
    "nms_boxes",
    "preprocess_ccip_image",
    "preprocess_wd_tagger",
    "resolve_providers",
    "unletterbox_boxes",
]
