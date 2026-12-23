"""跨平台 ONNX 动漫视觉推理底座子包（纯 Python 核心层，严禁导入 PySide6）。"""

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
    "CPU_PROVIDER",
    "LetterboxResult",
    "ModelManager",
    "ModelSpec",
    "ModelStatus",
    "OnnxRunnerProtocol",
    "OnnxSessionWrapper",
    "WdTaggerOnnx",
    "YoloOnnxDetector",
    "decode_yolo_output",
    "get_model_spec",
    "letterbox_image",
    "load_wd_tag_names",
    "nms_boxes",
    "preprocess_wd_tagger",
    "resolve_providers",
    "unletterbox_boxes",
]
