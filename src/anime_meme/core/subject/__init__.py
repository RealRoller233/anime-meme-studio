"""主体类别多选路由与正脸分析子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.subject.analyzer import (
    ANIMAL_TAGS,
    HUMAN_TAGS,
    SCENERY_TAGS,
    BoxDetectorProtocol,
    OnnxSubjectAnalyzer,
    SubjectAnalyzerProtocol,
    TagPredictorProtocol,
    classify_subject_from_signals,
)
from anime_meme.core.subject.models import (
    BoundingBox,
    FrameSubjectAnalysis,
    SubjectDetection,
)

__all__ = [
    "ANIMAL_TAGS",
    "BoundingBox",
    "BoxDetectorProtocol",
    "FrameSubjectAnalysis",
    "HUMAN_TAGS",
    "OnnxSubjectAnalyzer",
    "SCENERY_TAGS",
    "SubjectAnalyzerProtocol",
    "SubjectDetection",
    "TagPredictorProtocol",
    "classify_subject_from_signals",
]
