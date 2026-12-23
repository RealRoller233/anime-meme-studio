"""智能居中留白与自定义高宽比裁剪子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.cropping.geometry import (
    apply_crop,
    compute_crop_region,
    group_subject_entities,
    plan_static_crops,
)
from anime_meme.core.cropping.models import (
    CropRegion,
    CropTargetStrategy,
    StaticCropConfig,
    SubjectEntity,
    parse_aspect_ratio,
)

__all__ = [
    "CropRegion",
    "CropTargetStrategy",
    "StaticCropConfig",
    "SubjectEntity",
    "apply_crop",
    "compute_crop_region",
    "group_subject_entities",
    "parse_aspect_ratio",
    "plan_static_crops",
]
