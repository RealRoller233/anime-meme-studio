"""智能居中留白与 GIF 三层动态裁剪子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.cropping.dynamic import (
    DynamicCropPlan,
    MotionEnvelope,
    OutputCanvas,
    compute_motion_envelope,
    extract_motion_hotspot_box,
    plan_dynamic_gif_crop,
    render_dynamic_crop_frame,
)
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
    "DynamicCropPlan",
    "MotionEnvelope",
    "OutputCanvas",
    "StaticCropConfig",
    "SubjectEntity",
    "apply_crop",
    "compute_crop_region",
    "compute_motion_envelope",
    "extract_motion_hotspot_box",
    "group_subject_entities",
    "parse_aspect_ratio",
    "plan_dynamic_gif_crop",
    "plan_static_crops",
    "render_dynamic_crop_frame",
]
