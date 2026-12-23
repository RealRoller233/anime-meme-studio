"""传统 CV 便宜质检与混合自适应抽帧子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.vision.clip_selector import (
    ActionClip,
    is_hard_cut,
    select_action_clips,
    split_frames_on_hard_cuts,
)
from anime_meme.core.vision.models import (
    FrameQualityMetrics,
    QualityConfig,
    QualityRejectReason,
    SampledFrame,
    SampleReason,
    SamplingConfig,
)
from anime_meme.core.vision.quality import (
    compute_frame_motion,
    compute_local_motion,
    evaluate_frame_quality,
    to_eval_gray,
)
from anime_meme.core.vision.sampler import iter_adaptive_frames

__all__ = [
    "ActionClip",
    "FrameQualityMetrics",
    "QualityConfig",
    "QualityRejectReason",
    "SampleReason",
    "SampledFrame",
    "SamplingConfig",
    "compute_frame_motion",
    "compute_local_motion",
    "evaluate_frame_quality",
    "is_hard_cut",
    "iter_adaptive_frames",
    "select_action_clips",
    "split_frames_on_hard_cuts",
    "to_eval_gray",
]
