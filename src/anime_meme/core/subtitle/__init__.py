"""字幕双维度筛选子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.subtitle.analyzer import (
    CALM_DISMISSAL_KEYWORDS,
    MEME_KEYWORDS,
    HardSubtitleOcrProtocol,
    RapidOcrHardSubtitleDetector,
    detect_hard_subtitle_cv,
    evaluate_subtitle_for_clip,
    evaluate_subtitle_for_frame,
    evaluate_subtitle_semantics,
)
from anime_meme.core.subtitle.loader import (
    clean_subtitle_text,
    discover_external_subtitle,
    extract_embedded_subtitle,
    is_non_dialogue_cue,
    list_embedded_subtitles,
    load_external_subtitle,
    load_subtitle_for_video,
    select_best_embedded_subtitle,
)
from anime_meme.core.subtitle.models import (
    EmbeddedSubtitleStreamInfo,
    SubtitleCue,
    SubtitleEvaluation,
    SubtitlePresenceMetrics,
    SubtitleSemanticMetrics,
    SubtitleSource,
    SubtitleTrack,
)
from anime_meme.core.subtitle.renderer import (
    SubtitleRenderConfig,
    render_subtitle_on_frame,
    resolve_subtitle_font_path,
)

__all__ = [
    "CALM_DISMISSAL_KEYWORDS",
    "EmbeddedSubtitleStreamInfo",
    "MEME_KEYWORDS",
    "HardSubtitleOcrProtocol",
    "RapidOcrHardSubtitleDetector",
    "SubtitleCue",
    "SubtitleEvaluation",
    "SubtitlePresenceMetrics",
    "SubtitleRenderConfig",
    "SubtitleSemanticMetrics",
    "SubtitleSource",
    "SubtitleTrack",
    "clean_subtitle_text",
    "detect_hard_subtitle_cv",
    "discover_external_subtitle",
    "evaluate_subtitle_for_clip",
    "evaluate_subtitle_for_frame",
    "evaluate_subtitle_semantics",
    "extract_embedded_subtitle",
    "is_non_dialogue_cue",
    "list_embedded_subtitles",
    "load_external_subtitle",
    "load_subtitle_for_video",
    "render_subtitle_on_frame",
    "resolve_subtitle_font_path",
    "select_best_embedded_subtitle",
]
