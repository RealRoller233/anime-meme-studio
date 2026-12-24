"""表情夸张度偏好与情绪评分核心子包（纯 Python 核心层，严禁导入 PySide6）。"""

from anime_meme.core.scoring.expression import (
    DEFAULT_NEUTRAL_INTENSITY,
    EXPRESSION_TAG_LEXICON,
    aggregate_clip_expression,
    compute_expression_match_score,
    evaluate_expression_from_analysis,
    evaluate_expression_from_tags,
)
from anime_meme.core.scoring.models import (
    EmotionCategory,
    ExpressionScore,
    parse_emotion_categories,
)

__all__ = [
    "DEFAULT_NEUTRAL_INTENSITY",
    "EXPRESSION_TAG_LEXICON",
    "EmotionCategory",
    "ExpressionScore",
    "aggregate_clip_expression",
    "compute_expression_match_score",
    "evaluate_expression_from_analysis",
    "evaluate_expression_from_tags",
    "parse_emotion_categories",
]
