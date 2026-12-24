"""表情夸张度与细分情绪评分的数据结构定义（落实核心产品约束 1）。

仅用于对原图进行筛选打分与情绪归类，严禁修改原图像素。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from anime_meme.core.exceptions import ConfigError


class EmotionCategory(str, Enum):
    """动漫常见表情/情绪分类。"""

    CALM = "calm"
    HAPPY = "happy"
    SURPRISED = "surprised"
    ANGRY = "angry"
    SAD = "sad"
    SHY = "shy"
    SLEEPY = "sleepy"
    CONFUSED = "confused"
    SMUG = "smug"


def parse_emotion_categories(
    raw: str | Sequence[EmotionCategory | str],
) -> tuple[EmotionCategory, ...]:
    """解析并校验情绪过滤列表（支持逗号分隔字符串或枚举序列）。

    Raises:
        ConfigError: 输入为空或包含不支持的情绪名称时抛出。
    """
    if isinstance(raw, str):
        items: Sequence[EmotionCategory | str] = [
            part.strip() for part in raw.split(",") if part.strip()
        ]
    elif isinstance(raw, Sequence):
        items = raw
    else:
        raise ConfigError(
            f"情绪筛选参数必须为字符串或序列，实际为 {type(raw).__name__}"
        )

    if not items:
        valid = ", ".join(item.value for item in EmotionCategory)
        raise ConfigError(f"情绪筛选参数不能为空，可选值: {valid}")

    result: list[EmotionCategory] = []
    for item in items:
        if isinstance(item, EmotionCategory):
            parsed = item
        elif isinstance(item, str):
            try:
                parsed = EmotionCategory(item.strip().lower())
            except ValueError as exc:
                valid = ", ".join(member.value for member in EmotionCategory)
                raise ConfigError(
                    f"不支持的情绪类别 {item!r}，可选值: {valid}"
                ) from exc
        else:
            raise ConfigError(
                f"情绪类别元素必须为 EmotionCategory 或字符串，实际为 {type(item).__name__}"
            )
        if parsed not in result:
            result.append(parsed)
    return tuple(result)


@dataclass(frozen=True)
class ExpressionScore:
    """单帧或单段动图的表情夸张度与偏好匹配评分结论。

    Attributes:
        intensity: 表情夸张强度 ``I ∈ [0.0, 1.0]``（0=极平静三无，0.5=自然日常，1.0=极夸张颜艺）。
        match_score: 基于钟形匹配曲线计算的用户偏好贴合度 ``∈ [0.0, 1.0]``。
        preference_target: 参与匹配的用户表情偏好目标值 ``P ∈ [0.0, 1.0]``。
        primary_emotion: 最显著的主情绪类别。
        emotions: 命中的全部情绪类别（按权重降序）。
        matched_tags: 参与表情打分的标签及其置信度（透明可解释）。
        is_applicable: 该评分是否作用于人物；动物与纯风景为 ``False``（不惩罚）。
        dynamic_contrast: 动图片段内表情强度的最大变化跨度 ``max(I) - min(I)``。
    """

    intensity: float
    match_score: float
    preference_target: float
    primary_emotion: EmotionCategory
    emotions: tuple[EmotionCategory, ...] = ()
    matched_tags: tuple[tuple[str, float], ...] = ()
    is_applicable: bool = True
    dynamic_contrast: float = 0.0

    def matches_emotions(
        self,
        allowed_emotions: Sequence[EmotionCategory] | None,
    ) -> bool:
        """判断是否命中可选情绪筛选集合（未指定或非人物画面默认放行）。"""
        if not allowed_emotions or not self.is_applicable:
            return True
        allowed = set(allowed_emotions)
        if self.primary_emotion in allowed:
            return True
        return any(item in allowed for item in self.emotions)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json / gif_manifest.json 的字典。"""
        data: dict[str, Any] = {
            "intensity": round(self.intensity, 4),
            "match_score": round(self.match_score, 4),
            "preference_target": round(self.preference_target, 4),
            "primary_emotion": self.primary_emotion.value,
            "emotions": [item.value for item in self.emotions],
            "is_applicable": self.is_applicable,
            "matched_tags": [
                [tag, round(score, 4)] for tag, score in self.matched_tags
            ],
        }
        if self.dynamic_contrast > 0.0:
            data["dynamic_contrast"] = round(self.dynamic_contrast, 4)
        return data
