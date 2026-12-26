"""基于动漫标签与钟形匹配曲线的表情夸张度评分引擎（落实核心产品约束 1）。

特点：
1. 复用 WD-Tagger v3 输出的动漫表情标签，零新模型下载、跨平台 CPU/GPU 通用；
2. 采用钟形曲线 ``exp(-(I - P)^2 / (2 * sigma^2))`` 匹配用户偏好（低=平静三无如空银子、
   中=自然均衡、高=夸张颜艺），绝不修改原图像素，也绝不把平静表情误判为废帧；
3. 仅作用于人物（``human``），动物与纯风景画面默认中性放行不误伤；
4. 支持 GIF 多帧表情聚合与“平静→震惊”反差跨度（``dynamic_contrast``）刻画。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from anime_meme.core.config import ExpressionPreset, SelectionProfile, SubjectCategory
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.scoring.models import EmotionCategory, ExpressionScore
from anime_meme.core.subject.models import FrameSubjectAnalysis

# 透明可解释的动漫表情标签词典：tag_name -> (目标夸张强度 I, 语义权重, 对应情绪类别)
# 覆盖低夸张（平静/三无/犯困）、中夸张（自然微笑/脸红/吐槽）与高夸张（震惊/大喊/暴怒/爆哭/颜艺）
EXPRESSION_TAG_LEXICON: dict[str, tuple[float, float, EmotionCategory]] = {
    # --- 极平静 / 三无 / 无表情（如空银子、绫波丽等） ---
    "expressionless": (0.08, 2.2, EmotionCategory.CALM),
    "deadpan": (0.10, 1.9, EmotionCategory.CALM),
    "blank_stare": (0.10, 1.8, EmotionCategory.CALM),
    "stoic": (0.12, 1.7, EmotionCategory.CALM),
    "empty_eyes": (0.14, 1.5, EmotionCategory.CALM),
    "closed_mouth": (0.20, 0.7, EmotionCategory.CALM),
    "half-closed_eyes": (0.22, 0.9, EmotionCategory.CALM),
    "serious": (0.24, 1.1, EmotionCategory.CALM),
    "parted_lips": (0.28, 0.6, EmotionCategory.CALM),
    "closed_eyes": (0.26, 0.45, EmotionCategory.CALM),
    # --- 犯困 / 睡觉 / 发呆 ---
    "sleeping": (0.12, 1.8, EmotionCategory.SLEEPY),
    "sleepy": (0.22, 1.6, EmotionCategory.SLEEPY),
    "drowsy": (0.22, 1.5, EmotionCategory.SLEEPY),
    "yawning": (0.52, 1.4, EmotionCategory.SLEEPY),
    # --- 无语 / 疑惑 / 吐槽 / 死鱼眼 ---
    "jitome": (0.24, 1.6, EmotionCategory.CONFUSED),
    "unamused": (0.26, 1.5, EmotionCategory.CONFUSED),
    "dot_mouth": (0.34, 1.3, EmotionCategory.CONFUSED),
    "confused": (0.50, 1.4, EmotionCategory.CONFUSED),
    "sweat": (0.50, 0.8, EmotionCategory.CONFUSED),
    "sweatdrop": (0.60, 1.3, EmotionCategory.CONFUSED),
    "triangle_mouth": (0.68, 1.4, EmotionCategory.CONFUSED),
    "wavy_mouth": (0.74, 1.6, EmotionCategory.CONFUSED),
    "grimace": (0.78, 1.6, EmotionCategory.CONFUSED),
    "x_eyes": (0.92, 2.0, EmotionCategory.CONFUSED),
    "spiral_eyes": (0.92, 2.0, EmotionCategory.CONFUSED),
    "@_@": (0.92, 2.0, EmotionCategory.CONFUSED),
    # --- 开心 / 微笑 / 大笑 ---
    "light_smile": (0.34, 1.3, EmotionCategory.HAPPY),
    "gentle_smile": (0.36, 1.3, EmotionCategory.HAPPY),
    "smile": (0.46, 1.2, EmotionCategory.HAPPY),
    "open_mouth": (0.58, 0.85, EmotionCategory.HAPPY),
    "happy": (0.62, 1.3, EmotionCategory.HAPPY),
    "grin": (0.66, 1.4, EmotionCategory.HAPPY),
    ":d": (0.74, 1.6, EmotionCategory.HAPPY),
    "laughing": (0.80, 1.8, EmotionCategory.HAPPY),
    # --- 害羞 / 脸红 / 尴尬 ---
    "light_blush": (0.38, 1.0, EmotionCategory.SHY),
    "blush": (0.46, 1.1, EmotionCategory.SHY),
    "shy": (0.48, 1.3, EmotionCategory.SHY),
    "blush_stickers": (0.54, 1.0, EmotionCategory.SHY),
    "nervous": (0.58, 1.3, EmotionCategory.SHY),
    "nervous_smile": (0.60, 1.4, EmotionCategory.SHY),
    "embarrassed": (0.66, 1.5, EmotionCategory.SHY),
    "flustered": (0.82, 1.8, EmotionCategory.SHY),
    "full-face_blush": (0.84, 1.8, EmotionCategory.SHY),
    "><": (0.82, 1.7, EmotionCategory.SHY),
    # --- 得意 / 偷笑 / 颜艺坏笑 ---
    "smirk": (0.52, 1.3, EmotionCategory.SMUG),
    "smug": (0.56, 1.5, EmotionCategory.SMUG),
    ":3": (0.58, 1.3, EmotionCategory.SMUG),
    "tongue_out": (0.76, 1.5, EmotionCategory.SMUG),
    "naughty_face": (0.78, 1.6, EmotionCategory.SMUG),
    "evil_smile": (0.82, 1.8, EmotionCategory.SMUG),
    "evil_grin": (0.85, 1.8, EmotionCategory.SMUG),
    "crazy_smile": (0.92, 2.1, EmotionCategory.SMUG),
    # --- 愤怒 / 不满 / 暴怒 ---
    "frown": (0.48, 1.2, EmotionCategory.ANGRY),
    "pout": (0.55, 1.4, EmotionCategory.ANGRY),
    "glare": (0.58, 1.3, EmotionCategory.ANGRY),
    "annoyed": (0.58, 1.4, EmotionCategory.ANGRY),
    "scowl": (0.72, 1.5, EmotionCategory.ANGRY),
    "angry": (0.80, 1.8, EmotionCategory.ANGRY),
    "clenched_teeth": (0.80, 1.6, EmotionCategory.ANGRY),
    "disgusted": (0.82, 1.7, EmotionCategory.ANGRY),
    "vein": (0.82, 1.6, EmotionCategory.ANGRY),
    "anger_vein": (0.85, 1.8, EmotionCategory.ANGRY),
    "shouting": (0.90, 2.0, EmotionCategory.ANGRY),
    "furious": (0.92, 2.1, EmotionCategory.ANGRY),
    # --- 悲伤 / 委屈 / 哭泣 ---
    "sad": (0.55, 1.3, EmotionCategory.SAD),
    "tearing_up": (0.64, 1.4, EmotionCategory.SAD),
    "tears": (0.70, 1.5, EmotionCategory.SAD),
    "crying": (0.85, 1.9, EmotionCategory.SAD),
    "crying_with_eyes_open": (0.88, 2.0, EmotionCategory.SAD),
    "sobbing": (0.90, 2.0, EmotionCategory.SAD),
    # --- 惊讶 / 震惊 / 颜艺失控 ---
    ":o": (0.72, 1.5, EmotionCategory.SURPRISED),
    "surprised": (0.76, 1.7, EmotionCategory.SURPRISED),
    "gasp": (0.78, 1.6, EmotionCategory.SURPRISED),
    "solid_oval_eyes": (0.78, 1.6, EmotionCategory.SURPRISED),
    "wide-eyed": (0.82, 1.8, EmotionCategory.SURPRISED),
    "wide_eyed": (0.82, 1.8, EmotionCategory.SURPRISED),
    "trembling": (0.84, 1.7, EmotionCategory.SURPRISED),
    "shocked": (0.88, 2.0, EmotionCategory.SURPRISED),
    "panicking": (0.90, 2.0, EmotionCategory.SURPRISED),
    "screaming": (0.95, 2.2, EmotionCategory.SURPRISED),
    "ahegao": (0.95, 2.0, EmotionCategory.SURPRISED),
}

# 中性人物无明确表情标签时的基线强度（偏平静自然，绝不判为废帧）
DEFAULT_NEUTRAL_INTENSITY = 0.30


def compute_expression_match_score(
    intensity: float,
    *,
    preference: float = 0.50,
    sigma: float = 0.25,
) -> float:
    """使用钟形匹配曲线计算表情强度 ``intensity`` 与用户偏好 ``preference`` 的贴合度。

    公式：``exp(-((intensity - preference) ** 2) / (2 * sigma ** 2))``。
    """
    for val, name in (
        (intensity, "intensity"),
        (preference, "preference"),
        (sigma, "sigma"),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ConfigError(f"参数 {name} 必须为有限数值，当前值: {val!r}")
    if sigma <= 0.0:
        raise ConfigError(f"参数 sigma 必须大于 0，当前值: {sigma!r}")

    diff = float(intensity) - float(preference)
    score = math.exp(-(diff * diff) / (2.0 * float(sigma) * float(sigma)))
    return max(0.0, min(1.0, float(score)))


def evaluate_expression_from_tags(
    tags: Mapping[str, float],
    profile: SelectionProfile | None = None,
    *,
    is_human: bool = True,
    min_tag_confidence: float = 0.15,
) -> ExpressionScore:
    """根据动漫多标签得分计算单帧表情夸张强度、情绪类别与用户偏好匹配分。

    Args:
        tags: 多标签预测得分字典 ``{tag_name: score}``。
        profile: 可选 ``SelectionProfile``；为 None 时使用默认均衡偏好（0.50）。
        is_human: 当前画面是否包含人物；若为 False（纯动物/纯风景），不施加人物表情惩罚。
        min_tag_confidence: 纳入表情计算的最低标签置信度阈值。

    Returns:
        ExpressionScore: 结构化表情夸张度与匹配评分。
    """
    effective_profile = profile if profile is not None else SelectionProfile()
    pref = effective_profile.expression_preference
    sigma = effective_profile.expression_sigma

    if not is_human:
        return ExpressionScore(
            intensity=pref,
            match_score=1.0,
            preference_target=pref,
            primary_emotion=EmotionCategory.CALM,
            emotions=(),
            matched_tags=(),
            is_applicable=False,
        )

    weighted_sum = 0.0
    total_weight = 0.0
    emotion_weights: dict[EmotionCategory, float] = {}
    matched_tags: list[tuple[str, float]] = []
    strong_low_anchor: float | None = None
    strong_high_anchor: float | None = None

    for raw_name, raw_score in tags.items():
        name = str(raw_name).strip().lower()
        score = float(raw_score)
        if score < min_tag_confidence:
            continue
        entry = EXPRESSION_TAG_LEXICON.get(name)
        if entry is None:
            continue

        tag_intensity, tag_weight, emotion = entry
        eff_weight = score * tag_weight
        weighted_sum += tag_intensity * eff_weight
        total_weight += eff_weight
        matched_tags.append((name, score))

        # 避免泛化弱标签（closed_eyes / open_mouth）盖过具体情绪标签
        emotion_contrib = eff_weight * (0.45 if name in ("open_mouth", "closed_eyes") else 1.0)
        emotion_weights[emotion] = emotion_weights.get(emotion, 0.0) + emotion_contrib

        if score >= 0.50 and tag_weight >= 1.5:
            if tag_intensity <= 0.25:
                strong_low_anchor = (
                    tag_intensity
                    if strong_low_anchor is None
                    else min(strong_low_anchor, tag_intensity)
                )
            elif tag_intensity >= 0.72:
                strong_high_anchor = (
                    tag_intensity
                    if strong_high_anchor is None
                    else max(strong_high_anchor, tag_intensity)
                )

    matched_tags.sort(key=lambda item: item[1], reverse=True)

    if total_weight <= 1e-6:
        intensity = DEFAULT_NEUTRAL_INTENSITY
        primary_emotion = EmotionCategory.CALM
        ordered_emotions: tuple[EmotionCategory, ...] = (EmotionCategory.CALM,)
    else:
        base_intensity = weighted_sum / total_weight
        # 若存在高置信度核心夸张标签或核心平静标签，适度锚定避免被中性辅标签稀释
        if strong_high_anchor is not None and strong_low_anchor is None:
            intensity = 0.75 * base_intensity + 0.25 * strong_high_anchor
        elif strong_low_anchor is not None and strong_high_anchor is None:
            intensity = 0.75 * base_intensity + 0.25 * strong_low_anchor
        else:
            intensity = base_intensity

        intensity = max(0.0, min(1.0, float(intensity)))
        sorted_emotions = sorted(
            emotion_weights.items(), key=lambda item: item[1], reverse=True
        )
        ordered_emotions = tuple(cat for cat, _ in sorted_emotions)
        primary_emotion = ordered_emotions[0]

    if effective_profile.expression_preset is ExpressionPreset.UNLIMITED:
        match_score = 1.0
    else:
        match_score = compute_expression_match_score(
            intensity,
            preference=pref,
            sigma=sigma,
        )
    return ExpressionScore(
        intensity=intensity,
        match_score=match_score,
        preference_target=pref,
        primary_emotion=primary_emotion,
        emotions=ordered_emotions,
        matched_tags=tuple(matched_tags[:10]),
        is_applicable=True,
    )


def evaluate_expression_from_analysis(
    analysis: FrameSubjectAnalysis,
    profile: SelectionProfile | None = None,
) -> ExpressionScore:
    """从 ``FrameSubjectAnalysis`` 自动融合全量标签与主体类别，输出表情评分。"""
    is_human = (
        analysis.primary_category is SubjectCategory.HUMAN
        or SubjectCategory.HUMAN in analysis.matched_categories
        or analysis.has_front_face
    )
    merged_tags: dict[str, float] = dict(analysis.top_tags)
    for name, score in analysis.tag_scores:
        if score > merged_tags.get(name, -1.0):
            merged_tags[name] = score

    return evaluate_expression_from_tags(
        merged_tags,
        profile=profile,
        is_human=is_human,
    )


def aggregate_clip_expression(
    frame_scores: Sequence[ExpressionScore],
    profile: SelectionProfile | None = None,
) -> ExpressionScore:
    """聚合动图片段多帧的代表表情评分，兼顾用户偏好与「平静→震惊」反差跨度。"""
    effective_profile = profile if profile is not None else SelectionProfile()
    pref = effective_profile.expression_preference
    sigma = effective_profile.expression_sigma

    applicable = [score for score in frame_scores if score.is_applicable]
    if not applicable:
        return ExpressionScore(
            intensity=pref,
            match_score=1.0,
            preference_target=pref,
            primary_emotion=EmotionCategory.CALM,
            emotions=(),
            matched_tags=(),
            is_applicable=False,
            dynamic_contrast=0.0,
        )

    intensities = [s.intensity for s in applicable]
    mean_i = sum(intensities) / len(intensities)
    max_i = max(intensities)
    min_i = min(intensities)
    contrast = max(0.0, max_i - min_i)

    if effective_profile.expression_preset is ExpressionPreset.UNLIMITED:
        rep_intensity = mean_i
        match_score = 1.0
    else:
        # 按用户偏好选择片段代表表情强度：
        # - 偏平静（<= 0.35）：需要整段较平静，避免夹带剧烈颜艺混入低夸张档；
        # - 偏夸张（>= 0.65）：以动作高潮的峰值颜艺为主导，且显著反差给予正向表现力加权；
        # - 均衡档（0.35 ~ 0.65）：综合最贴合偏好的代表帧与全段均值。
        if pref <= 0.35:
            rep_intensity = 0.5 * mean_i + 0.5 * max_i
        elif pref >= 0.65:
            contrast_bonus = min(0.08, contrast * 0.20) if contrast >= 0.25 else 0.0
            rep_intensity = min(1.0, 0.70 * max_i + 0.30 * mean_i + contrast_bonus)
        else:
            closest_i = min(intensities, key=lambda val: abs(val - pref))
            rep_intensity = 0.60 * closest_i + 0.40 * mean_i

        rep_intensity = max(0.0, min(1.0, float(rep_intensity)))
        match_score = compute_expression_match_score(
            rep_intensity,
            preference=pref,
            sigma=sigma,
        )

    # 聚合情绪分布与最高置信度标签
    emotion_scores: dict[EmotionCategory, float] = {}
    tag_max: dict[str, float] = {}
    for item in applicable:
        weight = max(0.25, item.match_score)
        emotion_scores[item.primary_emotion] = (
            emotion_scores.get(item.primary_emotion, 0.0) + weight * 1.5
        )
        for emo in item.emotions:
            emotion_scores[emo] = emotion_scores.get(emo, 0.0) + weight * 0.5
        for tag, conf in item.matched_tags:
            if conf > tag_max.get(tag, -1.0):
                tag_max[tag] = conf

    ordered_emotions = tuple(
        cat
        for cat, _ in sorted(
            emotion_scores.items(), key=lambda pair: pair[1], reverse=True
        )
    )
    primary_emotion = ordered_emotions[0] if ordered_emotions else EmotionCategory.CALM
    top_matched_tags = tuple(
        sorted(tag_max.items(), key=lambda pair: pair[1], reverse=True)[:10]
    )

    return ExpressionScore(
        intensity=rep_intensity,
        match_score=match_score,
        preference_target=pref,
        primary_emotion=primary_emotion,
        emotions=ordered_emotions,
        matched_tags=top_matched_tags,
        is_applicable=True,
        dynamic_contrast=contrast,
    )
