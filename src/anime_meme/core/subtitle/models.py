"""字幕双维度筛选模块的数据结构定义（落实核心产品约束 2）。

严格拆分两个独立维度：
- 维度 A（``SubtitlePresenceMetrics``）：字幕存在性、画面遮挡比例与是否压住人物关键区域；
- 维度 B（``SubtitleSemanticMetrics``）：台词短句精炼度、标点语气、梗词库与表情-台词反差价值。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from anime_meme.core.config import SubtitleMode
from anime_meme.core.subject.models import BoundingBox


class SubtitleSource(str, Enum):
    """字幕信息来源（优先级：外挂 > 内嵌软字幕 > 硬字幕 OCR / 传统 CV）。"""

    NONE = "none"
    EXTERNAL = "external"
    EMBEDDED = "embedded"
    HARD_CV = "hard_cv"
    HARD_OCR = "hard_ocr"


@dataclass(frozen=True)
class SubtitleCue:
    """单条清洗后的字幕时间轴条目。"""

    start_sec: float
    end_sec: float
    text: str
    style: str = ""
    source: SubtitleSource = SubtitleSource.EXTERNAL
    bbox: BoundingBox | None = None
    estimated_occlusion: float | None = None

    @property
    def duration_sec(self) -> float:
        """字幕持续时长（秒）。"""
        return max(0.0, self.end_sec - self.start_sec)


@dataclass(frozen=True)
class EmbeddedSubtitleStreamInfo:
    """视频容器（MKV/MP4）内嵌单条字幕轨道的元信息。"""

    stream_index: int
    codec: str
    is_text: bool
    language: str | None = None
    title: str | None = None
    is_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "stream_index": self.stream_index,
            "codec": self.codec,
            "is_text": self.is_text,
            "language": self.language,
            "title": self.title,
            "is_default": self.is_default,
        }


@dataclass(frozen=True)
class SubtitleTrack:
    """已加载并按时间顺序排列的整集软字幕轨道。"""

    source: SubtitleSource
    cues: tuple[SubtitleCue, ...]
    source_path: Path | None = None
    language: str | None = None
    title: str | None = None
    stream_index: int | None = None
    ignored_count: int = 0

    def query_at(
        self,
        timestamp_sec: float,
        *,
        tolerance_sec: float = 0.05,
    ) -> list[SubtitleCue]:
        """查询指定时间点生效的全部字幕条目（带微小边界容差）。"""
        matched: list[SubtitleCue] = []
        for cue in self.cues:
            if cue.start_sec - tolerance_sec > timestamp_sec:
                break
            if cue.start_sec - tolerance_sec <= timestamp_sec <= cue.end_sec + tolerance_sec:
                matched.append(cue)
        return matched

    def query_range(self, start_sec: float, end_sec: float) -> list[SubtitleCue]:
        """查询与动图时间区间 ``[start_sec, end_sec]`` 存在重叠的全部字幕条目。"""
        matched: list[SubtitleCue] = []
        for cue in self.cues:
            if cue.start_sec > end_sec:
                break
            if cue.end_sec >= start_sec and cue.start_sec <= end_sec:
                matched.append(cue)
        return matched


@dataclass(frozen=True)
class SubtitlePresenceMetrics:
    """字幕维度 A：存在性、遮挡比例与压脸判定。"""

    has_subtitle: bool
    source: SubtitleSource
    occlusion_ratio: float
    overlaps_subject: bool = False
    exceeds_max_occlusion: bool = False

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json 的字典。"""
        return {
            "has_subtitle": self.has_subtitle,
            "source": self.source.value,
            "occlusion_ratio": round(self.occlusion_ratio, 4),
            "overlaps_subject": self.overlaps_subject,
            "exceeds_max_occlusion": self.exceeds_max_occlusion,
        }


@dataclass(frozen=True)
class SubtitleSemanticMetrics:
    """字幕维度 B：台词语义表现力与表情-台词反差价值。"""

    text: str
    semantic_value: float
    contrast_bonus: float = 0.0
    is_special: bool = False
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json 的字典。"""
        return {
            "text": self.text,
            "semantic_value": round(self.semantic_value, 4),
            "contrast_bonus": round(self.contrast_bonus, 4),
            "is_special": self.is_special,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class SubtitleEvaluation:
    """单帧或单段动图的完整字幕双维度评估结果。"""

    mode: SubtitleMode
    presence: SubtitlePresenceMetrics
    semantic: SubtitleSemanticMetrics
    combined_score: float
    passed_strict_filter: bool = True

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json / gif_manifest.json 的完整字幕报告。"""
        return {
            "mode": self.mode.value,
            "combined_score": round(self.combined_score, 4),
            "passed_strict_filter": self.passed_strict_filter,
            "presence": self.presence.to_dict(),
            "semantic": self.semantic.to_dict(),
        }
