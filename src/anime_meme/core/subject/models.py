"""主体识别、边界框坐标与正脸分析的数据结构定义。

所有边界框 ``BoundingBox`` 均采用原图精确像素坐标（已去除模型推理期临时 Letterbox 偏移），
可直接被 Phase 3B 智能留白裁剪与 Phase 3C GIF 三层动态裁剪复用。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from anime_meme.core.config import SelectionProfile, SubjectCategory
from anime_meme.core.exceptions import ConfigError


@dataclass(frozen=True)
class BoundingBox:
    """原图坐标系下的矩形边界框（单位：像素）。"""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ConfigError(
                f"无效边界框坐标: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    @property
    def width(self) -> float:
        """边界框宽度（像素）。"""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """边界框高度（像素）。"""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """边界框面积（平方像素）。"""
        return self.width * self.height

    @property
    def center_x(self) -> float:
        """边界框水平中心 X 坐标。"""
        return (self.x1 + self.x2) * 0.5

    @property
    def center_y(self) -> float:
        """边界框垂直中心 Y 坐标。"""
        return (self.y1 + self.y2) * 0.5

    def to_dict(self) -> dict[str, float]:
        """序列化为可写入 manifest.json 的字典。"""
        return {
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
        }


@dataclass(frozen=True)
class SubjectDetection:
    """单个检测到的主体局部目标（如动漫正脸、人头或动物框）。

    Attributes:
        kind: 目标类型（如 ``"face"``、``"head"``、``"person"``、``"animal"``）。
        confidence: 模型置信度（0.0 ~ 1.0）。
        bbox: 原图坐标系下的边界框。
        character_id: 可选角色聚类标识（为后续 CCIP 跨镜头角色区分预留）。
    """

    kind: str
    confidence: float
    bbox: BoundingBox
    character_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        data: dict[str, Any] = {
            "kind": self.kind,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_dict(),
        }
        if self.character_id is not None:
            data["character_id"] = self.character_id
        return data


@dataclass(frozen=True)
class FrameSubjectAnalysis:
    """单帧图像经过 AI 主体分析后的结构化结论。

    Attributes:
        primary_category: 主类别（human / animal / scenery，无法判断时为 None）。
        matched_categories: 命中的全部主体类别（支持“主类别 + 次标签”，如人物抱猫同时含 human 与 animal）。
        has_front_face: 是否检测到清晰动漫正脸。
        front_face_score: 画面中最高置信度正脸得分（0.0 ~ 1.0）。
        detections: 原图坐标下的全部检测框列表（供裁剪模块直接复用）。
        top_tags: 多标签模型输出的高置信度标签元组 ``(tag_name, score)``（用于清单展示）。
        tag_scores: 多标签模型输出的完整候选标签得分元组（避免截断丢失表情标签）。
    """

    primary_category: SubjectCategory | None
    matched_categories: tuple[SubjectCategory, ...]
    has_front_face: bool
    front_face_score: float
    detections: tuple[SubjectDetection, ...]
    top_tags: tuple[tuple[str, float], ...] = ()
    tag_scores: tuple[tuple[str, float], ...] = ()

    def matches_profile(self, profile: SelectionProfile) -> bool:
        """判断该帧是否命中用户 ``SelectionProfile.subject_categories`` 多选要求。"""
        if not self.matched_categories:
            return False
        allowed = set(profile.resolved_subject_categories)
        return any(cat in allowed for cat in self.matched_categories)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json 的字典。"""
        return {
            "primary_subject": self.primary_category.value if self.primary_category else None,
            "matched_subjects": [cat.value for cat in self.matched_categories],
            "has_front_face": self.has_front_face,
            "front_face_score": round(self.front_face_score, 4),
            "detections": [det.to_dict() for det in self.detections],
            "top_tags": [[name, round(score, 4)] for name, score in self.top_tags],
        }
