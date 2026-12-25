"""本地 SQLite 素材库的数据结构与查询条件定义。

支持静态表情包（``image``）与动态表情包（``gif``）统一入库管理，提前包含
``CharacterRecord`` 角色表结构，为后续 Phase 4C-2（CCIP 跨镜头角色聚类与按人名筛选）
与 Phase 5（PySide6 桌面 GUI）提供稳定数据接口。

严禁导入 PySide6。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class AssetKind(str, Enum):
    """素材类型枚举。"""

    IMAGE = "image"
    GIF = "gif"


@dataclass(frozen=True)
class VideoRecord:
    """已入库的源视频记录。"""

    video_id: int
    source_path: Path
    file_name: str
    width: int
    height: int
    fps: float
    duration_sec: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "video_id": self.video_id,
            "source_path": str(self.source_path),
            "file_name": self.file_name,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "duration_sec": round(self.duration_sec, 3),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CharacterRecord:
    """角色聚类与人工命名记录（支持重命名与跨类合并）。"""

    character_id: str
    display_name: str
    notes: str = ""
    asset_count: int = 0
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "character_id": self.character_id,
            "display_name": self.display_name,
            "notes": self.notes,
            "asset_count": self.asset_count,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class AssetRecord:
    """素材库中的单条静态图或动图记录。"""

    asset_id: int
    video_id: int
    source_video_path: Path
    kind: AssetKind
    file_name: str
    file_path: Path
    format: str
    width: int
    height: int
    file_size_bytes: int
    scene_index: int
    frame_index: int | None
    timestamp_sec: float | None
    start_sec: float | None
    end_sec: float | None
    duration_sec: float | None
    fps: float | None
    frame_count: int | None
    primary_subject: str | None
    matched_subjects: tuple[str, ...]
    has_front_face: bool
    front_face_score: float
    expression_intensity: float | None
    expression_match_score: float | None
    primary_emotion: str | None
    subtitle_text: str
    subtitle_score: float | None
    subtitle_has_text: bool
    character_id: str | None
    character_name: str | None
    detections: tuple[dict[str, Any], ...]
    crop_info: dict[str, Any] | None
    extra_metadata: dict[str, Any]
    is_deleted: bool
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        """序列化为完整可展示/导出字典。"""
        return {
            "asset_id": self.asset_id,
            "video_id": self.video_id,
            "source_video_path": str(self.source_video_path),
            "kind": self.kind.value,
            "file_name": self.file_name,
            "file_path": str(self.file_path),
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "file_size_bytes": self.file_size_bytes,
            "scene_index": self.scene_index,
            "frame_index": self.frame_index,
            "timestamp_sec": self.timestamp_sec,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "primary_subject": self.primary_subject,
            "matched_subjects": list(self.matched_subjects),
            "has_front_face": self.has_front_face,
            "front_face_score": round(self.front_face_score, 4),
            "expression_intensity": self.expression_intensity,
            "expression_match_score": self.expression_match_score,
            "primary_emotion": self.primary_emotion,
            "subtitle_text": self.subtitle_text,
            "subtitle_score": self.subtitle_score,
            "subtitle_has_text": self.subtitle_has_text,
            "character_id": self.character_id,
            "character_name": self.character_name,
            "detections": list(self.detections),
            "crop_info": self.crop_info,
            "is_deleted": self.is_deleted,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class AssetQuery:
    """多维度素材检索条件（所有非空条件按逻辑 AND 组合）。"""

    kind: AssetKind | None = None
    video_name_contains: str | None = None
    subject: str | None = None
    emotion: str | None = None
    min_expression_intensity: float | None = None
    max_expression_intensity: float | None = None
    subtitle_contains: str | None = None
    has_subtitle: bool | None = None
    character_query: str | None = None
    include_deleted: bool = False
    limit: int = 100
    offset: int = 0


@dataclass(frozen=True)
class LibraryStats:
    """素材库汇总统计信息。"""

    db_path: Path
    video_count: int
    total_assets: int
    active_image_count: int
    active_gif_count: int
    deleted_count: int
    character_count: int

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "db_path": str(self.db_path),
            "video_count": self.video_count,
            "total_assets": self.total_assets,
            "active_image_count": self.active_image_count,
            "active_gif_count": self.active_gif_count,
            "deleted_count": self.deleted_count,
            "character_count": self.character_count,
        }
