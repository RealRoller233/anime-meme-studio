"""零 AI MVP 端到端流水线的数据结构定义。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExportedCandidate:
    """单张通过初筛、去重并成功导出到磁盘的静态表情包记录。

    Attributes:
        file_name: 输出目录内的文件名。
        file_path: 导出文件的完整路径。
        scene_index: 所属镜头编号。
        frame_index: 原视频逻辑帧序号。
        timestamp_sec: 原视频时间戳（秒）。
        sample_reason: 抽帧入选原因（scene_start / static_interval / motion_peak）。
        sharpness: 低清归一化清晰度得分。
        motion_score: 帧间归一化运动差分强度。
        sha256: 候选帧低清指纹 SHA-256。
        phash_hex: 候选帧 16 位十六进制感知哈希。
        format: 导出图像格式名称（如 ``"png"``）。
        width: 最终导出图像宽度（像素）。
        height: 最终导出图像高度（像素）。
        file_size_bytes: 导出文件大小（字节）。
    """

    file_name: str
    file_path: Path
    scene_index: int
    frame_index: int
    timestamp_sec: float
    sample_reason: str
    sharpness: float
    motion_score: float
    sha256: str
    phash_hex: str
    format: str
    width: int
    height: int
    file_size_bytes: int
    primary_subject: str | None = None
    matched_subjects: tuple[str, ...] = ()
    has_front_face: bool = False
    front_face_score: float = 0.0
    detections: tuple[dict[str, Any], ...] = ()
    top_tags: tuple[tuple[str, float], ...] = ()
    crop_region: dict[str, Any] | None = None
    expression: dict[str, Any] | None = None
    subtitle: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json 的字典。"""
        data: dict[str, Any] = {
            "file_name": self.file_name,
            "file_path": str(self.file_path),
            "scene_index": self.scene_index,
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "sample_reason": self.sample_reason,
            "sharpness": round(self.sharpness, 2),
            "motion_score": round(self.motion_score, 4),
            "sha256": self.sha256,
            "phash_hex": self.phash_hex,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "file_size_bytes": self.file_size_bytes,
        }
        if (
            self.primary_subject is not None
            or self.matched_subjects
            or self.detections
            or self.top_tags
        ):
            data["subject"] = {
                "primary_subject": self.primary_subject,
                "matched_subjects": list(self.matched_subjects),
                "has_front_face": self.has_front_face,
                "front_face_score": round(self.front_face_score, 4),
                "detections": list(self.detections),
                "top_tags": [[name, round(score, 4)] for name, score in self.top_tags],
            }
        if self.crop_region is not None:
            data["crop_region"] = self.crop_region
        if self.expression is not None:
            data["expression"] = self.expression
        if self.subtitle is not None:
            data["subtitle"] = self.subtitle
        return data


@dataclass(frozen=True)
class MvpPipelineReport:
    """零 AI MVP 流水线执行完成后的汇总报告。

    Attributes:
        source_video: 输入视频路径。
        output_dir: 导出结果目录路径。
        manifest_path: 写入的 ``manifest.json`` 路径（若关闭写入则为 None）。
        video_width: 原视频宽度（像素）。
        video_height: 原视频高度（像素）。
        video_fps: 原视频帧率。
        video_duration_sec: 原视频总时长（秒）。
        scene_count: 切分出的镜头数量。
        sampled_count: 通过便宜质检并进入粗去重的抽帧总数。
        dedup_dropped_count: 被粗去重（SHA-256 / pHash）拦截的重复帧数量。
        exported_count: 最终成功导出的静态图数量。
        items: 导出条目明细列表。
    """

    source_video: Path
    output_dir: Path
    manifest_path: Path | None
    video_width: int
    video_height: int
    video_fps: float
    video_duration_sec: float
    scene_count: int
    sampled_count: int
    dedup_dropped_count: int
    exported_count: int
    items: tuple[ExportedCandidate, ...]
    subject_filtered_count: int = 0
    subtitle_filtered_count: int = 0
    subtitle_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为完整可序列化的字典结构。"""
        return {
            "source_video": str(self.source_video),
            "output_dir": str(self.output_dir),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "video": {
                "width": self.video_width,
                "height": self.video_height,
                "fps": round(self.video_fps, 3),
                "duration_sec": round(self.video_duration_sec, 3),
            },
            "stats": {
                "scene_count": self.scene_count,
                "sampled_count": self.sampled_count,
                "dedup_dropped_count": self.dedup_dropped_count,
                "subject_filtered_count": self.subject_filtered_count,
                "subtitle_filtered_count": self.subtitle_filtered_count,
                "exported_count": self.exported_count,
            },
            "subtitle_source": self.subtitle_summary,
            "items": [item.to_dict() for item in self.items],
        }

    def to_json(self, indent: int = 2) -> str:
        """序列化为 UTF-8 友好的 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
