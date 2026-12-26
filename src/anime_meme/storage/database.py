"""基于 Python 标准库 ``sqlite3`` 的跨平台本地素材库引擎。

提供静态图（``manifest.json``）与动图（``gif_manifest.json``）的幂等入库、
多维度组合检索（番剧/类型/主体/情绪/表情强度/字幕台词/角色名）、
角色命名与合并、批量软删除恢复以及精选合集导出能力。

严禁导入 PySide6。
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from anime_meme.core.exceptions import ConfigError, ExportError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.pipeline.gif_pipeline import GifPipelineReport
from anime_meme.core.pipeline.models import MvpPipelineReport
from anime_meme.storage.models import (
    AssetKind,
    AssetQuery,
    AssetRecord,
    CharacterRecord,
    LibraryStats,
    VideoRecord,
)

logger = get_logger(__name__)

SCHEMA_VERSION = "1"

_DDL_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS videos (
    video_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL UNIQUE,
    file_name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    fps REAL NOT NULL,
    duration_sec REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    character_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    asset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL UNIQUE,
    format TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    scene_index INTEGER NOT NULL DEFAULT 0,
    frame_index INTEGER,
    timestamp_sec REAL,
    start_sec REAL,
    end_sec REAL,
    duration_sec REAL,
    fps REAL,
    frame_count INTEGER,
    primary_subject TEXT,
    matched_subjects_json TEXT NOT NULL DEFAULT '[]',
    has_front_face INTEGER NOT NULL DEFAULT 0,
    front_face_score REAL NOT NULL DEFAULT 0.0,
    expression_intensity REAL,
    expression_match_score REAL,
    primary_emotion TEXT,
    subtitle_text TEXT NOT NULL DEFAULT '',
    subtitle_score REAL,
    subtitle_has_text INTEGER NOT NULL DEFAULT 0,
    character_id TEXT REFERENCES characters(character_id) ON DELETE SET NULL,
    detections_json TEXT NOT NULL DEFAULT '[]',
    crop_info_json TEXT,
    extra_metadata_json TEXT NOT NULL DEFAULT '{}',
    is_deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets(kind);
CREATE INDEX IF NOT EXISTS idx_assets_video_id ON assets(video_id);
CREATE INDEX IF NOT EXISTS idx_assets_subject ON assets(primary_subject);
CREATE INDEX IF NOT EXISTS idx_assets_emotion ON assets(primary_emotion);
CREATE INDEX IF NOT EXISTS idx_assets_character_id ON assets(character_id);
CREATE INDEX IF NOT EXISTS idx_assets_is_deleted ON assets(is_deleted);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LibraryStore:
    """本地 SQLite 素材库管理器（支持 ``with LibraryStore(...) as store:``）。"""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._init_schema()

    @property
    def db_path(self) -> Path:
        """返回数据库文件路径。"""
        return self._db_path

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(_DDL_SQL)
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
                ("schema_version", SCHEMA_VERSION),
            )

    def close(self) -> None:
        """显式关闭 SQLite 连接句柄（避免 Windows 文件锁残留）。"""
        self._conn.close()

    def __enter__(self) -> LibraryStore:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 视频与入库
    # ------------------------------------------------------------------

    def _upsert_video(
        self,
        source_path: str | Path,
        *,
        width: int,
        height: int,
        fps: float,
        duration_sec: float,
    ) -> int:
        resolved = str(Path(source_path).resolve())
        file_name = Path(source_path).name
        now = _utc_now_iso()
        self._conn.execute(
            """
            INSERT INTO videos(source_path, file_name, width, height, fps, duration_sec, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_path) DO UPDATE SET
                file_name = excluded.file_name,
                width = excluded.width,
                height = excluded.height,
                fps = excluded.fps,
                duration_sec = excluded.duration_sec
            """,
            (resolved, file_name, int(width), int(height), float(fps), float(duration_sec), now),
        )
        row = self._conn.execute(
            "SELECT video_id FROM videos WHERE source_path = ?",
            (resolved,),
        ).fetchone()
        assert row is not None
        return int(row["video_id"])

    def list_videos(self) -> list[VideoRecord]:
        """列出库内全部已入库的源视频记录。"""
        rows = self._conn.execute(
            "SELECT * FROM videos ORDER BY video_id ASC"
        ).fetchall()
        return [
            VideoRecord(
                video_id=int(r["video_id"]),
                source_path=Path(str(r["source_path"])),
                file_name=str(r["file_name"]),
                width=int(r["width"]),
                height=int(r["height"]),
                fps=float(r["fps"]),
                duration_sec=float(r["duration_sec"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def _upsert_asset_dict(
        self,
        video_id: int,
        kind: AssetKind,
        item: dict[str, Any],
    ) -> None:
        now = _utc_now_iso()
        raw_path = str(item.get("file_path") or "")
        if not raw_path:
            raise ConfigError("入库条目缺少 file_path 字段")
        resolved_path = str(Path(raw_path).resolve())
        file_name = str(item.get("file_name") or Path(raw_path).name)

        subject_info = item.get("subject") if isinstance(item.get("subject"), dict) else {}
        primary_subject = subject_info.get("primary_subject")
        matched_subjects = subject_info.get("matched_subjects") or []
        has_front_face = 1 if subject_info.get("has_front_face") else 0
        front_face_score = float(subject_info.get("front_face_score") or 0.0)
        detections = subject_info.get("detections") or []

        expr_info = item.get("expression") if isinstance(item.get("expression"), dict) else {}
        expr_intensity = (
            float(expr_info["intensity"]) if "intensity" in expr_info else None
        )
        expr_match = (
            float(expr_info["match_score"]) if "match_score" in expr_info else None
        )
        primary_emotion = expr_info.get("primary_emotion")

        sub_info = item.get("subtitle") if isinstance(item.get("subtitle"), dict) else {}
        sub_presence = sub_info.get("presence") if isinstance(sub_info.get("presence"), dict) else {}
        sub_semantic = sub_info.get("semantic") if isinstance(sub_info.get("semantic"), dict) else {}
        subtitle_text = str(sub_semantic.get("text") or "")
        subtitle_score = (
            float(sub_info["combined_score"]) if "combined_score" in sub_info else None
        )
        subtitle_has_text = 1 if sub_presence.get("has_subtitle") else 0

        crop_info = (
            item.get("crop_region")
            if kind is AssetKind.IMAGE
            else item.get("dynamic_crop")
        )
        extra_meta = {
            "sample_reason": item.get("sample_reason"),
            "sharpness": item.get("sharpness"),
            "motion_score": item.get("motion_score"),
            "sha256": item.get("sha256"),
            "phash_hex": item.get("phash_hex"),
            "degraded_steps": item.get("degraded_steps"),
            "expression": expr_info or None,
            "subtitle": sub_info or None,
            "top_tags": subject_info.get("top_tags") if subject_info else None,
        }

        self._conn.execute(
            """
            INSERT INTO assets(
                video_id, kind, file_name, file_path, format, width, height, file_size_bytes,
                scene_index, frame_index, timestamp_sec, start_sec, end_sec, duration_sec,
                fps, frame_count, primary_subject, matched_subjects_json, has_front_face,
                front_face_score, expression_intensity, expression_match_score, primary_emotion,
                subtitle_text, subtitle_score, subtitle_has_text, detections_json,
                crop_info_json, extra_metadata_json, is_deleted, created_at, updated_at
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, 0, ?, ?
            )
            ON CONFLICT(file_path) DO UPDATE SET
                video_id = excluded.video_id,
                file_name = excluded.file_name,
                format = excluded.format,
                width = excluded.width,
                height = excluded.height,
                file_size_bytes = excluded.file_size_bytes,
                scene_index = excluded.scene_index,
                frame_index = excluded.frame_index,
                timestamp_sec = excluded.timestamp_sec,
                start_sec = excluded.start_sec,
                end_sec = excluded.end_sec,
                duration_sec = excluded.duration_sec,
                fps = excluded.fps,
                frame_count = excluded.frame_count,
                primary_subject = excluded.primary_subject,
                matched_subjects_json = excluded.matched_subjects_json,
                has_front_face = excluded.has_front_face,
                front_face_score = excluded.front_face_score,
                expression_intensity = excluded.expression_intensity,
                expression_match_score = excluded.expression_match_score,
                primary_emotion = excluded.primary_emotion,
                subtitle_text = excluded.subtitle_text,
                subtitle_score = excluded.subtitle_score,
                subtitle_has_text = excluded.subtitle_has_text,
                detections_json = excluded.detections_json,
                crop_info_json = excluded.crop_info_json,
                extra_metadata_json = excluded.extra_metadata_json,
                updated_at = excluded.updated_at
            """,
            (
                video_id,
                kind.value,
                file_name,
                resolved_path,
                str(item.get("format") or ""),
                int(item.get("width") or 0),
                int(item.get("height") or 0),
                int(item.get("file_size_bytes") or 0),
                int(item.get("scene_index") or 0),
                int(item["frame_index"]) if item.get("frame_index") is not None else None,
                float(item["timestamp_sec"]) if item.get("timestamp_sec") is not None else None,
                float(item["start_sec"]) if item.get("start_sec") is not None else None,
                float(item["end_sec"]) if item.get("end_sec") is not None else None,
                float(item["duration_sec"]) if item.get("duration_sec") is not None else None,
                float(item["fps"]) if item.get("fps") is not None else None,
                int(item["frame_count"]) if item.get("frame_count") is not None else None,
                primary_subject,
                json.dumps(list(matched_subjects), ensure_ascii=False),
                has_front_face,
                front_face_score,
                expr_intensity,
                expr_match,
                primary_emotion,
                subtitle_text,
                subtitle_score,
                subtitle_has_text,
                json.dumps(list(detections), ensure_ascii=False),
                json.dumps(crop_info, ensure_ascii=False) if crop_info is not None else None,
                json.dumps(extra_meta, ensure_ascii=False),
                now,
                now,
            ),
        )

    def import_manifest_dict(self, payload: dict[str, Any]) -> int:
        """从 ``manifest.json`` 或 ``gif_manifest.json`` 字典结构幂等导入素材，返回入库条数。"""
        source_video = payload.get("source_video")
        video_meta = payload.get("video")
        items = payload.get("items")
        if not source_video or not isinstance(video_meta, dict) or not isinstance(items, list):
            raise ConfigError("清单数据结构无效：缺少 source_video / video / items 字段")

        # 自动判断清单类型：动图条目含 dynamic_crop 或 start_sec+end_sec，静态图含 timestamp_sec
        count = 0
        with self._conn:
            video_id = self._upsert_video(
                source_video,
                width=int(video_meta.get("width") or 0),
                height=int(video_meta.get("height") or 0),
                fps=float(video_meta.get("fps") or 0.0),
                duration_sec=float(video_meta.get("duration_sec") or 0.0),
            )
            for item in items:
                if not isinstance(item, dict):
                    continue
                is_gif = (
                    "dynamic_crop" in item
                    or ("start_sec" in item and "end_sec" in item)
                    or str(item.get("format") or "").lower() in ("gif", "apng")
                )
                kind = AssetKind.GIF if is_gif else AssetKind.IMAGE
                self._upsert_asset_dict(video_id, kind, item)
                count += 1

        logger.info("已导入素材至 SQLite (%s): %d 条", self._db_path.name, count)
        return count

    def import_mvp_report(self, report: MvpPipelineReport) -> int:
        """将静态表情包流水线报告直接写入素材库。"""
        return self.import_manifest_dict(report.to_dict())

    def import_gif_report(self, report: GifPipelineReport) -> int:
        """将动图表情包流水线报告直接写入素材库。"""
        return self.import_manifest_dict(report.to_dict())

    def import_manifest_file(self, manifest_path: str | Path) -> int:
        """从磁盘 ``manifest.json`` 或 ``gif_manifest.json`` 导入素材。"""
        path = Path(manifest_path)
        if not path.exists() or not path.is_file():
            raise ConfigError(f"清单文件不存在: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"读取或解析清单文件失败 ({path}): {exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"清单文件内容必须为 JSON 对象: {path}")
        return self.import_manifest_dict(payload)

    # ------------------------------------------------------------------
    # 查询与读取
    # ------------------------------------------------------------------

    def _row_to_asset(self, row: sqlite3.Row) -> AssetRecord:
        matched_subjects = tuple(json.loads(str(row["matched_subjects_json"] or "[]")))
        detections = tuple(json.loads(str(row["detections_json"] or "[]")))
        crop_raw = row["crop_info_json"]
        crop_info = json.loads(str(crop_raw)) if crop_raw else None
        extra_meta = json.loads(str(row["extra_metadata_json"] or "{}"))
        return AssetRecord(
            asset_id=int(row["asset_id"]),
            video_id=int(row["video_id"]),
            source_video_path=Path(str(row["source_path"])),
            kind=AssetKind(str(row["kind"])),
            file_name=str(row["file_name"]),
            file_path=Path(str(row["file_path"])),
            format=str(row["format"]),
            width=int(row["width"]),
            height=int(row["height"]),
            file_size_bytes=int(row["file_size_bytes"]),
            scene_index=int(row["scene_index"]),
            frame_index=int(row["frame_index"]) if row["frame_index"] is not None else None,
            timestamp_sec=float(row["timestamp_sec"]) if row["timestamp_sec"] is not None else None,
            start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
            end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
            duration_sec=float(row["duration_sec"]) if row["duration_sec"] is not None else None,
            fps=float(row["fps"]) if row["fps"] is not None else None,
            frame_count=int(row["frame_count"]) if row["frame_count"] is not None else None,
            primary_subject=str(row["primary_subject"]) if row["primary_subject"] is not None else None,
            matched_subjects=matched_subjects,
            has_front_face=bool(row["has_front_face"]),
            front_face_score=float(row["front_face_score"] or 0.0),
            expression_intensity=(
                float(row["expression_intensity"])
                if row["expression_intensity"] is not None
                else None
            ),
            expression_match_score=(
                float(row["expression_match_score"])
                if row["expression_match_score"] is not None
                else None
            ),
            primary_emotion=str(row["primary_emotion"]) if row["primary_emotion"] is not None else None,
            subtitle_text=str(row["subtitle_text"] or ""),
            subtitle_score=float(row["subtitle_score"]) if row["subtitle_score"] is not None else None,
            subtitle_has_text=bool(row["subtitle_has_text"]),
            character_id=str(row["character_id"]) if row["character_id"] is not None else None,
            character_name=str(row["character_name"]) if row["character_name"] is not None else None,
            detections=detections,
            crop_info=crop_info,
            extra_metadata=extra_meta,
            is_deleted=bool(row["is_deleted"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def get_asset(self, asset_id: int) -> AssetRecord | None:
        """按主键 ``asset_id`` 读取单条素材记录。"""
        row = self._conn.execute(
            """
            SELECT a.*, v.source_path, c.display_name AS character_name
            FROM assets a
            JOIN videos v ON v.video_id = a.video_id
            LEFT JOIN characters c ON c.character_id = a.character_id
            WHERE a.asset_id = ?
            """,
            (int(asset_id),),
        ).fetchone()
        return self._row_to_asset(row) if row is not None else None

    def query_assets(self, query: AssetQuery | None = None) -> list[AssetRecord]:
        """按多维条件组合检索素材（支持番剧名、主体、情绪、表情区间、台词关键词、角色名）。"""
        q = query if query is not None else AssetQuery()
        clauses: list[str] = []
        params: list[Any] = []

        if not q.include_deleted:
            clauses.append("a.is_deleted = 0")
        if q.kind is not None:
            clauses.append("a.kind = ?")
            params.append(q.kind.value)
        if q.video_name_contains:
            clauses.append("(v.file_name LIKE ? OR v.source_path LIKE ?)")
            like_v = f"%{q.video_name_contains}%"
            params.extend([like_v, like_v])
        if q.subject:
            subj = q.subject.strip().lower()
            clauses.append("(a.primary_subject = ? OR a.matched_subjects_json LIKE ?)")
            params.extend([subj, f'%"{subj}"%'])
        if q.emotion:
            clauses.append("a.primary_emotion = ?")
            params.append(q.emotion.strip().lower())
        if q.min_expression_intensity is not None:
            clauses.append("a.expression_intensity >= ?")
            params.append(float(q.min_expression_intensity))
        if q.max_expression_intensity is not None:
            clauses.append("a.expression_intensity <= ?")
            params.append(float(q.max_expression_intensity))
        if q.subtitle_contains:
            clauses.append("a.subtitle_text LIKE ?")
            params.append(f"%{q.subtitle_contains}%")
        if q.has_subtitle is not None:
            clauses.append("a.subtitle_has_text = ?")
            params.append(1 if q.has_subtitle else 0)
        if q.character_query:
            cq = q.character_query.strip()
            clauses.append("(a.character_id = ? OR c.display_name LIKE ?)")
            params.extend([cq, f"%{cq}%"])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit = max(1, int(q.limit))
        offset = max(0, int(q.offset))

        sql = f"""
            SELECT a.*, v.source_path, c.display_name AS character_name
            FROM assets a
            JOIN videos v ON v.video_id = a.video_id
            LEFT JOIN characters c ON c.character_id = a.character_id
            {where_sql}
            ORDER BY a.video_id ASC, COALESCE(a.timestamp_sec, a.start_sec, 0.0) ASC, a.asset_id ASC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_asset(row) for row in rows]

    def update_asset_output(
        self,
        asset_id: int,
        *,
        file_path: str | Path,
        width: int,
        height: int,
        fmt: str,
        file_size_bytes: int,
        crop_info: dict[str, Any] | None = None,
        fps: float | None = None,
        frame_count: int | None = None,
        duration_sec: float | None = None,
    ) -> AssetRecord:
        """在秒级重裁或重编码后原地更新素材记录的文件路径与规格信息。"""
        existing = self.get_asset(asset_id)
        if existing is None:
            raise ConfigError(f"素材记录 #{asset_id} 不存在")

        resolved = Path(file_path).resolve()
        now = _utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE assets
                SET file_name = ?,
                    file_path = ?,
                    format = ?,
                    width = ?,
                    height = ?,
                    file_size_bytes = ?,
                    crop_info_json = COALESCE(?, crop_info_json),
                    fps = COALESCE(?, fps),
                    frame_count = COALESCE(?, frame_count),
                    duration_sec = COALESCE(?, duration_sec),
                    updated_at = ?
                WHERE asset_id = ?
                """,
                (
                    resolved.name,
                    str(resolved),
                    fmt,
                    int(width),
                    int(height),
                    int(file_size_bytes),
                    json.dumps(crop_info, ensure_ascii=False) if crop_info is not None else None,
                    fps,
                    frame_count,
                    duration_sec,
                    now,
                    int(asset_id),
                ),
            )
        updated = self.get_asset(asset_id)
        assert updated is not None
        return updated

    # ------------------------------------------------------------------
    # 角色命名、合并与归属（供 Phase 4C-2 CCIP 角色聚类直接复用）
    # ------------------------------------------------------------------

    def upsert_character(
        self,
        character_id: str,
        display_name: str,
        *,
        notes: str = "",
    ) -> CharacterRecord:
        """创建或更新角色记录。"""
        cid = character_id.strip()
        name = display_name.strip()
        if not cid or not name:
            raise ConfigError("character_id 与 display_name 均不能为空")

        now = _utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO characters(character_id, display_name, notes, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(character_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    notes = excluded.notes
                """,
                (cid, name, notes.strip(), now),
            )
        return self._get_character_required(cid)

    def _get_character_required(self, character_id: str) -> CharacterRecord:
        row = self._conn.execute(
            """
            SELECT c.*, COUNT(a.asset_id) AS asset_count
            FROM characters c
            LEFT JOIN assets a ON a.character_id = c.character_id AND a.is_deleted = 0
            WHERE c.character_id = ?
            GROUP BY c.character_id
            """,
            (character_id,),
        ).fetchone()
        if row is None:
            raise ConfigError(f"角色 {character_id!r} 不存在")
        return CharacterRecord(
            character_id=str(row["character_id"]),
            display_name=str(row["display_name"]),
            notes=str(row["notes"] or ""),
            asset_count=int(row["asset_count"] or 0),
            created_at=str(row["created_at"]),
        )

    def list_characters(self) -> list[CharacterRecord]:
        """列出全部角色及其有效素材数量。"""
        rows = self._conn.execute(
            """
            SELECT c.*, COUNT(a.asset_id) AS asset_count
            FROM characters c
            LEFT JOIN assets a ON a.character_id = c.character_id AND a.is_deleted = 0
            GROUP BY c.character_id
            ORDER BY asset_count DESC, c.character_id ASC
            """
        ).fetchall()
        return [
            CharacterRecord(
                character_id=str(r["character_id"]),
                display_name=str(r["display_name"]),
                notes=str(r["notes"] or ""),
                asset_count=int(r["asset_count"] or 0),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def rename_character(self, character_id: str, new_display_name: str) -> CharacterRecord:
        """重命名已有角色（如把 ``char_001`` 改为“东云名乃”）。"""
        name = new_display_name.strip()
        if not name:
            raise ConfigError("新角色名称不能为空")
        _ = self._get_character_required(character_id)
        with self._conn:
            self._conn.execute(
                "UPDATE characters SET display_name = ? WHERE character_id = ?",
                (name, character_id),
            )
        return self._get_character_required(character_id)

    def assign_asset_character(
        self,
        asset_id: int,
        character_id: str | None,
    ) -> None:
        """将指定素材绑定到某个角色（或传 None 解除绑定）。"""
        if self.get_asset(asset_id) is None:
            raise ConfigError(f"素材记录 #{asset_id} 不存在")
        if character_id is not None:
            _ = self._get_character_required(character_id)
        now = _utc_now_iso()
        with self._conn:
            self._conn.execute(
                "UPDATE assets SET character_id = ?, updated_at = ? WHERE asset_id = ?",
                (character_id, now, int(asset_id)),
            )

    def merge_characters(
        self,
        source_character_id: str,
        target_character_id: str,
    ) -> int:
        """将 ``source_character_id`` 合并入 ``target_character_id``，返回迁移的素材条数。"""
        if source_character_id == target_character_id:
            raise ConfigError("不能将角色合并到自身")
        _ = self._get_character_required(source_character_id)
        _ = self._get_character_required(target_character_id)
        now = _utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE assets SET character_id = ?, updated_at = ? WHERE character_id = ?",
                (target_character_id, now, source_character_id),
            )
            migrated = int(cur.rowcount)
            self._conn.execute(
                "DELETE FROM characters WHERE character_id = ?",
                (source_character_id,),
            )
        return migrated

    def merge_characters_batch(
        self,
        source_character_ids: Sequence[str],
        target_character_id: str,
    ) -> tuple[int, int]:
        """在单次事务中将多个源角色一次性合并入目标角色。

        Args:
            source_character_ids: 待合并掉的源角色 ID 序列（自动去重并忽略与目标相同的项）。
            target_character_id: 合并后保留的目标角色 ID。

        Returns:
            tuple[int, int]: ``(合并删除的源角色数量, 迁移的素材总条数)``。
        """
        _ = self._get_character_required(target_character_id)
        sources: list[str] = []
        for cid in source_character_ids:
            clean = cid.strip()
            if clean and clean != target_character_id and clean not in sources:
                _ = self._get_character_required(clean)
                sources.append(clean)
        if not sources:
            raise ConfigError("请至少选择 1 个不同于目标角色的源角色进行合并")

        now = _utc_now_iso()
        placeholders = ",".join("?" for _ in sources)
        with self._conn:
            cur_assets = self._conn.execute(
                f"UPDATE assets SET character_id = ?, updated_at = ? "
                f"WHERE character_id IN ({placeholders})",
                [target_character_id, now, *sources],
            )
            migrated = int(cur_assets.rowcount)
            cur_chars = self._conn.execute(
                f"DELETE FROM characters WHERE character_id IN ({placeholders})",
                sources,
            )
            merged_char_count = int(cur_chars.rowcount)
        return (merged_char_count, migrated)

    def delete_character(self, character_id: str) -> int:
        """删除指定角色分组并解除其名下素材的角色绑定（绝不删除素材本身），返回解绑条数。"""
        _ = self._get_character_required(character_id)
        now = _utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE assets SET character_id = NULL, updated_at = ? WHERE character_id = ?",
                (now, character_id),
            )
            unassigned = int(cur.rowcount)
            self._conn.execute(
                "DELETE FROM characters WHERE character_id = ?",
                (character_id,),
            )
        return unassigned

    def clear_characters(self) -> tuple[int, int]:
        """清空全部角色分组并解除所有素材的角色绑定（绝不删除素材本身）。

        Returns:
            tuple[int, int]: ``(删除的角色分组数, 解绑的素材条数)``。
        """
        now = _utc_now_iso()
        with self._conn:
            cur_assets = self._conn.execute(
                "UPDATE assets SET character_id = NULL, updated_at = ? WHERE character_id IS NOT NULL",
                (now,),
            )
            unassigned = int(cur_assets.rowcount)
            cur_chars = self._conn.execute("DELETE FROM characters")
            deleted_chars = int(cur_chars.rowcount)
        return (deleted_chars, unassigned)

    def unassign_assets_character(self, asset_ids: Sequence[int]) -> int:
        """批量解除指定素材的角色归属（恢复为未归类），返回受影响条数。"""
        ids = [int(i) for i in asset_ids]
        if not ids:
            return 0
        now = _utc_now_iso()
        placeholders = ",".join("?" for _ in ids)
        with self._conn:
            cur = self._conn.execute(
                f"UPDATE assets SET character_id = NULL, updated_at = ? "
                f"WHERE asset_id IN ({placeholders}) AND character_id IS NOT NULL",
                [now, *ids],
            )
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # 软删除、恢复、精选导出与统计
    # ------------------------------------------------------------------

    def soft_delete_assets(self, asset_ids: Sequence[int]) -> int:
        """批量软删除素材（仅标记 ``is_deleted=1``，不直接删磁盘文件以防误删）。"""
        ids = [int(i) for i in asset_ids]
        if not ids:
            return 0
        now = _utc_now_iso()
        placeholders = ",".join("?" for _ in ids)
        with self._conn:
            cur = self._conn.execute(
                f"UPDATE assets SET is_deleted = 1, updated_at = ? WHERE asset_id IN ({placeholders}) AND is_deleted = 0",
                [now, *ids],
            )
            return int(cur.rowcount)

    def restore_assets(self, asset_ids: Sequence[int]) -> int:
        """批量恢复已软删除的素材。"""
        ids = [int(i) for i in asset_ids]
        if not ids:
            return 0
        now = _utc_now_iso()
        placeholders = ",".join("?" for _ in ids)
        with self._conn:
            cur = self._conn.execute(
                f"UPDATE assets SET is_deleted = 0, updated_at = ? WHERE asset_id IN ({placeholders}) AND is_deleted = 1",
                [now, *ids],
            )
            return int(cur.rowcount)

    def export_assets(
        self,
        asset_ids: Sequence[int],
        dest_dir: str | Path,
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        """将指定素材批量复制导出到目标精选目录。"""
        target_dir = Path(dest_dir)
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ExportError(f"创建导出目录失败 ({target_dir}): {exc}") from exc

        exported: list[Path] = []
        for aid in asset_ids:
            rec = self.get_asset(int(aid))
            if rec is None:
                raise ConfigError(f"素材记录 #{aid} 不存在")
            if not rec.file_path.exists():
                raise ExportError(f"素材源文件不存在，无法导出: {rec.file_path}")
            dest_path = target_dir / rec.file_name
            if dest_path.exists() and not overwrite:
                stem = rec.file_path.stem
                suffix = rec.file_path.suffix
                dest_path = target_dir / f"{stem}_id{rec.asset_id}{suffix}"
            try:
                shutil.copy2(rec.file_path, dest_path)
            except OSError as exc:
                raise ExportError(f"复制导出素材失败 ({rec.file_path} -> {dest_path}): {exc}") from exc
            exported.append(dest_path)
        return exported

    def get_stats(self) -> LibraryStats:
        """返回素材库整体汇总统计。"""
        video_count = int(
            self._conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        )
        total_assets = int(
            self._conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        )
        active_images = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM assets WHERE kind = ? AND is_deleted = 0",
                (AssetKind.IMAGE.value,),
            ).fetchone()[0]
        )
        active_gifs = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM assets WHERE kind = ? AND is_deleted = 0",
                (AssetKind.GIF.value,),
            ).fetchone()[0]
        )
        deleted_count = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM assets WHERE is_deleted = 1"
            ).fetchone()[0]
        )
        character_count = int(
            self._conn.execute("SELECT COUNT(*) FROM characters").fetchone()[0]
        )
        return LibraryStats(
            db_path=self._db_path,
            video_count=video_count,
            total_assets=total_assets,
            active_image_count=active_images,
            active_gif_count=active_gifs,
            deleted_count=deleted_count,
            character_count=character_count,
        )
