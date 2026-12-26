"""Phase 4C-1 本地 SQLite 素材库单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anime_meme.core.exceptions import ConfigError
from anime_meme.storage import AssetKind, AssetQuery, LibraryStore


def _write_sample_manifests(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    img1 = tmp_path / "ep01_01.png"
    img2 = tmp_path / "ep01_02.png"
    gif1 = tmp_path / "ep01_01.gif"
    img1.write_bytes(b"fake-png-1")
    img2.write_bytes(b"fake-png-2")
    gif1.write_bytes(b"fake-gif-1")

    static_manifest = tmp_path / "manifest.json"
    static_manifest.write_text(
        json.dumps(
            {
                "source_video": str(tmp_path / "nichijou_ep01.mkv"),
                "video": {"width": 1280, "height": 720, "fps": 23.976, "duration_sec": 1440.0},
                "items": [
                    {
                        "file_name": img1.name,
                        "file_path": str(img1),
                        "scene_index": 1,
                        "frame_index": 100,
                        "timestamp_sec": 4.2,
                        "format": "png",
                        "width": 512,
                        "height": 512,
                        "file_size_bytes": 10240,
                        "subject": {
                            "primary_subject": "human",
                            "matched_subjects": ["human"],
                            "has_front_face": True,
                            "front_face_score": 0.96,
                            "detections": [
                                {"kind": "face", "confidence": 0.96, "bbox": {"x1": 100, "y1": 80, "x2": 260, "y2": 240}}
                            ],
                        },
                        "expression": {
                            "intensity": 0.12,
                            "match_score": 0.98,
                            "primary_emotion": "calm",
                        },
                        "subtitle": {
                            "combined_score": 0.85,
                            "presence": {"has_subtitle": True},
                            "semantic": {"text": "我没事，很冷静"},
                        },
                    },
                    {
                        "file_name": img2.name,
                        "file_path": str(img2),
                        "scene_index": 2,
                        "frame_index": 260,
                        "timestamp_sec": 10.8,
                        "format": "png",
                        "width": 640,
                        "height": 360,
                        "file_size_bytes": 18432,
                        "subject": {
                            "primary_subject": "animal",
                            "matched_subjects": ["animal"],
                            "has_front_face": False,
                            "front_face_score": 0.0,
                            "detections": [],
                        },
                        "expression": {
                            "intensity": 0.88,
                            "match_score": 0.91,
                            "primary_emotion": "surprised",
                        },
                        "subtitle": {
                            "combined_score": 0.92,
                            "presence": {"has_subtitle": True},
                            "semantic": {"text": "什么？！不可能！"},
                        },
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    gif_manifest = tmp_path / "gif_manifest.json"
    gif_manifest.write_text(
        json.dumps(
            {
                "source_video": str(tmp_path / "nichijou_ep01.mkv"),
                "video": {"width": 1280, "height": 720, "fps": 23.976, "duration_sec": 1440.0},
                "items": [
                    {
                        "file_name": gif1.name,
                        "file_path": str(gif1),
                        "scene_index": 3,
                        "start_sec": 20.0,
                        "end_sec": 22.5,
                        "duration_sec": 2.5,
                        "fps": 15.0,
                        "frame_count": 37,
                        "width": 480,
                        "height": 360,
                        "format": "gif",
                        "file_size_bytes": 524288,
                        "dynamic_crop": {
                            "motion_envelope": {"bbox": {"x1": 100, "y1": 50, "x2": 600, "y2": 450}}
                        },
                        "subject": {
                            "primary_subject": "human",
                            "matched_subjects": ["human", "animal"],
                        },
                        "expression": {
                            "intensity": 0.85,
                            "match_score": 0.94,
                            "primary_emotion": "surprised",
                        },
                        "subtitle": {
                            "combined_score": 0.90,
                            "presence": {"has_subtitle": True},
                            "semantic": {"text": "快逃啊！"},
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return static_manifest, gif_manifest, img1, gif1


def test_library_store_import_idempotent_and_multi_dimensional_search(
    tmp_path: Path,
) -> None:
    """验证清单幂等入库（重复导入不产生重复行）与多维组合检索。"""
    static_m, gif_m, _, _ = _write_sample_manifests(tmp_path)
    db_path = tmp_path / "lib.db"

    with LibraryStore(db_path) as store:
        assert store.import_manifest_file(static_m) == 2
        assert store.import_manifest_file(gif_m) == 1
        # 重复导入应幂等更新而非重复插入
        assert store.import_manifest_file(static_m) == 2

        stats = store.get_stats()
        assert stats.video_count == 1
        assert stats.active_image_count == 2
        assert stats.active_gif_count == 1
        assert stats.total_assets == 3

        # 按类型 + 情绪 + 表情强度区间检索
        calm_imgs = store.query_assets(
            AssetQuery(
                kind=AssetKind.IMAGE,
                emotion="calm",
                max_expression_intensity=0.30,
            )
        )
        assert len(calm_imgs) == 1
        assert calm_imgs[0].primary_subject == "human"

        # 按字幕关键词搜索
        sub_hits = store.query_assets(AssetQuery(subtitle_contains="不可能"))
        assert len(sub_hits) == 1
        assert sub_hits[0].primary_subject == "animal"

        # 按次主体标签检索（GIF 的 matched_subjects 含 animal）
        animal_all = store.query_assets(AssetQuery(subject="animal"))
        assert len(animal_all) == 2


def test_library_store_character_rename_merge_and_search(tmp_path: Path) -> None:
    """验证角色创建、绑定、重命名、跨聚类合并以及按人物名称检索。"""
    static_m, gif_m, _, _ = _write_sample_manifests(tmp_path)
    with LibraryStore(tmp_path / "chars.db") as store:
        store.import_manifest_file(static_m)
        store.import_manifest_file(gif_m)
        all_assets = store.query_assets()
        assert len(all_assets) == 3

        store.upsert_character("char_001", "角色 A")
        store.upsert_character("char_002", "角色 B")
        store.assign_asset_character(all_assets[0].asset_id, "char_001")
        store.assign_asset_character(all_assets[2].asset_id, "char_002")

        renamed = store.rename_character("char_001", "东云名乃")
        assert renamed.display_name == "东云名乃"

        migrated = store.merge_characters("char_002", "char_001")
        assert migrated == 1

        chars = store.list_characters()
        assert len(chars) == 1
        assert chars[0].character_id == "char_001"
        assert chars[0].display_name == "东云名乃"
        assert chars[0].asset_count == 2

        by_name = store.query_assets(AssetQuery(character_query="名乃"))
        assert len(by_name) == 2
        assert all(item.character_name == "东云名乃" for item in by_name)

        with pytest.raises(ConfigError):
            store.merge_characters("char_001", "char_001")

        # 批量移出单条素材归属、删除单个角色与清空全部角色分组均不删除素材本身
        assert store.unassign_assets_character([all_assets[0].asset_id]) == 1
        assert store.list_characters()[0].asset_count == 1

        unassigned = store.delete_character("char_001")
        assert unassigned == 1
        assert store.list_characters() == []
        assert len(store.query_assets()) == 3

        store.upsert_character("char_010", "角色 X")
        store.upsert_character("char_011", "角色 Y")
        store.upsert_character("char_012", "角色 Z")
        store.assign_asset_character(all_assets[0].asset_id, "char_010")
        store.assign_asset_character(all_assets[1].asset_id, "char_011")
        store.assign_asset_character(all_assets[2].asset_id, "char_012")
        merged_chars, migrated = store.merge_characters_batch(
            ["char_011", "char_012"], "char_010"
        )
        assert merged_chars == 2
        assert migrated == 2
        assert len(store.list_characters()) == 1
        assert store.list_characters()[0].asset_count == 3

        deleted_chars, cleared_assets = store.clear_characters()
        assert deleted_chars == 1
        assert cleared_assets == 3
        assert store.list_characters() == []
        assert len(store.query_assets()) == 3


def test_library_store_soft_delete_restore_and_export(tmp_path: Path) -> None:
    """验证批量软删除、恢复与精选复制导出。"""
    static_m, _, img1, _ = _write_sample_manifests(tmp_path)
    with LibraryStore(tmp_path / "ops.db") as store:
        store.import_manifest_file(static_m)
        items = store.query_assets()
        target_id = items[0].asset_id

        assert store.soft_delete_assets([target_id]) == 1
        assert img1.exists()  # 软删除绝不删除磁盘原图
        assert len(store.query_assets()) == 1
        assert len(store.query_assets(AssetQuery(include_deleted=True))) == 2

        assert store.restore_assets([target_id]) == 1
        assert len(store.query_assets()) == 2

        export_dir = tmp_path / "picked"
        exported = store.export_assets([target_id], export_dir)
        assert len(exported) == 1
        assert exported[0].exists()
        assert exported[0].read_bytes() == b"fake-png-1"
