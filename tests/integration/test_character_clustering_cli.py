"""Phase 4C-2 跨镜头角色聚类、参考图认人与按人物名称检索的集成测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anime_meme.cli import main as cli_main
from anime_meme.core.anime_ai import CcipOnnxExtractor, compute_cosine_distance_matrix
from anime_meme.services import (
    cluster_library_characters,
    match_library_character_by_reference,
)
from anime_meme.storage import AssetQuery, LibraryStore


class _MockColorSignatureExtractor:
    """用图像 RGB 均值模拟 CCIP 特征提取器，离线验证完整聚类与参考图认人链路。"""

    @property
    def default_threshold(self) -> float:
        return 0.12

    def extract_embedding(self, rgb: np.ndarray) -> np.ndarray:
        return np.asarray(rgb.mean(axis=(0, 1)), dtype=np.float32)

    def compute_distance_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        return compute_cosine_distance_matrix(embeddings)


def _save_solid_png(path: Path, color: tuple[int, int, int]) -> None:
    Image.fromarray(np.full((96, 96, 3), color, dtype=np.uint8), mode="RGB").save(path)


def _save_solid_gif(path: Path, color: tuple[int, int, int]) -> None:
    f1 = Image.fromarray(np.full((96, 96, 3), color, dtype=np.uint8), mode="RGB")
    f2 = Image.fromarray(np.full((96, 96, 3), color, dtype=np.uint8), mode="RGB")
    f1.save(path, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)


def _seed_library_with_two_characters_and_cat(tmp_path: Path) -> tuple[Path, Path]:
    """构建含 3 条角色 A（含 1 GIF）、2 条角色 B 与 1 条动物猫的测试 SQLite 库。"""
    img_a1 = tmp_path / "char_a_1.png"
    img_a2 = tmp_path / "char_a_2.png"
    gif_a3 = tmp_path / "char_a_3.gif"
    img_b1 = tmp_path / "char_b_1.png"
    img_b2 = tmp_path / "char_b_2.png"
    img_cat = tmp_path / "sakamoto_cat.png"

    _save_solid_png(img_a1, (230, 50, 55))
    _save_solid_png(img_a2, (220, 60, 50))
    _save_solid_gif(gif_a3, (235, 45, 60))
    _save_solid_png(img_b1, (45, 70, 235))
    _save_solid_png(img_b2, (55, 65, 225))
    _save_solid_png(img_cat, (30, 30, 35))

    static_manifest = {
        "source_video": str(tmp_path / "nichijou_ep01.mkv"),
        "video": {"width": 1280, "height": 720, "fps": 24.0, "duration_sec": 1440.0},
        "items": [
            {
                "file_name": p.name,
                "file_path": str(p),
                "scene_index": idx,
                "frame_index": idx * 24,
                "timestamp_sec": float(idx + 1),
                "format": "png",
                "width": 96,
                "height": 96,
                "file_size_bytes": p.stat().st_size,
                "crop_region": {"x1": 0, "y1": 0, "x2": 96, "y2": 96},
                "subject": {
                    "primary_subject": subj,
                    "matched_subjects": [subj],
                    "has_front_face": subj == "human",
                    "front_face_score": 0.95 if subj == "human" else 0.0,
                    "detections": [],
                },
            }
            for idx, (p, subj) in enumerate(
                [
                    (img_a1, "human"),
                    (img_a2, "human"),
                    (img_b1, "human"),
                    (img_b2, "human"),
                    (img_cat, "animal"),
                ]
            )
        ],
    }
    gif_manifest = {
        "source_video": str(tmp_path / "nichijou_ep01.mkv"),
        "video": {"width": 1280, "height": 720, "fps": 24.0, "duration_sec": 1440.0},
        "items": [
            {
                "file_name": gif_a3.name,
                "file_path": str(gif_a3),
                "scene_index": 10,
                "start_sec": 10.0,
                "end_sec": 12.0,
                "duration_sec": 2.0,
                "fps": 10.0,
                "frame_count": 2,
                "width": 96,
                "height": 96,
                "format": "gif",
                "file_size_bytes": gif_a3.stat().st_size,
                "dynamic_crop": {"motion_envelope": {"bbox": {"x1": 0, "y1": 0, "x2": 96, "y2": 96}}},
                "subject": {
                    "primary_subject": "human",
                    "matched_subjects": ["human"],
                },
            }
        ],
    }

    db_path = tmp_path / "chars_e2e.db"
    with LibraryStore(db_path) as store:
        store.import_manifest_dict(static_manifest)
        store.import_manifest_dict(gif_manifest)
    return db_path, img_b1


def test_cluster_library_characters_skips_animals_and_supports_rename_and_search(
    tmp_path: Path,
) -> None:
    """验证自动聚类跳过动物猫、把 2 位角色（含 GIF）准确分簇、改名后按名字检索全集。"""
    db_path, _ = _seed_library_with_two_characters_and_cat(tmp_path)
    extractor = _MockColorSignatureExtractor()

    with LibraryStore(db_path) as store:
        report = cluster_library_characters(store, extractor, min_cluster_size=2)
        assert report.evaluated_assets == 5
        assert report.skipped_non_human == 1
        assert len(report.clusters) == 2

        # 角色 A 共 3 条（2 PNG + 1 GIF）应排第一位 char_001，角色 B 共 2 条排 char_002
        c1, c2 = report.clusters[0], report.clusters[1]
        assert c1.character_id == "char_001"
        assert len(c1.asset_ids) == 3
        assert c2.character_id == "char_002"
        assert len(c2.asset_ids) == 2

        store.rename_character("char_001", "东云名乃")
        nano_assets = store.query_assets(AssetQuery(character_query="名乃"))
        assert len(nano_assets) == 3
        kinds = {item.kind.value for item in nano_assets}
        assert kinds == {"image", "gif"}


def test_match_library_character_by_reference_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证通过 CLI library match-character 用参考图定向认人并按名字检索。"""
    db_path, _ = _seed_library_with_two_characters_and_cat(tmp_path)
    ref_b = tmp_path / "ref_hakase.png"
    _save_solid_png(ref_b, (50, 68, 230))

    # 1. 直接调用服务验证参考图认人
    with LibraryStore(db_path) as store:
        rep = match_library_character_by_reference(
            store,
            _MockColorSignatureExtractor(),
            ref_b,
            "博士",
        )
        assert len(rep.matched_asset_ids) == 2
        assert rep.display_name == "博士"

    # 2. 通过 CLI match-character + library search --character 端到端验证
    monkeypatch.setattr(
        CcipOnnxExtractor,
        "from_model_manager",
        classmethod(lambda cls, _mgr, **_kw: _MockColorSignatureExtractor()),
    )
    ref_a = tmp_path / "ref_nano.png"
    _save_solid_png(ref_a, (228, 52, 55))

    assert (
        cli_main(
            [
                "library",
                "match-character",
                str(ref_a),
                "东云名乃",
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "library",
                "search",
                "--db",
                str(db_path),
                "--character",
                "东云名乃",
                "--json",
            ]
        )
        == 0
    )
    matched_json = json.loads(capsys.readouterr().out)
    assert len(matched_json) == 3
    assert all(item["character_name"] == "东云名乃" for item in matched_json)
