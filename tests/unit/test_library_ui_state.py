"""Phase 5B 纯 Python 素材库工作台状态校验、多维查询与秒级重裁单元测试（三端无头 CI 必跑）。"""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from PIL import Image

from anime_meme.core.config import (
    AnimatedFormat,
    AppConfig,
    GifCropMode,
    ImageFormat,
    MediaExportProfile,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.pipeline import run_gif_pipeline, run_mvp_pipeline
from anime_meme.storage import AssetKind, LibraryStore
from anime_meme.ui.library_state import (
    LibraryFilterState,
    ReprocessAssetSpec,
    execute_reprocess_asset,
    format_asset_card_caption,
    format_asset_detail_text,
    load_library_snapshot,
)


def _make_action_video(path: Path) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        cctx = getattr(stream, "cctx", stream.codec_context)
        cctx.width = 320
        cctx.height = 180
        cctx.pix_fmt = "yuv420p"
        for idx in range(16):
            img = np.full((180, 320, 3), (210, 224, 238), dtype=np.uint8)
            cv2.circle(img, (100 + idx * 7, 90), 34, (45, 85, 200), thickness=-1)
            cv2.rectangle(img, (18, 20), (80, 75), (180, 70, 60), thickness=-1)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_library_filter_state_validation_and_snapshot_query(tmp_path: Path) -> None:
    """验证筛选区间校验、快照加载、代表图挑选与详情文案格式化。"""
    bad = LibraryFilterState(min_expression=0.8, max_expression=0.3)
    with pytest.raises(ConfigError, match="下限"):
        bad.to_asset_query()

    vid = _make_action_video(tmp_path / "ep02.mp4")
    img_report = run_mvp_pipeline(vid, output_dir=tmp_path / "imgs", max_exports=2)
    gif_report = run_gif_pipeline(
        vid,
        config=AppConfig(
            export=MediaExportProfile(
                animated_format=AnimatedFormat.GIF,
                gif_fps=8,
                gif_max_duration_sec=2.0,
            )
        ),
        output_dir=tmp_path / "gifs",
        single_clip=True,
    )

    db_path = tmp_path / "lib.db"
    with LibraryStore(db_path) as store:
        store.import_mvp_report(img_report)
        store.import_gif_report(gif_report)
        all_rows = store.query_assets()
        assert len(all_rows) >= 2
        store.upsert_character("char_001", "东云名乃")
        store.assign_asset_character(all_rows[0].asset_id, "char_001")

    snap_all = load_library_snapshot(db_path)
    assert snap_all.stats.active_image_count >= 1
    assert snap_all.stats.active_gif_count == 1
    assert len(snap_all.characters) == 1
    assert "char_001" in snap_all.character_sample_files
    assert snap_all.character_sample_files["char_001"].exists()

    snap_gif = load_library_snapshot(db_path, LibraryFilterState(kind=AssetKind.GIF))
    assert len(snap_gif.assets) == 1
    assert snap_gif.assets[0].kind is AssetKind.GIF

    snap_char = load_library_snapshot(db_path, LibraryFilterState(character_query="东云名乃"))
    assert len(snap_char.assets) == 1
    assert "东云名乃" in format_asset_card_caption(snap_char.assets[0])
    detail = format_asset_detail_text(snap_char.assets[0])
    assert "东云名乃" in detail
    assert "ep02.mp4" in detail


def test_execute_reprocess_asset_static_and_gif(tmp_path: Path) -> None:
    """端到端验证素材库秒级重裁（静图 1:1 改比例 + 动图严格比例重编与原地更新）。"""
    vid = _make_action_video(tmp_path / "reproc.mp4")
    img_report = run_mvp_pipeline(vid, output_dir=tmp_path / "imgs", max_exports=1)
    gif_report = run_gif_pipeline(
        vid,
        config=AppConfig(
            export=MediaExportProfile(
                animated_format=AnimatedFormat.GIF,
                gif_fps=8,
                gif_max_duration_sec=2.0,
            )
        ),
        output_dir=tmp_path / "gifs",
        single_clip=True,
    )

    db_path = tmp_path / "reproc.db"
    with LibraryStore(db_path) as store:
        store.import_mvp_report(img_report)
        store.import_gif_report(gif_report)
        all_assets = store.query_assets()
        img_asset = next(a for a in all_assets if a.kind is AssetKind.IMAGE)
        gif_asset = next(a for a in all_assets if a.kind is AssetKind.GIF)

    # 1. 秒级重裁静图为 1:1 WebP（自动生成不覆盖原图的新路径）
    img_res = execute_reprocess_asset(
        ReprocessAssetSpec(
            db_path=str(db_path),
            asset_id=img_asset.asset_id,
            aspect_ratio="1:1",
            crop_padding=0.25,
            image_format=ImageFormat.WEBP,
            burn_subtitle=True,
            subtitle_text="重裁测试台词",
        )
    )
    assert img_res.output_path.exists()
    assert img_res.output_path != img_asset.file_path
    assert img_res.width == img_res.height
    with Image.open(img_res.output_path) as loaded:
        assert loaded.format == "WEBP"

    # 2. 秒级重编动图为严格 1:1 并原地更新库记录
    gif_res = execute_reprocess_asset(
        ReprocessAssetSpec(
            db_path=str(db_path),
            asset_id=gif_asset.asset_id,
            gif_crop_mode=GifCropMode.STRICT_RATIO_WITH_PADDING,
            aspect_ratio="1:1",
            gif_fps=6,
            update_record=True,
        )
    )
    assert gif_res.output_path.exists()
    assert gif_res.width == gif_res.height
    with LibraryStore(db_path) as store:
        refreshed = store.get_asset(gif_asset.asset_id)
        assert refreshed is not None
        assert refreshed.file_path == gif_res.output_path.resolve()
