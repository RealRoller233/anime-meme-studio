"""Phase 5A 纯 Python GUI 状态校验与配置映射单元测试（三端无头 CI 必跑）。"""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from anime_meme.core.config import (
    AnimatedFormat,
    ExpressionPreset,
    GifCropMode,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.subtitle import EmbeddedSubtitleStreamInfo
from anime_meme.storage import LibraryStore
from anime_meme.ui.state import (
    ExtractMode,
    ExtractTaskSpec,
    execute_extract_task,
    format_embedded_track_label,
)


def _make_mini_mp4(path: Path) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        cctx = getattr(stream, "cctx", stream.codec_context)
        cctx.width = 320
        cctx.height = 180
        cctx.pix_fmt = "yuv420p"
        for idx in range(16):
            img = np.full((180, 320, 3), (200, 215, 230), dtype=np.uint8)
            cv2.circle(img, (120 + idx * 5, 90), 32, (40, 80, 190), thickness=-1)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_extract_task_spec_validation_and_app_config_mapping(tmp_path: Path) -> None:
    """验证 GUI 表单规格校验与 AppConfig 映射（涵盖 4 项核心产品约束）。"""
    dummy_vid = tmp_path / "ep01.mkv"
    dummy_vid.write_bytes(b"placeholder")

    # 缺失视频路径报错
    bad_spec = ExtractTaskSpec(
        mode=ExtractMode.STATIC_IMAGE,
        video_path=str(tmp_path / "missing.mkv"),
        output_dir=str(tmp_path / "out"),
    )
    with pytest.raises(ConfigError):
        bad_spec.validate()

    # 空主体多选报错
    no_subj = ExtractTaskSpec(
        mode=ExtractMode.STATIC_IMAGE,
        video_path=str(dummy_vid),
        output_dir=str(tmp_path / "out"),
        subjects=(),
    )
    with pytest.raises(ConfigError):
        no_subj.validate()

    # 合法 GIF 规格正确映射到 AppConfig
    gif_spec = ExtractTaskSpec(
        mode=ExtractMode.ANIMATED_GIF,
        video_path=str(dummy_vid),
        output_dir=str(tmp_path / "gif_out"),
        subjects=(SubjectCategory.HUMAN, SubjectCategory.ANIMAL),
        expression_preset=ExpressionPreset.LOW,
        expression_preference=0.15,
        subtitle_mode=SubtitleMode.NO_SUBTITLE_PRIORITY,
        subtitle_strict=True,
        animated_format=AnimatedFormat.WEBP,
        gif_crop_mode=GifCropMode.STRICT_RATIO_WITH_PADDING,
        gif_fps=12,
        gif_max_size_mb=5.0,
    )
    gif_spec.validate()
    cfg = gif_spec.build_app_config()
    assert cfg.selection.expression_preset is ExpressionPreset.LOW
    assert cfg.selection.expression_preference == pytest.approx(0.15)
    assert cfg.selection.subtitle_mode is SubtitleMode.NO_SUBTITLE_PRIORITY
    assert cfg.selection.subtitle_strict_filter is True
    assert cfg.selection.subject_categories == (
        SubjectCategory.HUMAN,
        SubjectCategory.ANIMAL,
    )
    assert cfg.export.animated_format is AnimatedFormat.WEBP
    assert cfg.export.gif_crop_mode is GifCropMode.STRICT_RATIO_WITH_PADDING
    assert cfg.export.gif_fps == 12
    assert cfg.export.gif_max_size_mb == pytest.approx(5.0)

    # 动图模式禁止风景主体，传入 ALL 时自动收窄为人物+动物
    gif_scenery = ExtractTaskSpec(
        mode=ExtractMode.ANIMATED_GIF,
        video_path=str(dummy_vid),
        output_dir=str(tmp_path / "gif_scenery"),
        subjects=(SubjectCategory.SCENERY,),
    )
    with pytest.raises(ConfigError, match="风景"):
        gif_scenery.validate()

    gif_all = ExtractTaskSpec(
        mode=ExtractMode.ANIMATED_GIF,
        video_path=str(dummy_vid),
        output_dir=str(tmp_path / "gif_all"),
        subjects=(SubjectCategory.ALL,),
    )
    gif_all.validate()
    assert gif_all.build_app_config().selection.subject_categories == (
        SubjectCategory.HUMAN,
        SubjectCategory.ANIMAL,
    )


def test_format_embedded_track_label() -> None:
    """验证内嵌字幕轨下拉选项标签格式化（文本轨 vs 蓝光位图轨）。"""
    text_st = EmbeddedSubtitleStreamInfo(
        stream_index=2,
        codec="ass",
        is_text=True,
        language="chi",
        title="简体中文",
        is_default=True,
    )
    label = format_embedded_track_label(text_st)
    assert "#2" in label and "简体中文" in label and "文本软字幕" in label and "[默认]" in label

    pgs_st = EmbeddedSubtitleStreamInfo(
        stream_index=0,
        codec="hdmv_pgs_subtitle",
        is_text=False,
        language="jpn",
        title=None,
    )
    pgs_label = format_embedded_track_label(pgs_st)
    assert "位图字幕" in pgs_label


def test_execute_extract_task_static_zero_ai_with_sqlite_auto_save(
    tmp_path: Path,
) -> None:
    """验证工作台后台任务执行器端到端导出静态图并自动写入 SQLite 素材库。"""
    vid = _make_mini_mp4(tmp_path / "mini.mp4")
    out_dir = tmp_path / "gui_out"
    db_path = tmp_path / "gui_lib.db"

    spec = ExtractTaskSpec(
        mode=ExtractMode.STATIC_IMAGE,
        video_path=str(vid),
        output_dir=str(out_dir),
        use_ai=False,
        crop_subject=False,
        max_exports=2,
        auto_save_db=True,
        db_path=str(db_path),
    )
    summary = execute_extract_task(spec)
    assert summary.exported_count >= 1
    assert summary.imported_db_count == summary.exported_count
    assert summary.db_path == db_path

    with LibraryStore(db_path) as store:
        stats = store.get_stats()
        assert stats.active_image_count == summary.exported_count
