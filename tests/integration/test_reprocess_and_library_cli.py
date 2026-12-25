"""Phase 4C-1 SQLite 素材库、秒级重裁/重编码服务与 CLI library 子命令集成测试。"""

from __future__ import annotations

import json
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from PIL import Image

from anime_meme.cli import main as cli_main
from anime_meme.core.config import (
    AnalysisPreset,
    AnimatedFormat,
    AppConfig,
    MediaExportProfile,
    SelectionProfile,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.exceptions import VideoReadError
from anime_meme.core.pipeline import run_gif_pipeline, run_mvp_pipeline
from anime_meme.core.subject import BoundingBox, FrameSubjectAnalysis, SubjectDetection
from anime_meme.services import reprocess_image_asset
from anime_meme.storage import AssetKind, AssetQuery, LibraryStore


def _create_action_video_with_face(
    output_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 10,
    duration_sec: int = 3,
) -> Path:
    """合成 3 秒含清晰人物与挥手动作的临时视频。"""
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        for idx in range(fps * duration_sec):
            img = np.full((height, width, 3), (215, 226, 238), dtype=np.uint8)
            cv2.circle(img, (260, 155), 55, (250, 224, 210), thickness=-1)
            cv2.circle(img, (260, 155), 55, (25, 25, 30), thickness=3)
            shift = int(round(np.sin(idx * 0.65) * 60))
            cv2.line(img, (305, 195), (380 + shift, 150), (40, 80, 210), thickness=16)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    return output_path


def test_sqlite_library_and_instant_recrop_reencode_cli_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """端到端验证静图/动图入库 -> 检索 -> 秒级重裁改 1:1 烧字幕 -> 秒级重编 Animated WebP。"""
    video_path = _create_action_video_with_face(tmp_path / "demo_ep01.mp4")
    srt_path = tmp_path / "demo_ep01.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:03,000\n什么？！不可能！\n", encoding="utf-8")

    class _MockAnalyzer:
        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            tags = (("1girl", 0.96), ("shocked", 0.90), ("wide-eyed", 0.85))
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.HUMAN,
                matched_categories=(SubjectCategory.HUMAN,),
                has_front_face=True,
                front_face_score=0.95,
                detections=(
                    SubjectDetection(
                        kind="face",
                        confidence=0.95,
                        bbox=BoundingBox(205.0, 100.0, 315.0, 210.0),
                    ),
                ),
                top_tags=tags,
                tag_scores=tags,
            )

    cfg = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            subject_categories=(SubjectCategory.HUMAN,),
            subtitle_mode=SubtitleMode.SPECIAL_PRIORITY,
        ),
        export=MediaExportProfile(
            animated_format=AnimatedFormat.GIF,
            gif_fps=10,
            gif_max_duration_sec=3.0,
            gif_max_size_mb=None,
        ),
    )

    mvp_report = run_mvp_pipeline(
        video_path,
        config=cfg,
        output_dir=tmp_path / "static_out",
        subject_analyzer=_MockAnalyzer(),
        max_exports=1,
    )
    gif_report = run_gif_pipeline(
        video_path,
        config=cfg,
        output_dir=tmp_path / "gif_out",
        subject_analyzer=_MockAnalyzer(),
        max_exports=1,
    )

    db_path = tmp_path / "studio.db"
    assert mvp_report.manifest_path is not None
    assert gif_report.manifest_path is not None

    # 1. 通过 CLI library import 导入静图与动图清单
    assert cli_main(["library", "import", str(mvp_report.manifest_path), "--db", str(db_path)]) == 0
    assert cli_main(["library", "import", str(gif_report.manifest_path), "--db", str(db_path)]) == 0

    # 2. 通过 CLI library stats / search 验证检索与 JSON 输出
    capsys.readouterr()
    assert cli_main(["library", "stats", "--db", str(db_path), "--json"]) == 0
    stats_payload = json.loads(capsys.readouterr().out)
    assert stats_payload["active_image_count"] == 1
    assert stats_payload["active_gif_count"] == 1

    assert cli_main(
        [
            "library",
            "search",
            "--db",
            str(db_path),
            "--subtitle-contains",
            "不可能",
            "--json",
        ]
    ) == 0
    found = json.loads(capsys.readouterr().out)
    assert len(found) == 2

    with LibraryStore(db_path) as store:
        img_rec = store.query_assets(AssetQuery(kind=AssetKind.IMAGE))[0]
        gif_rec = store.query_assets(AssetQuery(kind=AssetKind.GIF))[0]

    # 3. 秒级重裁静态图：无需重跑 AI，直接改 1:1 正方形 + 补烧字幕 + 更新数据库
    recrop_out = tmp_path / "recropped_1x1.png"
    assert (
        cli_main(
            [
                "library",
                "recrop",
                str(img_rec.asset_id),
                "-o",
                str(recrop_out),
                "--db",
                str(db_path),
                "--aspect-ratio",
                "1:1",
                "--crop-padding",
                "0.35",
                "--burn-subtitle",
                "--update-record",
            ]
        )
        == 0
    )
    assert recrop_out.exists()
    with Image.open(recrop_out) as loaded_img:
        assert loaded_img.size[0] == loaded_img.size[1]
        assert loaded_img.info.get("subtitle_burned") == "true"

    # 4. 秒级重编动图：改为严格 1:1 + 8fps + Animated WebP 输出
    reencoded_out = tmp_path / "reencoded_1x1.webp"
    assert (
        cli_main(
            [
                "library",
                "reencode-gif",
                str(gif_rec.asset_id),
                "-o",
                str(reencoded_out),
                "--db",
                str(db_path),
                "--fps",
                "8",
                "--crop-mode",
                "strict_ratio_with_padding",
                "--aspect-ratio",
                "1:1",
                "--max-width",
                "240",
                "--max-height",
                "240",
                "--format",
                "webp",
                "--burn-subtitle",
            ]
        )
        == 0
    )
    assert reencoded_out.exists()
    with Image.open(reencoded_out) as loaded_webp:
        assert loaded_webp.format == "WEBP"
        assert loaded_webp.size[0] == loaded_webp.size[1]
        assert loaded_webp.size[0] <= 240
        assert getattr(loaded_webp, "n_frames", 1) >= 4

    # 5. 若原视频文件被删除，秒级重裁应抛出清晰 VideoReadError（而非静默失败）
    video_path.unlink()
    with LibraryStore(db_path) as store:
        with pytest.raises(VideoReadError):
            reprocess_image_asset(store, img_rec.asset_id, tmp_path / "fail.png")
