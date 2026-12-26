"""Phase 3C 端到端动图（GIF）提取、三层动态裁剪与 CLI extract-gif 的集成测试。"""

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
    AnimatedFormat,
    AppConfig,
    ExpressionPreset,
    GifCropMode,
    MediaExportProfile,
    SelectionProfile,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.pipeline import run_gif_pipeline
from anime_meme.core.subject import (
    BoundingBox,
    FrameSubjectAnalysis,
    SubjectDetection,
)


def _create_waving_action_video(
    output_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 12,
    duration_sec: int = 3,
) -> Path:
    """合成 3 秒 640x360 含明显人物挥手动作的临时测试 MP4。"""
    total_frames = fps * duration_sec
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        for idx in range(total_frames):
            img = np.full((height, width, 3), (220, 232, 242), dtype=np.uint8)
            # 人物头部固定在中心偏左
            cv2.circle(img, (260, 170), 60, (250, 224, 210), thickness=-1)
            cv2.circle(img, (260, 170), 60, (25, 25, 30), thickness=3)
            # 0.5s ~ 2.5s 之间手臂大幅来回挥动
            wave_offset = int(round(np.sin(idx * 0.6) * 75))
            arm_x = 390 + wave_offset
            arm_y = 170 - abs(wave_offset) // 2
            cv2.line(img, (310, 210), (arm_x, arm_y), (40, 80, 210), thickness=18)
            cv2.circle(img, (arm_x, arm_y), 16, (250, 210, 185), thickness=-1)

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


def test_gif_pipeline_end_to_end_with_three_layer_dynamic_crop(tmp_path: Path) -> None:
    """端到端验证动作选段 + Mock 主体检测 + 三层动态裁剪 + 多帧 GIF 与 gif_manifest.json。"""
    video_path = _create_waving_action_video(tmp_path / "wave_ep01.mp4")
    out_dir = tmp_path / "gif_out"

    class _MockHumanAnalyzer:
        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.HUMAN,
                matched_categories=(SubjectCategory.HUMAN,),
                has_front_face=True,
                front_face_score=0.95,
                detections=(
                    SubjectDetection(
                        kind="head",
                        confidence=0.95,
                        bbox=BoundingBox(200.0, 110.0, 320.0, 230.0),
                    ),
                ),
            )

    cfg = AppConfig(
        selection=SelectionProfile(subject_categories=(SubjectCategory.HUMAN,)),
        export=MediaExportProfile(
            animated_format=AnimatedFormat.GIF,
            gif_crop_mode=GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO,
            crop_padding_ratio=0.15,
            gif_max_width=360,
            gif_max_height=360,
            gif_fps=10,
            gif_max_duration_sec=3.0,
            gif_max_size_mb=5.0,
        ),
    )

    report = run_gif_pipeline(
        video_path,
        config=cfg,
        output_dir=out_dir,
        subject_analyzer=_MockHumanAnalyzer(),
    )

    assert report.exported_count >= 1
    assert report.manifest_path == out_dir / "gif_manifest.json"
    assert report.manifest_path.exists()

    item = report.items[0]
    assert item.file_path.exists()
    assert item.frame_count >= 6
    assert item.width <= 360 and item.height <= 360
    assert item.primary_subject == "human"
    # 验证 manifest 显式包含三层动态裁剪结构
    assert "motion_envelope" in item.dynamic_crop
    assert "crop_region" in item.dynamic_crop
    assert "output_canvas" in item.dynamic_crop
    # MotionEnvelope 应包住向右挥出的手臂（远超头框 x2=320）
    assert item.dynamic_crop["motion_envelope"]["bbox"]["x2"] > 380.0

    with Image.open(item.file_path) as loaded:
        assert loaded.format == "GIF"
        assert getattr(loaded, "n_frames", 1) == item.frame_count

    manifest = json.loads(report.manifest_path.read_text(encoding="utf-8"))
    assert manifest["stats"]["exported_count"] == report.exported_count


def test_cli_extract_gif_single_clip_strict_ratio(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证 CLI extract-gif 的 --single-clip 与 strict_ratio_with_padding 严格 1:1 输出。"""
    video_path = _create_waving_action_video(tmp_path / "cli_wave.mp4")
    out_dir = tmp_path / "cli_gif_out"

    exit_code = cli_main(
        [
            "extract-gif",
            str(video_path),
            "-o",
            str(out_dir),
            "--start",
            "0.5",
            "--end",
            "2.0",
            "--single-clip",
            "--crop-mode",
            "strict_ratio_with_padding",
            "--aspect-ratio",
            "1:1",
            "--fps",
            "8",
            "--max-width",
            "240",
            "--max-height",
            "240",
            "--log-level",
            "WARNING",
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "动图提取完成" in stdout

    gifs = list(out_dir.glob("*.gif"))
    assert len(gifs) == 1
    with Image.open(gifs[0]) as loaded:
        assert loaded.format == "GIF"
        assert loaded.size[0] == loaded.size[1]
        assert loaded.size[0] <= 240
        assert getattr(loaded, "n_frames", 1) >= 6


def _create_two_reverse_shots_video(
    output_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
) -> Path:
    """合成 4 秒含同背景正反打硬切（t=2.0s）的测试视频，验证绝不把两个镜头包进同一 GIF。"""
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        for idx in range(fps * 4):
            img = np.full((height, width, 3), (225, 232, 240), dtype=np.uint8)
            if idx < fps * 2:
                # 前 2 秒：镜头 A（左蓝衣人挥手）
                cv2.rectangle(img, (20, 90), (120, 180), (35, 65, 150), thickness=-1)
                cv2.circle(img, (70, 65), 32, (248, 220, 200), thickness=-1)
                shift = int(round(np.sin(idx * 0.7) * 18))
                cv2.line(img, (110, 120), (150 + shift, 95), (248, 220, 200), thickness=8)
            else:
                # 后 2 秒：镜头 B（左大绿黑板 + 右红衣人挥手）
                cv2.rectangle(img, (8, 15), (168, 130), (35, 88, 62), thickness=-1)
                cv2.rectangle(img, (195, 88), (305, 180), (185, 55, 70), thickness=-1)
                cv2.circle(img, (250, 62), 34, (250, 225, 208), thickness=-1)
                shift = int(round(np.sin(idx * 0.7) * 18))
                cv2.line(img, (210, 120), (175 + shift, 100), (250, 225, 208), thickness=8)

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


def test_gif_pipeline_never_mixes_two_reverse_shots_into_one_gif(tmp_path: Path) -> None:
    """端到端验证同背景正反打两镜头必须拆成各自纯净的 GIF，绝不跨 t=2.0s 切点串场。"""
    video_path = _create_two_reverse_shots_video(tmp_path / "reverse_shot.mp4")
    out_dir = tmp_path / "reverse_out"

    cfg = AppConfig(
        export=MediaExportProfile(
            animated_format=AnimatedFormat.GIF,
            gif_fps=10,
            gif_max_duration_sec=4.0,
            gif_max_size_mb=None,
        )
    )
    report = run_gif_pipeline(video_path, config=cfg, output_dir=out_dir)

    assert report.exported_count == 2
    first, second = report.items[0], report.items[1]
    # 第一张 GIF 严格落在镜头 A（t < 2.0s），第二张严格落在镜头 B（t >= 2.0s）
    assert first.end_sec <= 2.15
    assert second.start_sec >= 1.90
    assert first.start_sec < second.start_sec


def test_gif_pipeline_ranks_clips_by_expression_preference_low_vs_high(
    tmp_path: Path,
) -> None:
    """端到端验证动图流水线在 max_exports=1 下按表情夸张度偏好（low vs high）精准挑选片段。"""
    video_path = _create_two_reverse_shots_video(tmp_path / "gif_expr_rank.mp4")

    class _ShotExpressionAnalyzer:
        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            # 镜头 A 左上角为浅色墙（蓝通道高），模拟平静三无角色；
            # 镜头 B 左上角为深绿黑板（红绿蓝均值低），模拟夸张震惊颜艺角色
            top_left_mean = float(rgb[25:100, 20:100].mean())
            if top_left_mean > 150.0:
                tags = (("1girl", 0.95), ("expressionless", 0.92), ("closed_mouth", 0.85))
                box = BoundingBox(35.0, 30.0, 110.0, 105.0)
            else:
                tags = (
                    ("1girl", 0.95),
                    ("shocked", 0.92),
                    ("screaming", 0.88),
                    ("wide-eyed", 0.85),
                )
                box = BoundingBox(210.0, 25.0, 290.0, 105.0)
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.HUMAN,
                matched_categories=(SubjectCategory.HUMAN,),
                has_front_face=True,
                front_face_score=0.90,
                detections=(SubjectDetection(kind="face", confidence=0.90, bbox=box),),
                top_tags=tags,
                tag_scores=tags,
            )

    exp_profile = MediaExportProfile(
        animated_format=AnimatedFormat.GIF,
        gif_fps=10,
        gif_max_duration_sec=4.0,
        gif_max_size_mb=None,
    )

    cfg_low = AppConfig(
        selection=SelectionProfile.from_expression_preset(
            ExpressionPreset.LOW,
            subject_categories=(SubjectCategory.HUMAN, SubjectCategory.ANIMAL),
        ),
        export=exp_profile,
    )
    rep_low = run_gif_pipeline(
        video_path,
        config=cfg_low,
        output_dir=tmp_path / "gif_low",
        subject_analyzer=_ShotExpressionAnalyzer(),
        max_exports=1,
    )
    assert rep_low.exported_count == 1
    assert rep_low.items[0].end_sec <= 2.15
    assert rep_low.items[0].expression is not None
    assert rep_low.items[0].expression["primary_emotion"] == "calm"

    cfg_high = AppConfig(
        selection=SelectionProfile.from_expression_preset(
            ExpressionPreset.HIGH,
            subject_categories=(SubjectCategory.HUMAN, SubjectCategory.ANIMAL),
        ),
        export=exp_profile,
    )
    rep_high = run_gif_pipeline(
        video_path,
        config=cfg_high,
        output_dir=tmp_path / "gif_high",
        subject_analyzer=_ShotExpressionAnalyzer(),
        max_exports=1,
    )
    assert rep_high.exported_count == 1
    assert rep_high.items[0].start_sec >= 1.90
    assert rep_high.items[0].expression is not None
    assert rep_high.items[0].expression["primary_emotion"] == "surprised"


def test_gif_pipeline_subtitle_special_priority_vs_no_subtitle(tmp_path: Path) -> None:
    """端到端验证动图流水线自动加载同目录外挂字幕并按字幕模式精排。"""
    video_path = _create_two_reverse_shots_video(tmp_path / "gif_sub.mp4")
    srt_path = tmp_path / "gif_sub.srt"
    # 仅镜头 A（0~1.8s）带高价值吐槽字幕，镜头 B（2.0~4.0s）干净无字幕
    srt_path.write_text(
        "1\n00:00:00,200 --> 00:00:01,800\n什么？！住手！\n",
        encoding="utf-8",
    )

    exp_profile = MediaExportProfile(
        animated_format=AnimatedFormat.GIF,
        gif_fps=10,
        gif_max_duration_sec=4.0,
        gif_max_size_mb=None,
    )

    cfg_special = AppConfig(
        selection=SelectionProfile(subtitle_mode=SubtitleMode.SPECIAL_PRIORITY),
        export=exp_profile,
    )
    rep_special = run_gif_pipeline(
        video_path,
        config=cfg_special,
        output_dir=tmp_path / "gif_sub_special",
        burn_subtitle=True,
        max_exports=1,
    )
    assert rep_special.exported_count == 1
    assert rep_special.items[0].end_sec <= 2.15
    assert rep_special.items[0].subtitle is not None
    assert rep_special.items[0].subtitle["semantic"]["is_special"] is True
    with Image.open(rep_special.items[0].file_path) as loaded_gif:
        assert loaded_gif.format == "GIF"
        assert getattr(loaded_gif, "n_frames", 1) >= 4

    cfg_no_sub = AppConfig(
        selection=SelectionProfile(subtitle_mode=SubtitleMode.NO_SUBTITLE_PRIORITY),
        export=exp_profile,
    )
    rep_no_sub = run_gif_pipeline(
        video_path,
        config=cfg_no_sub,
        output_dir=tmp_path / "gif_sub_none",
        max_exports=1,
    )
    assert rep_no_sub.exported_count == 1
    assert rep_no_sub.items[0].start_sec >= 1.90
    assert rep_no_sub.items[0].subtitle is not None
    assert rep_no_sub.items[0].subtitle["presence"]["has_subtitle"] is False


def test_gif_pipeline_and_cli_reject_scenery_and_narrow_all_subject(
    tmp_path: Path,
) -> None:
    """验证动图流水线与 CLI extract-gif 显式拒绝风景主体，且 ALL 自动排除纯风景。"""
    video_path = _create_waving_action_video(tmp_path / "no_scenery.mp4", duration_sec=2)

    # 1. 核心流水线拒绝 SCENERY
    scenery_cfg = AppConfig(
        selection=SelectionProfile(subject_categories=(SubjectCategory.SCENERY,))
    )
    with pytest.raises(ConfigError, match="风景"):
        run_gif_pipeline(video_path, config=scenery_cfg, output_dir=tmp_path / "out_scenery")

    # 2. CLI extract-gif --subjects scenery 返回非零退出码
    exit_code = cli_main(
        [
            "extract-gif",
            str(video_path),
            "-o",
            str(tmp_path / "cli_scenery"),
            "--subjects",
            "scenery",
            "--log-level",
            "WARNING",
        ]
    )
    assert exit_code != 0

    # 3. 传入 ALL 时自动收窄为 (HUMAN, ANIMAL)，纯风景帧被过滤掉不会导出
    class _SceneryOnlyAnalyzer:
        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.SCENERY,
                matched_categories=(SubjectCategory.SCENERY,),
                has_front_face=False,
                front_face_score=0.0,
                detections=(),
            )

    all_cfg = AppConfig(
        selection=SelectionProfile(subject_categories=(SubjectCategory.ALL,)),
        export=MediaExportProfile(
            animated_format=AnimatedFormat.GIF,
            gif_fps=8,
            gif_max_duration_sec=2.0,
        ),
    )
    rep = run_gif_pipeline(
        video_path,
        config=all_cfg,
        output_dir=tmp_path / "out_all_scenery",
        subject_analyzer=_SceneryOnlyAnalyzer(),
        single_clip=True,
    )
    assert rep.exported_count == 0
    assert rep.subject_filtered_count >= 1
