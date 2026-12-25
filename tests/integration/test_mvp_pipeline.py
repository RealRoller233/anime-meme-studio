"""Phase 2 零 AI MVP 端到端流水线与命令行入口（CLI）的集成测试。

动态合成 640x360 多镜头测试视频（黑屏过场 + 静止镜头 + 剧烈变化镜头），
完整验证「视频探测 → 镜头切分 → 便宜质检与自适应抽帧 → 粗去重 → 原画质回取 → PNG 导出 + manifest.json」。
"""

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
    AppConfig,
    ExpressionPreset,
    ImageFormat,
    MediaExportProfile,
    SelectionProfile,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.cropping import CropTargetStrategy, StaticCropConfig
from anime_meme.core.pipeline import run_mvp_pipeline
from anime_meme.core.scoring import EmotionCategory
from anime_meme.core.subject import (
    BoundingBox,
    FrameSubjectAnalysis,
    SubjectDetection,
)


def _draw_scene_a_static(width: int, height: int) -> np.ndarray:
    """绘制清晰静止镜头（模拟动漫平静人物构图）。"""
    img = np.full((height, width, 3), (224, 232, 240), dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 95, (250, 226, 212), thickness=-1)
    cv2.circle(img, (width // 2, height // 2), 95, (25, 25, 30), thickness=4)
    cv2.circle(img, (width // 2 - 35, height // 2 - 15), 11, (40, 45, 85), thickness=-1)
    cv2.circle(img, (width // 2 + 35, height // 2 - 15), 11, (40, 45, 85), thickness=-1)
    cv2.line(
        img,
        (width // 2 - 22, height // 2 + 40),
        (width // 2 + 22, height // 2 + 40),
        (45, 35, 35),
        thickness=4,
    )
    return img


def _draw_scene_b_dynamic(width: int, height: int, step: int) -> np.ndarray:
    """绘制视觉变化明显的多姿态镜头（确保产生多张非重复候选）。"""
    img = np.full((height, width, 3), (30, 45, 110), dtype=np.uint8)
    variant = step % 3
    if variant == 0:
        cv2.rectangle(img, (40, 40), (260, 320), (245, 215, 45), thickness=-1)
        cv2.circle(img, (480, 180), 90, (230, 60, 70), thickness=-1)
    elif variant == 1:
        img[:, :] = (235, 220, 75)
        cv2.line(img, (0, height - 1), (width - 1, 0), (35, 35, 40), thickness=36)
        cv2.rectangle(img, (220, 80), (420, 280), (45, 175, 90), thickness=-1)
    else:
        img[:, :] = (35, 155, 85)
        cv2.circle(img, (180, 180), 110, (245, 245, 245), thickness=-1)
        cv2.rectangle(img, (360, 50), (600, 310), (210, 40, 140), thickness=-1)
    return img


def _create_hd_test_video(
    output_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 10,
) -> Path:
    """合成 7 秒 640x360 测试 MP4：0~1s 黑屏，1~4s 静止清晰，4~7s 多姿态剧烈变化。"""
    black = np.zeros((height, width, 3), dtype=np.uint8)
    static_img = _draw_scene_a_static(width, height)

    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        # 0~1s 黑屏
        for _ in range(fps * 1):
            frame = av.VideoFrame.from_ndarray(black, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        # 1~4s 静止清晰画面
        for _ in range(fps * 3):
            frame = av.VideoFrame.from_ndarray(static_img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        # 4~7s 剧烈变化画面（每 0.5 秒切换一种截然不同的构图）
        for idx in range(fps * 3):
            dyn = _draw_scene_b_dynamic(width, height, idx // 5)
            frame = av.VideoFrame.from_ndarray(dyn, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


def test_mvp_pipeline_end_to_end_exports_hd_png_and_manifest(tmp_path: Path) -> None:
    """验证完整端到端流水线：过滤黑屏、去重、回取原片 640x360 高清导出并写 manifest。"""
    video_path = _create_hd_test_video(tmp_path / "anime_ep01.mp4")
    out_dir = tmp_path / "memes_out"

    config = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            dedup_threshold=0.90,
        ),
        export=MediaExportProfile(
            image_format=ImageFormat.PNG,
            image_max_width=1024,
            image_max_height=1024,
        ),
    )

    report = run_mvp_pipeline(video_path, config=config, output_dir=out_dir)

    assert report.video_width == 640
    assert report.video_height == 360
    assert report.scene_count >= 2
    assert report.sampled_count >= report.exported_count
    # 静止镜头与多构图变化镜头都应有产出，且至少去重拦截了部分重复帧
    assert report.exported_count >= 3
    assert report.dedup_dropped_count >= 1
    assert report.manifest_path == out_dir / "manifest.json"
    assert report.manifest_path.exists()

    # 验证所有导出图均为原片高清 640x360（而非初筛 320px 缩略图），且不含 0~1s 黑屏
    for item in report.items:
        assert item.timestamp_sec >= 0.9
        assert item.width == 640
        assert item.height == 360
        assert item.file_path.exists()
        with Image.open(item.file_path) as img:
            assert img.format == "PNG"
            assert img.size == (640, 360)
            assert img.info["source_video"] == "anime_ep01.mp4"
            assert img.info["generator"] == "anime-meme-studio"

    # 验证 manifest.json 内容与 report 一致
    manifest_data = json.loads(report.manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["stats"]["exported_count"] == report.exported_count
    assert len(manifest_data["items"]) == report.exported_count


def test_mvp_pipeline_respects_max_exports_limit(tmp_path: Path) -> None:
    """验证 max_exports 上限准确生效且支持关闭 manifest 写入。"""
    video_path = _create_hd_test_video(tmp_path / "limit_test.mp4")
    out_dir = tmp_path / "limited_out"

    report = run_mvp_pipeline(
        video_path,
        output_dir=out_dir,
        max_exports=2,
        write_manifest=False,
    )

    assert report.exported_count == 2
    assert report.manifest_path is None
    assert not (out_dir / "manifest.json").exists()
    assert len(list(out_dir.glob("*.png"))) == 2


def test_cli_env_and_extract_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证 CLI env 与 extract 子命令正常执行，以及异常输入返回非 0 退出码。"""
    # 1. env --json
    code_env = cli_main(["env", "--json"])
    assert code_env == 0
    env_payload = json.loads(capsys.readouterr().out)
    assert "python_version" in env_payload
    assert "ffmpeg_available" in env_payload

    # 2. extract 正常导出 WebP
    video_path = _create_hd_test_video(tmp_path / "cli_sample.mp4")
    out_dir = tmp_path / "cli_out"
    code_extract = cli_main(
        [
            "extract",
            str(video_path),
            "-o",
            str(out_dir),
            "--preset",
            "fast",
            "--format",
            "webp",
            "--max-export",
            "2",
            "--log-level",
            "WARNING",
        ]
    )
    assert code_extract == 0
    stdout_text = capsys.readouterr().out
    assert "提取完成" in stdout_text
    assert len(list(out_dir.glob("*.webp"))) >= 1
    assert (out_dir / "manifest.json").exists()

    # 3. 缺失视频文件应打印清晰错误并返回退出码 1
    code_missing = cli_main(["extract", str(tmp_path / "not_found.mp4")])
    assert code_missing == 1
    err_text = capsys.readouterr().err
    assert "错误" in err_text

    # 4. models list --json 应正常列出全部内置模型状态
    code_models = cli_main(["models", "list", "--models-dir", str(tmp_path / "m"), "--json"])
    assert code_models == 0
    models_payload = json.loads(capsys.readouterr().out)
    assert len(models_payload) >= 3
    assert any(item["key"] == "anime_face" for item in models_payload)


def test_mvp_pipeline_with_subject_analyzer_filters_and_prioritizes_front_face(
    tmp_path: Path,
) -> None:
    """注入离线 Mock 主体分析器，验证主体多选过滤、正脸优先与 manifest 边界框输出。"""
    video_path = _create_hd_test_video(tmp_path / "ai_subject.mp4")
    out_dir = tmp_path / "ai_out"

    class _MockSubjectAnalyzer:
        def __init__(self) -> None:
            self.calls = 0

        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            self.calls += 1
            # 浅色背景（静止镜头 scene_a）模拟“人物清晰正脸”；深色/其他镜头模拟“纯风景”
            mean_brightness = float(rgb.mean())
            if mean_brightness > 190.0:
                return FrameSubjectAnalysis(
                    primary_category=SubjectCategory.HUMAN,
                    matched_categories=(SubjectCategory.HUMAN,),
                    has_front_face=True,
                    front_face_score=0.94,
                    detections=(
                        SubjectDetection(
                            kind="face",
                            confidence=0.94,
                            bbox=BoundingBox(x1=225.0, y1=85.0, x2=415.0, y2=275.0),
                        ),
                    ),
                    top_tags=(("1girl", 0.96), ("looking_at_viewer", 0.88)),
                )
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.SCENERY,
                matched_categories=(SubjectCategory.SCENERY,),
                has_front_face=False,
                front_face_score=0.0,
                detections=(),
                top_tags=(("scenery", 0.92), ("no_humans", 0.95)),
            )

    analyzer = _MockSubjectAnalyzer()
    config = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            subject_categories=(SubjectCategory.HUMAN,),
        )
    )

    report = run_mvp_pipeline(
        video_path,
        config=config,
        output_dir=out_dir,
        subject_analyzer=analyzer,
    )

    assert analyzer.calls >= 2
    assert report.subject_filtered_count >= 1
    assert report.exported_count >= 1
    assert all(item.primary_subject == "human" for item in report.items)
    assert all(item.has_front_face is True for item in report.items)
    assert all(len(item.detections) == 1 for item in report.items)

    assert report.manifest_path is not None
    manifest = json.loads(report.manifest_path.read_text(encoding="utf-8"))
    assert manifest["stats"]["subject_filtered_count"] == report.subject_filtered_count
    first_item = manifest["items"][0]
    assert first_item["subject"]["primary_subject"] == "human"
    assert first_item["subject"]["has_front_face"] is True
    assert first_item["subject"]["detections"][0]["bbox"]["x1"] == 225.0


def test_mvp_pipeline_smart_crop_custom_ratio_and_each_strategy(
    tmp_path: Path,
) -> None:
    """端到端验证自定义高宽比 + 真实原图留白裁剪，以及 each 多人逐一拆单导出。"""
    video_path = _create_hd_test_video(tmp_path / "crop_e2e.mp4")

    class _TwoPersonAnalyzer:
        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            if float(rgb.mean()) > 190.0:
                return FrameSubjectAnalysis(
                    primary_category=SubjectCategory.HUMAN,
                    matched_categories=(SubjectCategory.HUMAN,),
                    has_front_face=True,
                    front_face_score=0.95,
                    detections=(
                        SubjectDetection(
                            kind="face",
                            confidence=0.88,
                            bbox=BoundingBox(60.0, 90.0, 180.0, 210.0),
                        ),
                        SubjectDetection(
                            kind="face",
                            confidence=0.95,
                            bbox=BoundingBox(250.0, 80.0, 410.0, 240.0),
                        ),
                    ),
                )
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.SCENERY,
                matched_categories=(SubjectCategory.SCENERY,),
                has_front_face=False,
                front_face_score=0.0,
                detections=(),
            )

    cfg = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            subject_categories=(SubjectCategory.HUMAN,),
        )
    )

    # 1. 默认单人主角 + 1:1 正方形 + 0.35 真实原图留白
    out_primary = tmp_path / "crop_primary"
    rep_primary = run_mvp_pipeline(
        video_path,
        config=cfg,
        output_dir=out_primary,
        subject_analyzer=_TwoPersonAnalyzer(),
        crop_config=StaticCropConfig(
            aspect_ratio="1:1",
            padding_ratio=0.35,
            target_strategy=CropTargetStrategy.PRIMARY,
        ),
    )
    assert rep_primary.exported_count >= 1
    for item in rep_primary.items:
        assert item.width == item.height
        assert item.crop_region is not None
        assert item.crop_region["used_overflow_padding"] is False
        assert item.crop_region["target_label"] == "primary_p2"
        with Image.open(item.file_path) as img:
            assert img.size == (item.width, item.height)
            assert "crop_box" in img.info

    # 2. EACH 多人逐一拆单：同一帧检出 2 人应导出 2 张独立正方形单人 PNG
    out_each = tmp_path / "crop_each"
    rep_each = run_mvp_pipeline(
        video_path,
        config=cfg,
        output_dir=out_each,
        subject_analyzer=_TwoPersonAnalyzer(),
        crop_config=StaticCropConfig(
            aspect_ratio="1:1",
            padding_ratio=0.25,
            target_strategy=CropTargetStrategy.EACH,
        ),
    )
    assert rep_each.exported_count >= 2
    labels = {item.crop_region["target_label"] for item in rep_each.items if item.crop_region}
    assert {"person_1", "person_2"}.issubset(labels)


def test_mvp_pipeline_ranks_by_expression_preference_low_vs_high(
    tmp_path: Path,
) -> None:
    """端到端验证静态图流水线按表情夸张度偏好（low=平静 vs high=颜艺）精排与情绪过滤。"""
    video_path = _create_hd_test_video(tmp_path / "expr_e2e.mp4")

    class _ExpressionSplitAnalyzer:
        def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
            # 亮场景模拟空银子式平静三无脸，暗色场景模拟震惊大喊颜艺脸，正脸分完全一致
            if float(rgb.mean()) > 190.0:
                tags = (("1girl", 0.95), ("expressionless", 0.92), ("closed_mouth", 0.85))
            else:
                tags = (
                    ("1girl", 0.95),
                    ("shocked", 0.92),
                    ("screaming", 0.88),
                    ("wide-eyed", 0.85),
                )
            return FrameSubjectAnalysis(
                primary_category=SubjectCategory.HUMAN,
                matched_categories=(SubjectCategory.HUMAN,),
                has_front_face=True,
                front_face_score=0.90,
                detections=(
                    SubjectDetection(
                        kind="face",
                        confidence=0.90,
                        bbox=BoundingBox(220.0, 80.0, 410.0, 270.0),
                    ),
                ),
                top_tags=tags,
                tag_scores=tags,
            )

    # 1. LOW 档（平静偏好）+ max_exports=1 -> 必选平静三无帧
    cfg_low = AppConfig(
        selection=SelectionProfile.from_expression_preset(
            ExpressionPreset.LOW,
            analysis_preset=AnalysisPreset.ACCURATE,
            subject_categories=(SubjectCategory.HUMAN,),
        )
    )
    rep_low = run_mvp_pipeline(
        video_path,
        config=cfg_low,
        output_dir=tmp_path / "expr_low",
        subject_analyzer=_ExpressionSplitAnalyzer(),
        max_exports=1,
    )
    assert rep_low.exported_count == 1
    expr_low = rep_low.items[0].expression
    assert expr_low is not None
    assert expr_low["primary_emotion"] == "calm"
    assert expr_low["intensity"] < 0.25
    assert expr_low["match_score"] > 0.90

    with Image.open(rep_low.items[0].file_path) as loaded:
        assert loaded.info.get("primary_emotion") == "calm"
        assert "expression_match" in loaded.info

    # 2. HIGH 档（夸张颜艺偏好）+ max_exports=1 -> 必选震惊颜艺帧
    cfg_high = AppConfig(
        selection=SelectionProfile.from_expression_preset(
            ExpressionPreset.HIGH,
            analysis_preset=AnalysisPreset.ACCURATE,
            subject_categories=(SubjectCategory.HUMAN,),
        )
    )
    rep_high = run_mvp_pipeline(
        video_path,
        config=cfg_high,
        output_dir=tmp_path / "expr_high",
        subject_analyzer=_ExpressionSplitAnalyzer(),
        max_exports=1,
    )
    assert rep_high.exported_count == 1
    expr_high = rep_high.items[0].expression
    assert expr_high is not None
    assert expr_high["primary_emotion"] == "surprised"
    assert expr_high["intensity"] > 0.80
    assert expr_high["match_score"] > 0.90

    # 3. 情绪过滤：仅保留 calm 帧
    rep_calm_only = run_mvp_pipeline(
        video_path,
        config=cfg_high,
        output_dir=tmp_path / "expr_calm_only",
        subject_analyzer=_ExpressionSplitAnalyzer(),
        emotions=(EmotionCategory.CALM,),
    )
    assert rep_calm_only.exported_count >= 1
    assert all(
        item.expression is not None and item.expression["primary_emotion"] == "calm"
        for item in rep_calm_only.items
    )


def test_mvp_pipeline_subtitle_modes_special_vs_no_subtitle_and_strict(
    tmp_path: Path,
) -> None:
    """端到端验证静态图流水线的字幕双维度筛选：特殊字幕优先 / 无字幕优先 / 严格剔除。"""
    video_path = _create_hd_test_video(tmp_path / "sub_e2e.mp4")
    srt_path = tmp_path / "sub_e2e.srt"
    # 仅前半段（1.0~2.5s 对应镜头 1 静止亮场）配高价值特殊台词，后半段（3.0~4.5s）无字幕
    srt_path.write_text(
        "1\n00:00:00,800 --> 00:00:02,600\n什么？！不可能！\n",
        encoding="utf-8",
    )

    # 1. special_priority + max_exports=1 -> 必选带高价值台词的帧，并写入 manifest 与 PNG 元数据
    cfg_special = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            subtitle_mode=SubtitleMode.SPECIAL_PRIORITY,
            subtitle_strict_filter=False,
        )
    )
    rep_special = run_mvp_pipeline(
        video_path,
        config=cfg_special,
        output_dir=tmp_path / "sub_special",
        max_exports=1,
    )
    assert rep_special.exported_count == 1
    sub_info = rep_special.items[0].subtitle
    assert sub_info is not None
    assert sub_info["presence"]["has_subtitle"] is True
    assert sub_info["semantic"]["is_special"] is True
    assert "不可能" in sub_info["semantic"]["text"]
    with Image.open(rep_special.items[0].file_path) as loaded:
        assert "不可能" in (loaded.info.get("subtitle_text") or "")
        raw_no_burn = np.asarray(loaded.convert("RGB"))

    # 1b. 开启 burn_subtitle=True -> 外挂字幕应实际烧录到导出 PNG 底部像素上
    rep_burned = run_mvp_pipeline(
        video_path,
        config=cfg_special,
        output_dir=tmp_path / "sub_burned",
        burn_subtitle=True,
        max_exports=1,
    )
    assert rep_burned.exported_count == 1
    with Image.open(rep_burned.items[0].file_path) as loaded_burned:
        assert loaded_burned.info.get("subtitle_burned") == "true"
        burned_rgb = np.asarray(loaded_burned.convert("RGB"))
        # 顶部保持一致，底部像素因烧录字幕发生变化
        assert np.array_equal(burned_rgb[:160, :, :], raw_no_burn[:160, :, :])
        assert not np.array_equal(burned_rgb[240:, :, :], raw_no_burn[240:, :, :])

    # 2. no_subtitle_priority + max_exports=1 -> 必选干净无字幕帧
    cfg_no_sub = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            subtitle_mode=SubtitleMode.NO_SUBTITLE_PRIORITY,
            subtitle_strict_filter=False,
        )
    )
    rep_no_sub = run_mvp_pipeline(
        video_path,
        config=cfg_no_sub,
        output_dir=tmp_path / "sub_none",
        max_exports=1,
    )
    assert rep_no_sub.exported_count == 1
    assert rep_no_sub.items[0].subtitle is not None
    assert rep_no_sub.items[0].subtitle["presence"]["has_subtitle"] is False

    # 3. no_subtitle_priority + strict=True -> 严格剔除所有含字幕帧
    cfg_strict = AppConfig(
        selection=SelectionProfile(
            analysis_preset=AnalysisPreset.ACCURATE,
            subtitle_mode=SubtitleMode.NO_SUBTITLE_PRIORITY,
            subtitle_strict_filter=True,
        )
    )
    rep_strict = run_mvp_pipeline(
        video_path,
        config=cfg_strict,
        output_dir=tmp_path / "sub_strict",
    )
    assert rep_strict.subtitle_filtered_count >= 1
    assert rep_strict.exported_count >= 1
    assert all(
        item.subtitle is not None and item.subtitle["presence"]["has_subtitle"] is False
        for item in rep_strict.items
    )
