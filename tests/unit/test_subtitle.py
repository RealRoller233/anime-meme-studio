"""Phase 4B 字幕双维度筛选单元测试（核心产品约束 2）。"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from anime_meme.cli import main as cli_main
from anime_meme.core.config import SelectionProfile, SubtitleMode
from anime_meme.core.exceptions import SubtitleError
from anime_meme.core.scoring import EmotionCategory, ExpressionScore
from anime_meme.core.subject import BoundingBox, SubjectDetection
from anime_meme.core.subtitle import (
    SubtitleCue,
    SubtitleRenderConfig,
    SubtitleSource,
    SubtitleTrack,
    clean_subtitle_text,
    detect_hard_subtitle_cv,
    discover_external_subtitle,
    evaluate_subtitle_for_frame,
    evaluate_subtitle_semantics,
    extract_embedded_subtitle,
    is_non_dialogue_cue,
    list_embedded_subtitles,
    load_external_subtitle,
    render_subtitle_on_frame,
    resolve_subtitle_font_path,
    select_best_embedded_subtitle,
)


def test_clean_subtitle_text_and_filter_op_ed_staff() -> None:
    """验证 ASS 特效标签/矢量绘图清洗与 OP/ED/Staff 非对白过滤。"""
    assert clean_subtitle_text(r"{\pos(320,200)\fad(100,100)}什么？！\N住手！") == "什么？！ 住手！"
    assert clean_subtitle_text(r"{\p1}m 0 0 l 100 0 100 100{\p0}") == ""
    assert clean_subtitle_text("<i>No way!</i>") == "No way!"

    assert is_non_dialogue_cue("♪ 青春的旋律 ♪", style="Default") is True
    assert is_non_dialogue_cue("某句歌词", style="OP_CN") is True
    assert is_non_dialogue_cue("翻译：测试字幕组", style="Default") is True
    assert is_non_dialogue_cue("什么？！不可能！", style="Default") is False


def test_load_external_ass_and_discover_sidecar_priority(tmp_path: Path) -> None:
    """验证同目录外挂字幕自动发现优先级（中文 ASS > SRT）与时间轴查询。"""
    video_dummy = tmp_path / "nichijou_ep01.mkv"
    video_dummy.write_bytes(b"")

    srt_path = tmp_path / "nichijou_ep01.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n什么？！\n",
        encoding="utf-8",
    )
    ass_path = tmp_path / "nichijou_ep01.chs.ass"
    ass_content = """[Script Info]
Title: Test
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1
Style: OP_JP,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.50,0:00:02.00,OP_JP,,0,0,0,,测试片头曲歌词
Dialogue: 0,0:00:02.50,0:00:04.50,Default,,0,0,0,,{\\an2}什么？！别过来！
Dialogue: 0,0:00:06.00,0:00:08.00,Default,,0,0,0,,今天天气不错
"""
    ass_path.write_text(ass_content, encoding="utf-8")

    discovered = discover_external_subtitle(video_dummy)
    assert discovered == ass_path

    track = load_external_subtitle(ass_path)
    assert track.source is SubtitleSource.EXTERNAL
    assert len(track.cues) == 2
    assert track.ignored_count == 1
    assert track.query_at(3.0)[0].text == "什么？！别过来！"
    assert track.query_at(5.0) == []
    assert len(track.query_range(2.0, 7.0)) == 2

    with pytest.raises(SubtitleError):
        load_external_subtitle(tmp_path / "missing.ass")


def test_subtitle_semantics_and_expression_contrast_bonus() -> None:
    """验证维度 B：短句/标点/梗词打分以及与 Phase 4A 表情强度的双向反差加分。"""
    bland = evaluate_subtitle_semantics(
        "关于这个问题的详细历史背景我们还需要从二十年前的协议条款开始逐步梳理分析清楚"
    )
    assert bland.is_special is False
    assert bland.semantic_value < 0.30

    punchy = evaluate_subtitle_semantics("什么？！别过来！")
    assert punchy.is_special is True
    assert punchy.semantic_value >= 0.75
    assert "short_punchy" in punchy.reasons
    assert "meme_keyword" in punchy.reasons

    # 1. 反差萌：极平静三无脸 + 震惊吐槽台词
    calm_expr = ExpressionScore(
        intensity=0.10,
        match_score=0.95,
        preference_target=0.15,
        primary_emotion=EmotionCategory.CALM,
    )
    deadpan_contrast = evaluate_subtitle_semantics("完了！救命！", expression_score=calm_expr)
    assert deadpan_contrast.contrast_bonus >= 0.20
    assert "calm_face_loud_text_contrast" in deadpan_contrast.reasons

    # 2. 反向反差：崩溃颜艺脸 + 冷淡短句“我没事”
    genga_expr = ExpressionScore(
        intensity=0.88,
        match_score=0.95,
        preference_target=0.85,
        primary_emotion=EmotionCategory.SURPRISED,
    )
    reverse_contrast = evaluate_subtitle_semantics("我没事", expression_score=genga_expr)
    assert reverse_contrast.contrast_bonus >= 0.20
    assert "genga_face_calm_text_contrast" in reverse_contrast.reasons
    assert reverse_contrast.is_special is True


def test_three_subtitle_modes_soft_ranking_and_face_overlap_penalty() -> None:
    """验证三种字幕模式（特殊优先 / 无字幕优先 / 不限制）的排序关系与压脸扣分。"""
    track = SubtitleTrack(
        source=SubtitleSource.EXTERNAL,
        cues=(
            SubtitleCue(0.0, 2.0, "什么？！不可能！", estimated_occlusion=0.06),
            SubtitleCue(
                3.0,
                5.0,
                "关于今天下午会议纪要和下周安排的补充背景说明事项",
                estimated_occlusion=0.08,
            ),
        ),
    )

    # 1. special_priority：高价值特殊字幕 > 无字幕 > 平淡废话字幕
    prof_special = SelectionProfile(subtitle_mode=SubtitleMode.SPECIAL_PRIORITY)
    ev_special = evaluate_subtitle_for_frame(
        1.0, profile=prof_special, track=track, image_size=(640, 360)
    )
    ev_none = evaluate_subtitle_for_frame(
        2.5, profile=prof_special, track=track, image_size=(640, 360)
    )
    ev_bland = evaluate_subtitle_for_frame(
        4.0, profile=prof_special, track=track, image_size=(640, 360)
    )
    assert ev_special.combined_score > ev_none.combined_score > ev_bland.combined_score
    assert ev_special.passed_strict_filter is True

    # 字幕压住人物正脸时应被维度 A 标记 overlaps_subject 并扣分
    low_face = SubjectDetection(
        kind="face",
        confidence=0.95,
        bbox=BoundingBox(240.0, 270.0, 380.0, 355.0),
    )
    ev_overlapped = evaluate_subtitle_for_frame(
        1.0,
        profile=prof_special,
        track=track,
        image_size=(640, 360),
        detections=(low_face,),
    )
    assert ev_overlapped.presence.overlaps_subject is True
    assert ev_overlapped.combined_score < ev_special.combined_score
    assert ev_overlapped.passed_strict_filter is False

    # 2. no_subtitle_priority：无字幕拿满分，有字幕软降权且严格开关返回 False
    prof_no_sub = SelectionProfile(subtitle_mode=SubtitleMode.NO_SUBTITLE_PRIORITY)
    ev_clean = evaluate_subtitle_for_frame(
        2.5, profile=prof_no_sub, track=track, image_size=(640, 360)
    )
    ev_has = evaluate_subtitle_for_frame(
        1.0, profile=prof_no_sub, track=track, image_size=(640, 360)
    )
    assert ev_clean.combined_score == 1.0
    assert ev_clean.passed_strict_filter is True
    assert ev_has.combined_score < 0.50
    assert ev_has.passed_strict_filter is False

    # 3. unlimited：有无字幕均放行
    prof_unlimited = SelectionProfile(subtitle_mode=SubtitleMode.UNLIMITED)
    ev_unlim = evaluate_subtitle_for_frame(
        1.0, profile=prof_unlimited, track=track, image_size=(640, 360)
    )
    assert ev_unlim.passed_strict_filter is True
    assert ev_unlim.combined_score == 1.0


def test_detect_hard_subtitle_cv_and_mock_ocr() -> None:
    """验证零模型 OpenCV 底部硬字幕带检测与 Mock OCR 适配器接入。"""
    clean_frame = np.full((360, 640, 3), (185, 205, 225), dtype=np.uint8)
    has_clean, occ_clean, box_clean = detect_hard_subtitle_cv(clean_frame)
    assert has_clean is False
    assert occ_clean == 0.0
    assert box_clean is None

    # 在底部字幕区绘制清晰白字黑边硬字幕
    sub_frame = clean_frame.copy()
    cv2.putText(
        sub_frame,
        "NANI?! IMPOSSIBLE!",
        (110, 325),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (10, 10, 10),
        thickness=6,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        sub_frame,
        "NANI?! IMPOSSIBLE!",
        (110, 325),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (255, 255, 255),
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    has_hard, occ_hard, box_hard = detect_hard_subtitle_cv(sub_frame)
    assert has_hard is True
    assert occ_hard > 0.01
    assert box_hard is not None
    assert box_hard.y1 >= 260.0

    # Mock OCR 适配器验证
    class _MockOcr:
        def detect_text(self, rgb: np.ndarray) -> tuple[str, float, BoundingBox | None]:
            return ("什么？！不可能！", 0.06, BoundingBox(100.0, 290.0, 520.0, 340.0))

    ev_ocr = evaluate_subtitle_for_frame(
        1.0,
        profile=SelectionProfile(subtitle_mode=SubtitleMode.SPECIAL_PRIORITY),
        track=None,
        frame_rgb=sub_frame,
        ocr_detector=_MockOcr(),
    )
    assert ev_ocr.presence.has_subtitle is True
    assert ev_ocr.presence.source is SubtitleSource.HARD_OCR
    assert ev_ocr.semantic.text == "什么？！不可能！"
    assert ev_ocr.semantic.is_special is True


def test_render_subtitle_on_frame_draws_bottom_text_without_mutating_source(
    tmp_path: Path,
) -> None:
    """验证软字幕渲染仅在底部绘制白字黑边且不修改原数组，支持 RGBA 及非法字体报错。"""
    src = np.full((360, 480, 3), (90, 110, 130), dtype=np.uint8)
    src_copy = src.copy()

    rendered = render_subtitle_on_frame(src, "什么？！不可能！这绝对不科学！")
    # 不修改输入原数组
    assert np.array_equal(src, src_copy)
    assert rendered.shape == src.shape
    # 上半部分画面应完全保持原样
    assert np.array_equal(rendered[:200, :, :], src[:200, :, :])
    # 底部区域必须有被渲染的字幕文字（含高亮白色笔画与深色描边）
    bottom_region = rendered[240:, :, :]
    assert not np.array_equal(bottom_region, src[240:, :, :])
    assert int(bottom_region.max()) >= 230
    assert int(bottom_region.min()) <= 40

    # 空文本原样放行
    unchanged = render_subtitle_on_frame(src, "   ")
    assert np.array_equal(unchanged, src)

    # RGBA 图像正常支持
    rgba = np.full((240, 320, 4), (80, 90, 100, 255), dtype=np.uint8)
    rendered_rgba = render_subtitle_on_frame(rgba, "好耶！")
    assert rendered_rgba.shape == rgba.shape

    # 指定不存在的字体路径必须抛出 SubtitleError
    with pytest.raises(SubtitleError):
        resolve_subtitle_font_path(tmp_path / "no_such_font.ttf")
    with pytest.raises(SubtitleError):
        render_subtitle_on_frame(
            src,
            "测试",
            config=SubtitleRenderConfig(font_path=tmp_path / "no_such_font.ttf"),
        )


def test_multitrack_embedded_mkv_listing_auto_selection_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """用 FFmpeg 合成 3 条内嵌字幕轨 MKV，验证列表探测、避让注释轨优先简中与手动选轨。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("系统未安装 ffmpeg")

    sub_signs = tmp_path / "signs.srt"
    sub_cht = tmp_path / "cht.srt"
    sub_chs = tmp_path / "chs.srt"
    sub_signs.write_text("1\n00:00:00,200 --> 00:00:01,500\n招牌提示\n", encoding="utf-8")
    sub_cht.write_text("1\n00:00:00,200 --> 00:00:01,500\n什麼？！不可能！\n", encoding="utf-8")
    sub_chs.write_text("1\n00:00:00,200 --> 00:00:01,500\n什么？！不可能！\n", encoding="utf-8")

    mkv_path = tmp_path / "multi_sub.mkv"
    subprocess.run(
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x180:d=2",
            "-i",
            str(sub_signs),
            "-i",
            str(sub_cht),
            "-i",
            str(sub_chs),
            "-map",
            "0:v",
            "-map",
            "1:s",
            "-map",
            "2:s",
            "-map",
            "3:s",
            "-c:v",
            "mpeg4",
            "-c:s",
            "ass",
            "-metadata:s:s:0",
            "language=chi",
            "-metadata:s:s:0",
            "title=Signs & Songs 注释",
            "-metadata:s:s:1",
            "language=chi",
            "-metadata:s:s:1",
            "title=繁体中文",
            "-metadata:s:s:2",
            "language=chi",
            "-metadata:s:s:2",
            "title=简体中文",
            str(mkv_path),
        ],
        check=True,
    )

    streams = list_embedded_subtitles(mkv_path)
    assert len(streams) == 3
    assert all(item.is_text for item in streams)
    assert streams[0].title == "Signs & Songs 注释"
    assert streams[2].title == "简体中文"

    # 自动优选必须避开轨 #0（注释轨），选中轨 #2（简体中文）
    best = select_best_embedded_subtitle(streams)
    assert best is not None
    assert best.stream_index == 2

    auto_track = extract_embedded_subtitle(mkv_path)
    assert auto_track is not None
    assert auto_track.source is SubtitleSource.EMBEDDED
    assert auto_track.stream_index == 2
    assert auto_track.title == "简体中文"
    assert auto_track.cues[0].text == "什么？！不可能！"

    # 手动指定 --subtitle-track 1 切换到繁体中文轨
    cht_track = extract_embedded_subtitle(mkv_path, stream_index=1)
    assert cht_track is not None
    assert cht_track.stream_index == 1
    assert cht_track.title == "繁体中文"
    assert cht_track.cues[0].text == "什麼？！不可能！"

    # 越界轨号给出明确 SubtitleError
    with pytest.raises(SubtitleError):
        extract_embedded_subtitle(mkv_path, stream_index=9)

    # CLI `anime-meme subtitles` 子命令正确列出 3 条轨并标记推荐轨
    code = cli_main(["subtitles", str(mkv_path)])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "#0" in stdout and "#1" in stdout and "#2" in stdout
    assert "简体中文" in stdout
    assert "[推荐]" in stdout
