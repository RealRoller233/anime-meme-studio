"""镜头切分模块（scene_detector.py）的单元测试。

使用 PyAV 在临时目录动态合成多镜头与单镜头测试视频，绝不提交任何视频文件。
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest

from anime_meme.core.exceptions import ConfigError, VideoReadError
from anime_meme.core.video.scene_detector import SceneDetectorMode, detect_scenes


def _make_pattern_frame(
    width: int, height: int, scene_id: int, local_idx: int
) -> np.ndarray:
    """为不同镜头生成视觉特征截然不同的合成画面。"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if scene_id == 0:
        # 镜头 0：亮红背景 + 左上角白色矩形（轻微水平移动）
        img[:, :] = (220, 30, 30)
        shift = local_idx % 8
        img[20:100, 20 + shift : 120 + shift] = (245, 245, 245)
    elif scene_id == 1:
        # 镜头 1：深蓝背景 + 纵向黄白条纹
        img[:, :] = (20, 40, 220)
        for x in range(0, width, 32):
            img[:, x : x + 16] = (240, 220, 40)
    else:
        # 镜头 2：亮绿背景 + 居中黑色棋盘块
        img[:, :] = (30, 210, 60)
        img[40:140, 80:240] = (15, 15, 15)
        img[60:120, 120:200] = (250, 250, 250)
    return img


def _create_multi_scene_video(
    output_path: Path,
    *,
    scene_count: int = 3,
    sec_per_scene: int = 2,
    fps: int = 10,
    width: int = 320,
    height: int = 180,
) -> Path:
    """合成包含指定数量清晰切换镜头的临时 MP4 文件。"""
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        frames_per_scene = fps * sec_per_scene
        for scene_id in range(scene_count):
            for local_idx in range(frames_per_scene):
                rgb = _make_pattern_frame(width, height, scene_id, local_idx)
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


@pytest.mark.parametrize(
    "mode",
    [SceneDetectorMode.ADAPTIVE, SceneDetectorMode.CONTENT],
)
def test_detect_scenes_splits_three_distinct_shots(
    tmp_path: Path, mode: SceneDetectorMode
) -> None:
    """验证 ADAPTIVE 与 CONTENT 两种模式均能准确切分 3 个清晰镜头。"""
    video_path = _create_multi_scene_video(
        tmp_path / f"three_scenes_{mode.value}.mp4",
        scene_count=3,
        sec_per_scene=2,
        fps=10,
    )

    scenes = detect_scenes(
        video_path,
        mode=mode,
        min_scene_len_sec=0.5,
        downscale=1,
    )

    assert len(scenes) == 3
    for idx, seg in enumerate(scenes):
        assert seg.scene_index == idx
        assert seg.duration_sec == pytest.approx(2.0, abs=0.4)
        assert seg.end_frame > seg.start_frame
        if idx > 0:
            assert seg.start_sec >= scenes[idx - 1].end_sec - 1e-6


def test_detect_scenes_single_shot_fallback(tmp_path: Path) -> None:
    """验证无切换的单镜头视频兜底返回 1 个完整区间，不返回空列表。"""
    video_path = _create_multi_scene_video(
        tmp_path / "single_scene.mp4",
        scene_count=1,
        sec_per_scene=2,
        fps=10,
    )

    scenes = detect_scenes(video_path, mode=SceneDetectorMode.ADAPTIVE, downscale=1)

    assert len(scenes) == 1
    assert scenes[0].scene_index == 0
    assert scenes[0].start_sec == pytest.approx(0.0, abs=0.2)
    assert scenes[0].duration_sec == pytest.approx(2.0, abs=0.3)


def test_detect_scenes_respects_time_range(tmp_path: Path) -> None:
    """验证限定 start_sec/end_sec 后仅分析目标区间。"""
    video_path = _create_multi_scene_video(
        tmp_path / "ranged.mp4",
        scene_count=3,
        sec_per_scene=2,
        fps=10,
    )

    # 仅分析 1.0s ~ 5.0s（跨越 2.0s 和 4.0s 两个切点，共 3 段）
    scenes = detect_scenes(
        video_path,
        mode=SceneDetectorMode.CONTENT,
        start_sec=1.0,
        end_sec=5.0,
        min_scene_len_sec=0.5,
        downscale=1,
    )

    assert len(scenes) >= 2
    assert scenes[0].start_sec >= 0.8
    assert scenes[-1].end_sec <= 5.2


def test_detect_scenes_invalid_inputs(tmp_path: Path) -> None:
    """验证非法模式、阈值、降采样率或缺失文件抛出明确异常。"""
    valid = _create_multi_scene_video(
        tmp_path / "valid.mp4", scene_count=1, sec_per_scene=1, fps=10
    )

    with pytest.raises(ConfigError):
        detect_scenes(valid, mode="unknown_mode")
    with pytest.raises(ConfigError):
        detect_scenes(valid, threshold=-1.0)
    with pytest.raises(ConfigError):
        detect_scenes(valid, downscale=0)
    with pytest.raises(ConfigError):
        detect_scenes(valid, start_sec=3.0, end_sec=1.0)
    with pytest.raises(VideoReadError):
        detect_scenes(tmp_path / "missing.mp4")
