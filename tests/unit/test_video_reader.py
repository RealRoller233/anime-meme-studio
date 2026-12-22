"""视频流式读取模块（reader.py）的单元测试。

使用 PyAV 在临时目录动态合成极小测试视频，绝不向仓库提交任何视频文件。
"""

from __future__ import annotations

import inspect
from pathlib import Path

import av
import numpy as np
import pytest

from anime_meme.core.exceptions import ConfigError, VideoReadError
from anime_meme.core.video.reader import iter_video_frames, probe_video


def _create_synthetic_video(
    output_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
    duration_sec: int = 3,
) -> Path:
    """用 PyAV 合成一个轻量彩色渐变测试 MP4 视频。"""
    total_frames = fps * duration_sec
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        for idx in range(total_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (idx * 8) % 256
            img[:, :, 1] = 80
            img[:, :, 2] = 255 - ((idx * 8) % 256)
            # 加入移动色块，确保每帧内容略有差异
            x0 = (idx * 6) % (width - 40)
            img[40:120, x0 : x0 + 40] = (240, 240, 20)

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


def test_probe_video_returns_accurate_metadata(tmp_path: Path) -> None:
    """验证 probe_video 准确提取分辨率、帧率、时长与字幕流标记。"""
    video_path = _create_synthetic_video(
        tmp_path / "sample.mp4", width=320, height=180, fps=10, duration_sec=3
    )

    meta = probe_video(video_path)

    assert meta.path == video_path
    assert meta.width == 320
    assert meta.height == 180
    assert meta.fps == pytest.approx(10.0, abs=0.5)
    assert meta.duration_sec == pytest.approx(3.0, abs=0.3)
    assert meta.frame_count is not None and meta.frame_count >= 25
    assert meta.codec_name != ""
    assert meta.has_subtitle_stream is False


def test_iter_video_frames_is_lazy_generator_and_supports_range_and_scaling(
    tmp_path: Path,
) -> None:
    """验证流式生成器惰性产出，且支持时间范围、抽帧频率与等比例低清缩放。"""
    video_path = _create_synthetic_video(
        tmp_path / "stream.mp4", width=320, height=180, fps=10, duration_sec=3
    )

    frame_iter = iter_video_frames(
        video_path,
        start_sec=0.5,
        end_sec=2.5,
        sample_fps=2.0,
        max_width=160,
        max_height=160,
    )
    assert inspect.isgenerator(frame_iter)

    frames = list(frame_iter)

    # 2.0 秒区间按 2 FPS 采样，应约有 4 帧（容许边界浮点误差 3~5 帧）
    assert 3 <= len(frames) <= 5
    for frame in frames:
        assert 0.5 - 1e-3 <= frame.timestamp_sec < 2.5 + 1e-3
        assert frame.width == 160
        assert frame.height == 90
        assert frame.rgb.shape == (90, 160, 3)
        assert frame.rgb.dtype == np.uint8

    timestamps = [f.timestamp_sec for f in frames]
    assert timestamps == sorted(timestamps)


def test_iter_video_frames_does_not_upscale_small_video(tmp_path: Path) -> None:
    """验证 max_width/max_height 大于原视频时不会强行放大画面。"""
    video_path = _create_synthetic_video(
        tmp_path / "small.mp4", width=160, height=90, fps=10, duration_sec=1
    )

    first_frame = next(
        iter_video_frames(video_path, max_width=640, max_height=360)
    )
    assert first_frame.width == 160
    assert first_frame.height == 90


def test_reader_error_handling_for_missing_corrupted_and_bad_args(
    tmp_path: Path,
) -> None:
    """验证缺失文件、损坏文件抛 VideoReadError，非法参数抛 ConfigError。"""
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoReadError):
        probe_video(missing)
    with pytest.raises(VideoReadError):
        iter_video_frames(missing)

    corrupted = tmp_path / "corrupted.mp4"
    corrupted.write_bytes(b"not a real video file content")
    with pytest.raises(VideoReadError):
        probe_video(corrupted)
    with pytest.raises(VideoReadError):
        list(iter_video_frames(corrupted))

    valid = _create_synthetic_video(tmp_path / "valid.mp4", duration_sec=1)
    with pytest.raises(ConfigError):
        iter_video_frames(valid, start_sec=2.0, end_sec=1.0)
    with pytest.raises(ConfigError):
        iter_video_frames(valid, sample_fps=0.0)
    with pytest.raises(ConfigError):
        iter_video_frames(valid, max_width=8)
