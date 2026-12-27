"""基于 FFmpeg 两遍调色板的动图编码器（GIF / Animated WebP / APNG）单元测试。"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from anime_meme.core import ffmpeg_utils
from anime_meme.core.config import AnimatedFormat, MediaExportProfile
from anime_meme.core.encoding import animated_encoder, encode_animated_frames
from anime_meme.core.exceptions import ConfigError, DependencyError, ExportError


def _make_animation_frames(
    count: int = 12, width: int = 240, height: int = 160
) -> list[np.ndarray]:
    """构造色彩丰富的动画帧序列，测试两遍调色板与多帧编码。"""
    frames: list[np.ndarray] = []
    for idx in range(count):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, :, 0] = np.linspace(30, 230, width, dtype=np.uint8)
        img[:, :, 1] = np.linspace(210, 40, height, dtype=np.uint8)[:, None]
        img[:, :, 2] = (120 + idx * 10) % 255
        cx = 40 + idx * 14
        cv2.circle(img, (cx, height // 2), 26, (250, 230, 60), thickness=-1)
        cv2.circle(img, (cx, height // 2), 26, (20, 20, 20), thickness=3)
        frames.append(img)
    return frames


def test_encode_animated_gif_two_pass_palette(tmp_path: Path) -> None:
    """验证默认不限体积（gif_max_size_mb=None）+ FFmpeg Lanczos/split/palettegen 导出高质量 GIF。"""
    frames = _make_animation_frames(count=10, width=320, height=180)
    out_gif = tmp_path / "out" / "sample.gif"

    res = encode_animated_frames(
        frames,
        out_gif,
        profile=MediaExportProfile(
            animated_format=AnimatedFormat.GIF,
            gif_fps=15,
        ),
        target_size=(240, 136),
    )

    assert res.path == out_gif
    assert res.format is AnimatedFormat.GIF
    assert res.width == 240
    assert res.height == 136
    assert res.fps == pytest.approx(15.0)
    assert res.frame_count == 10
    assert res.file_size_bytes > 0
    assert res.degraded_steps == 0

    with Image.open(out_gif) as loaded:
        assert loaded.format == "GIF"
        assert loaded.size == (240, 136)
        assert getattr(loaded, "n_frames", 1) == 10


def test_encode_animated_webp_and_apng(tmp_path: Path) -> None:
    """验证扩展格式 Animated WebP 与 APNG 正常编码。"""
    frames = _make_animation_frames(count=6, width=160, height=120)

    webp_res = encode_animated_frames(
        frames,
        tmp_path / "anim.webp",
        profile=MediaExportProfile(animated_format=AnimatedFormat.WEBP, gif_fps=8),
    )
    assert webp_res.path.exists()
    assert webp_res.file_size_bytes > 0
    with Image.open(webp_res.path) as loaded_webp:
        assert loaded_webp.format == "WEBP"
        assert getattr(loaded_webp, "n_frames", 1) >= 2

    apng_res = encode_animated_frames(
        frames,
        tmp_path / "anim.apng",
        profile=MediaExportProfile(animated_format=AnimatedFormat.APNG, gif_fps=8),
    )
    assert apng_res.path.exists()
    assert apng_res.file_size_bytes > 0
    with Image.open(apng_res.path) as loaded_apng:
        assert loaded_apng.format == "PNG"
        assert getattr(loaded_apng, "n_frames", 1) >= 2


def test_encode_animated_webp_falls_back_to_pillow_when_ffmpeg_lacks_libwebp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模拟 macOS Homebrew FFmpeg 缺少 libwebp 编码器时，自动回退 Pillow 原生 Animated WebP。"""
    frames = _make_animation_frames(count=6, width=160, height=120)

    def _mock_missing_libwebp(_cmd: list[str], _raw_bytes: bytes) -> None:
        raise ExportError("FFmpeg 编码失败 (exit=8): Unknown encoder 'libwebp'")

    monkeypatch.setattr(animated_encoder, "_run_ffmpeg_pipe", _mock_missing_libwebp)

    webp_res = encode_animated_frames(
        frames,
        tmp_path / "fallback.webp",
        profile=MediaExportProfile(animated_format=AnimatedFormat.WEBP, gif_fps=10),
        target_size=(120, 90),
    )
    assert webp_res.path.exists()
    assert webp_res.width == 120
    assert webp_res.height == 90
    assert webp_res.file_size_bytes > 0
    with Image.open(webp_res.path) as loaded:
        assert loaded.format == "WEBP"
        assert loaded.size == (120, 90)
        assert getattr(loaded, "n_frames", 1) == 6


def test_encode_animated_size_budget_triggers_graceful_degradation(tmp_path: Path) -> None:
    """当体积预算设置极小时，应自动触发梯度降级重试而非崩溃。"""
    # 使用高熵纹理帧制造较大 GIF 体积
    rng = np.random.default_rng(42)
    noisy_frames = [
        rng.integers(0, 256, size=(160, 240, 3), dtype=np.uint8) for _ in range(10)
    ]
    tight_profile = MediaExportProfile(
        animated_format=AnimatedFormat.GIF,
        gif_fps=10,
        gif_max_size_mb=0.02,  # 约 20 KB 极严预算，迫使自动降级
    )
    res = encode_animated_frames(noisy_frames, tmp_path / "tight.gif", profile=tight_profile)

    assert res.path.exists()
    assert res.degraded_steps >= 1
    assert res.width < 240


def test_encode_animated_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证空帧列表抛 ConfigError，缺少 FFmpeg 抛 DependencyError。"""
    with pytest.raises(ConfigError):
        encode_animated_frames([], tmp_path / "empty.gif")

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    monkeypatch.setattr(ffmpeg_utils, "_discover_fallback_ffmpeg", lambda _sys: None)
    with pytest.raises(DependencyError):
        encode_animated_frames(_make_animation_frames(2), tmp_path / "no_ffmpeg.gif")
