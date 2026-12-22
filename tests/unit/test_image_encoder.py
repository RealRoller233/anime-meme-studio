"""静态图编码导出模块（image_encoder.py）的单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anime_meme.core.config import ImageFormat, MediaExportProfile
from anime_meme.core.encoding.image_encoder import save_static_image
from anime_meme.core.exceptions import ConfigError, ExportError


def _make_sample_rgb(width: int = 640, height: int = 360) -> np.ndarray:
    """生成用于编码测试的渐变彩色 RGB 图像。"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(20, 240, width, dtype=np.uint8)
    img[:, :, 1] = np.linspace(200, 40, height, dtype=np.uint8)[:, None]
    img[:, :, 2] = 150
    return img


def test_save_static_image_default_png_with_metadata(tmp_path: Path) -> None:
    """验证默认导出无损 PNG、保留尺寸且可完整读回 PngInfo 文本元数据。"""
    rgb = _make_sample_rgb(320, 180)
    out_path = tmp_path / "nested" / "meme_001.png"

    exported = save_static_image(
        rgb,
        out_path,
        metadata={"source": "ep01.mkv", "timestamp_sec": "12.50"},
    )

    assert exported.path == out_path
    assert exported.format is ImageFormat.PNG
    assert exported.width == 320
    assert exported.height == 180
    assert exported.file_size_bytes > 0
    assert out_path.exists()

    with Image.open(out_path) as loaded:
        assert loaded.format == "PNG"
        assert loaded.size == (320, 180)
        assert loaded.info["source"] == "ep01.mkv"
        assert loaded.info["timestamp_sec"] == "12.50"


def test_save_static_image_resizes_proportionally_without_upscaling(
    tmp_path: Path,
) -> None:
    """验证超出上限时等比例缩小，小于上限时绝不强行放大。"""
    large_rgb = _make_sample_rgb(1600, 900)
    profile = MediaExportProfile(
        image_format=ImageFormat.PNG,
        image_max_width=800,
        image_max_height=800,
    )
    shrunk = save_static_image(large_rgb, tmp_path / "shrunk.png", profile=profile)
    assert shrunk.width == 800
    assert shrunk.height == 450

    small_rgb = _make_sample_rgb(200, 120)
    kept = save_static_image(small_rgb, tmp_path / "kept.png", profile=profile)
    assert kept.width == 200
    assert kept.height == 120


def test_save_static_image_jpeg_rgba_flattening_and_webp(tmp_path: Path) -> None:
    """验证 JPEG 自动白底合成 RGBA 透明图，以及 WebP 格式正常导出。"""
    rgba = np.zeros((160, 240, 4), dtype=np.uint8)
    rgba[:, :, :3] = (220, 60, 60)
    rgba[:, :120, 3] = 0  # 左半透明
    rgba[:, 120:, 3] = 255  # 右半不透明

    jpeg_profile = MediaExportProfile(image_format=ImageFormat.JPEG, image_quality=90)
    jpeg_res = save_static_image(rgba, tmp_path / "out.jpg", profile=jpeg_profile)
    assert jpeg_res.format is ImageFormat.JPEG
    with Image.open(jpeg_res.path) as loaded_jpg:
        assert loaded_jpg.format == "JPEG"
        assert loaded_jpg.mode == "RGB"
        # 原透明区域应合成为白底而非纯黑
        left_pixel = loaded_jpg.getpixel((10, 10))
        assert isinstance(left_pixel, tuple)
        assert all(channel >= 245 for channel in left_pixel)

    webp_profile = MediaExportProfile(image_format=ImageFormat.WEBP, image_quality=85)
    webp_res = save_static_image(rgba, tmp_path / "out.webp", profile=webp_profile)
    assert webp_res.format is ImageFormat.WEBP
    with Image.open(webp_res.path) as loaded_webp:
        assert loaded_webp.format == "WEBP"
        assert loaded_webp.size == (240, 160)


def test_save_static_image_validation_and_export_errors(tmp_path: Path) -> None:
    """验证非法数组、非法压缩等级或写入目录路径时抛出明确异常。"""
    rgb = _make_sample_rgb(120, 90)

    with pytest.raises(ConfigError):
        save_static_image(np.zeros((100, 100), dtype=np.uint8), tmp_path / "bad.png")
    with pytest.raises(ConfigError):
        save_static_image(rgb, tmp_path / "bad_lvl.png", png_compress_level=10)
    with pytest.raises(ConfigError):
        save_static_image(rgb, tmp_path / "bad_meta.png", metadata={"k": 123})  # type: ignore[dict-item]

    # 把已存在的目录当作目标文件路径写入，应抛出 ExportError
    dir_as_file = tmp_path / "existing_dir"
    dir_as_file.mkdir()
    with pytest.raises(ExportError):
        save_static_image(rgb, dir_as_file)
