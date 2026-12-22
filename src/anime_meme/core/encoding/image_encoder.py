"""基于 Pillow 的静态表情包图像编码导出模块。

默认导出无损 PNG（支持 Alpha 透明通道、压缩等级与 PngInfo 文本元数据），
扩展支持 JPEG（自动处理 RGBA 透明背景合成）、WebP 与 AVIF，并按
``MediaExportProfile`` 执行高质量 LANCZOS 等比例缩放（只缩小不放大）。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

from anime_meme.core.config import ImageFormat, MediaExportProfile
from anime_meme.core.encoding.models import ExportedImage
from anime_meme.core.exceptions import ConfigError, ExportError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)

_FORMAT_TO_PILLOW_NAME: dict[ImageFormat, str] = {
    ImageFormat.PNG: "PNG",
    ImageFormat.JPEG: "JPEG",
    ImageFormat.WEBP: "WEBP",
    ImageFormat.AVIF: "AVIF",
}


def _array_to_pil_image(image_array: np.ndarray) -> Image.Image:
    """校验 RGB/RGBA NumPy 数组并转换为 Pillow Image 对象。"""
    if not isinstance(image_array, np.ndarray):
        raise ConfigError(
            f"image_array 必须为 numpy.ndarray，实际为 {type(image_array).__name__}"
        )
    if image_array.ndim != 3 or image_array.shape[2] not in (3, 4):
        raise ConfigError(
            f"image_array 形状必须为 (H, W, 3) 或 (H, W, 4)，实际为 {image_array.shape}"
        )
    if image_array.shape[0] == 0 or image_array.shape[1] == 0:
        raise ConfigError("image_array 宽或高不能为 0")

    arr = (
        image_array
        if image_array.dtype == np.uint8
        else np.clip(image_array, 0, 255).astype(np.uint8)
    )
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    return Image.fromarray(np.ascontiguousarray(arr), mode=mode)


def _resize_to_fit(
    image: Image.Image, max_width: int, max_height: int
) -> Image.Image:
    """使用高质量 LANCZOS 算法等比例缩小图像至上限内（只缩小不放大）。"""
    src_w, src_h = image.size
    if src_w <= max_width and src_h <= max_height:
        return image

    scale = min(max_width / src_w, max_height / src_h)
    target_w = max(1, int(round(src_w * scale)))
    target_h = max(1, int(round(src_h * scale)))
    return image.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)


def _flatten_rgba_for_jpeg(image: Image.Image) -> Image.Image:
    """将带透明通道的 RGBA 图像合成到白色背景上，避免转 JPEG 出现黑边。"""
    if image.mode != "RGBA":
        return image.convert("RGB")
    background = Image.new("RGB", image.size, (255, 255, 255))
    background.paste(image, mask=image.getchannel("A"))
    return background


def save_static_image(
    image_array: np.ndarray,
    output_path: str | Path,
    *,
    profile: MediaExportProfile | None = None,
    metadata: dict[str, str] | None = None,
    png_compress_level: int = 6,
) -> ExportedImage:
    """将 RGB/RGBA 图像数组按导出配置编码保存为静态表情包文件。

    Args:
        image_array: 形状为 ``(H, W, 3)`` 或 ``(H, W, 4)`` 的图像数组。
        output_path: 目标输出文件路径（父目录不存在时自动创建）。
        profile: 可选媒体导出配置；为 None 时采用默认 ``MediaExportProfile()``（PNG）。
        metadata: 可选文本元数据字典（PNG 格式将写入 ``PngInfo`` 文本块）。
        png_compress_level: PNG 压缩等级（0~9，默认 6）。

    Returns:
        ExportedImage: 包含实际文件路径、格式、最终宽高和文件大小的导出结果。

    Raises:
        ConfigError: 图像数组、配置对象或压缩参数非法时抛出。
        ExportError: 编码插件缺失或写入磁盘失败时抛出。
    """
    if profile is None:
        effective_profile = MediaExportProfile()
    elif isinstance(profile, MediaExportProfile):
        effective_profile = profile
    else:
        raise ConfigError("profile 必须为 MediaExportProfile 实例")

    if (
        isinstance(png_compress_level, bool)
        or not isinstance(png_compress_level, int)
        or not (0 <= png_compress_level <= 9)
    ):
        raise ConfigError(
            f"png_compress_level 必须为 0~9 之间的整数，当前值: {png_compress_level!r}"
        )

    if metadata is not None:
        if not isinstance(metadata, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
        ):
            raise ConfigError("metadata 必须为 dict[str, str] 类型的字符串键值对")

    pil_image = _array_to_pil_image(image_array)
    pil_image = _resize_to_fit(
        pil_image,
        effective_profile.image_max_width,
        effective_profile.image_max_height,
    )

    target_path = Path(output_path)
    fmt = effective_profile.image_format
    pillow_format = _FORMAT_TO_PILLOW_NAME[fmt]
    save_kwargs: dict[str, Any] = {}

    if fmt is ImageFormat.PNG:
        save_kwargs["compress_level"] = png_compress_level
        save_kwargs["optimize"] = True
        if metadata:
            png_info = PngImagePlugin.PngInfo()
            for key, value in metadata.items():
                png_info.add_text(key, value)
            save_kwargs["pnginfo"] = png_info
    elif fmt is ImageFormat.JPEG:
        pil_image = _flatten_rgba_for_jpeg(pil_image)
        save_kwargs["quality"] = effective_profile.image_quality
        save_kwargs["optimize"] = True
    elif fmt is ImageFormat.WEBP:
        save_kwargs["quality"] = effective_profile.image_quality
        save_kwargs["method"] = 4
    elif fmt is ImageFormat.AVIF:
        save_kwargs["quality"] = effective_profile.image_quality

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        pil_image.save(target_path, format=pillow_format, **save_kwargs)
        file_size = target_path.stat().st_size
    except (OSError, ValueError, KeyError) as exc:
        raise ExportError(
            f"导出静态图失败 ({target_path}, format={fmt.value}): {exc}"
        ) from exc

    width, height = pil_image.size
    logger.debug(
        "静态图导出完成: %s (%s, %dx%d, %d bytes)",
        target_path,
        fmt.value,
        width,
        height,
        file_size,
    )
    return ExportedImage(
        path=target_path,
        format=fmt,
        width=width,
        height=height,
        file_size_bytes=file_size,
    )
