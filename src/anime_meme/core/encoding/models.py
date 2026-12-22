"""媒体编码导出模块的数据结构定义。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from anime_meme.core.config import ImageFormat


@dataclass(frozen=True)
class ExportedImage:
    """静态表情包导出完成后的结果元数据。

    Attributes:
        path: 实际写入的本地文件路径。
        format: 导出使用的图像格式（PNG / JPEG / WebP / AVIF）。
        width: 最终输出图像宽度（像素）。
        height: 最终输出图像高度（像素）。
        file_size_bytes: 输出文件字节数。
    """

    path: Path
    format: ImageFormat
    width: int
    height: int
    file_size_bytes: int
