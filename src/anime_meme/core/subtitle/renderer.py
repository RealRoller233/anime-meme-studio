"""跨平台软字幕画面渲染（烧录）模块。

在用户显式开启 ``--burn-subtitle`` 时，将外挂或内嵌软字幕以经典「白字 + 黑描边」
样式居中渲染到已裁剪完成的静态图或动图每帧底部：
- 先裁剪后渲染：即使配合 ``--crop-subject`` 裁成 1:1 头像，字幕也完整居中不被裁掉；
- 跨平台自动寻找系统 CJK 中文字体（Linux ``fc-match`` / Windows 微软雅黑 / macOS 苹方），
  也支持用户通过 ``--subtitle-font`` 指定自定义字体；
- 默认关闭，绝不在未经授权时修改原图像素。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from anime_meme.core.exceptions import SubtitleError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.subtitle.loader import clean_subtitle_text

logger = get_logger(__name__)

_LINUX_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
    "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Bold.otf",
    "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_WINDOWS_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)
_MACOS_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


@dataclass(frozen=True)
class SubtitleRenderConfig:
    """软字幕画面渲染参数配置。"""

    font_path: Path | None = None
    font_size_ratio: float = 0.068
    bottom_margin_ratio: float = 0.045
    max_width_ratio: float = 0.90
    text_color: tuple[int, int, int] = (255, 255, 255)
    stroke_color: tuple[int, int, int] = (15, 15, 18)
    stroke_width_ratio: float = 0.10
    max_lines: int = 3


@lru_cache(maxsize=1)
def _discover_system_cjk_font() -> Path | None:
    """按操作系统自动探测可用的 CJK 中文字体文件路径。"""
    system = platform.system()

    if system == "Linux":
        fc_match = shutil.which("fc-match")
        if fc_match is not None:
            try:
                proc = subprocess.run(
                    [fc_match, ":lang=zh", "-f", "%{file}"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                candidate = proc.stdout.strip()
                if proc.returncode == 0 and candidate:
                    p = Path(candidate)
                    if p.exists() and p.is_file():
                        return p
            except (OSError, subprocess.SubprocessError):
                pass
        candidates = _LINUX_FONT_CANDIDATES
    elif system == "Windows":
        candidates = _WINDOWS_FONT_CANDIDATES
    elif system == "Darwin":
        candidates = _MACOS_FONT_CANDIDATES
    else:
        candidates = _LINUX_FONT_CANDIDATES

    for raw in candidates:
        p = Path(raw)
        if p.exists() and p.is_file():
            return p
    return None


def resolve_subtitle_font_path(
    custom_font_path: str | Path | None = None,
) -> Path | None:
    """解析字幕渲染所用的字体文件路径；若用户显式指定了不存在的路径则抛出 ``SubtitleError``。"""
    if custom_font_path is not None:
        path = Path(custom_font_path)
        if not path.exists() or not path.is_file():
            raise SubtitleError(f"指定的字幕字体文件不存在: {path}")
        return path
    return _discover_system_cjk_font()


@lru_cache(maxsize=32)
def _load_pil_font(
    font_path_str: str | None,
    font_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """带缓存加载 Pillow 字体，避免 GIF 逐帧重复打开字体文件。"""
    if font_path_str is not None:
        try:
            return ImageFont.truetype(font_path_str, size=font_size)
        except OSError as exc:
            logger.warning("加载字体文件失败 (%s)，回退默认字体: %s", font_path_str, exc)
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: float,
    max_lines: int,
) -> list[str]:
    """兼顾中日韩字符与英文单词的按像素宽度自动换行。"""
    segments = [part.strip() for part in text.split(" / ") if part.strip()]
    if not segments:
        segments = [text.strip()]

    lines: list[str] = []
    for seg in segments:
        current = ""
        for ch in seg:
            candidate = current + ch
            if current and draw.textlength(candidate, font=font) > max_width_px:
                # 英文单词尽量在空格处断行
                if ch != " " and " " in current:
                    head, tail = current.rsplit(" ", 1)
                    if head.strip():
                        lines.append(head.strip())
                        current = tail + ch
                        continue
                lines.append(current.strip())
                current = ch.lstrip()
            else:
                current = candidate
        if current.strip():
            lines.append(current.strip())

    if len(lines) > max_lines:
        kept = lines[:max_lines]
        last = kept[-1]
        while len(last) > 1 and draw.textlength(last + "…", font=font) > max_width_px:
            last = last[:-1]
        kept[-1] = last + "…"
        return kept
    return lines


def render_subtitle_on_frame(
    frame_rgb: np.ndarray,
    text: str,
    *,
    config: SubtitleRenderConfig | None = None,
) -> np.ndarray:
    """将清洗后的台词以经典白字黑描边样式渲染到图像底部，返回新数组（不修改原数组）。

    支持 3 通道 RGB 与 4 通道 RGBA 图像；空文本直接原样返回。
    """
    cleaned = clean_subtitle_text(text)
    if not cleaned:
        return frame_rgb

    cfg = config if config is not None else SubtitleRenderConfig()
    img_h, img_w = frame_rgb.shape[:2]
    has_alpha = frame_rgb.ndim == 3 and frame_rgb.shape[2] == 4

    font_path = resolve_subtitle_font_path(cfg.font_path)
    font_path_str = str(font_path) if font_path is not None else None

    # 根据画布高宽自适应字号，确保窄裁图（如 1:1 头像）也不会字大到爆框
    base_size = int(round(min(img_h, img_w * 0.85) * cfg.font_size_ratio))
    font_size = max(14, min(72, base_size))
    font = _load_pil_font(font_path_str, font_size)

    pil_img = Image.fromarray(frame_rgb, mode="RGBA" if has_alpha else "RGB").copy()
    draw = ImageDraw.Draw(pil_img)

    max_width_px = max(40.0, float(img_w) * cfg.max_width_ratio)
    lines = _wrap_text_lines(draw, cleaned, font, max_width_px, cfg.max_lines)

    # 若文本偏长折成多行且字号偏大，温和缩小一档让底部构图更清爽
    if len(lines) >= 2 and font_size > 20:
        font_size = max(16, int(round(font_size * 0.86)))
        font = _load_pil_font(font_path_str, font_size)
        lines = _wrap_text_lines(draw, cleaned, font, max_width_px, cfg.max_lines)

    stroke_w = max(2, int(round(font_size * cfg.stroke_width_ratio)))
    line_gap = max(4, int(round(font_size * 0.24)))

    line_metrics: list[tuple[str, float, float, float]] = []
    total_h = 0.0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
        lw = float(bbox[2] - bbox[0])
        lh = float(bbox[3] - bbox[1])
        top_offset = float(bbox[1])
        line_metrics.append((line, lw, lh, top_offset))
        total_h += lh
    if len(line_metrics) > 1:
        total_h += line_gap * (len(line_metrics) - 1)

    bottom_margin = max(8.0, float(img_h) * cfg.bottom_margin_ratio)
    y_cursor = max(4.0, float(img_h) - bottom_margin - total_h)

    fill_color: tuple[int, ...] = (
        (*cfg.text_color, 255) if has_alpha else cfg.text_color
    )
    stroke_fill: tuple[int, ...] = (
        (*cfg.stroke_color, 255) if has_alpha else cfg.stroke_color
    )

    for line, lw, lh, top_offset in line_metrics:
        x_pos = max(4.0, (float(img_w) - lw) * 0.5)
        draw.text(
            (x_pos, y_cursor - top_offset),
            line,
            font=font,
            fill=fill_color,
            stroke_width=stroke_w,
            stroke_fill=stroke_fill,
        )
        y_cursor += lh + line_gap

    return np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
