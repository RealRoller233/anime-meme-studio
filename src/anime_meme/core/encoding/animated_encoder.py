"""基于 FFmpeg 两遍调色板与文件大小预算降级的动图编码器。

默认导出高质量 GIF（``palettegen=stats_mode=diff`` + ``paletteuse`` 两遍调色板），
扩展支持 Animated WebP 与 APNG；超出 ``MediaExportProfile.gif_max_size_mb`` 预算时，
自动按梯度降色数 / 微缩分辨率 / 微降帧率重试，绝不内嵌 AGPL 的 ``gifski``。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from anime_meme.core.config import AnimatedFormat, MediaExportProfile
from anime_meme.core.exceptions import ConfigError, DependencyError, ExportError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ExportedAnimation:
    """动图表情包导出完成后的结果元数据。"""

    path: Path
    format: AnimatedFormat
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    file_size_bytes: int
    degraded_steps: int = 0


def _ensure_ffmpeg() -> str:
    """确认系统 PATH 中存在 ffmpeg，缺失时抛出清晰的 DependencyError。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise DependencyError(
            "未在系统 PATH 中找到 ffmpeg 可执行文件，无法编码动图（GIF / WebP / APNG）。"
        )
    return ffmpeg_bin


def _normalize_frames(frames: Sequence[np.ndarray]) -> tuple[list[np.ndarray], str]:
    """校验帧序列尺寸与通道一致性，返回连续 uint8 帧列表与 FFmpeg 像素格式。"""
    if not frames:
        raise ConfigError("动图编码至少需要 1 帧图像")

    first = frames[0]
    if not isinstance(first, np.ndarray) or first.ndim != 3 or first.shape[2] not in (3, 4):
        raise ConfigError("动图帧必须为形状 (H, W, 3) 或 (H, W, 4) 的 numpy.ndarray")

    h, w, c = first.shape
    if h < 2 or w < 2:
        raise ConfigError(f"动图帧尺寸过小: {w}x{h}")

    pix_fmt = "rgba" if c == 4 else "rgb24"
    normalized: list[np.ndarray] = []
    for idx, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray) or frame.shape != (h, w, c):
            raise ConfigError(
                f"第 {idx} 帧尺寸/通道 {getattr(frame, 'shape', None)} 与首帧 {(h, w, c)} 不一致"
            )
        arr = frame if frame.dtype == np.uint8 else np.clip(frame, 0, 255).astype(np.uint8)
        normalized.append(np.ascontiguousarray(arr))
    return normalized, pix_fmt


def _resample_and_scale_frames(
    frames: list[np.ndarray],
    *,
    scale_factor: float,
    fps_factor: float,
    base_fps: float,
) -> tuple[list[np.ndarray], float]:
    """按降级系数微缩帧尺寸与抽减帧率，返回新帧序列与新 FPS。"""
    if fps_factor < 0.99 and len(frames) > 4:
        target_count = max(2, int(round(len(frames) * fps_factor)))
        indices = np.linspace(0, len(frames) - 1, target_count, dtype=int)
        selected = [frames[int(i)] for i in indices]
        new_fps = max(1.0, base_fps * (target_count / len(frames)))
    else:
        selected = frames
        new_fps = base_fps

    if scale_factor < 0.99:
        src_h, src_w = selected[0].shape[:2]
        new_w = max(16, int(round(src_w * scale_factor)) & ~1)
        new_h = max(16, int(round(src_h * scale_factor)) & ~1)
        resized = [
            np.ascontiguousarray(cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA))
            for f in selected
        ]
        return resized, new_fps

    return selected, new_fps


def _run_ffmpeg_pipe(
    cmd: list[str],
    raw_bytes: bytes,
) -> None:
    """通过标准输入管道向 FFmpeg 喂入原始帧字节并检查退出码。"""
    try:
        proc = subprocess.run(
            cmd,
            input=raw_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise ExportError(f"调用 FFmpeg 失败: {exc}") from exc

    if proc.returncode != 0:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        tail = "\n".join(stderr_msg.splitlines()[-6:])
        raise ExportError(f"FFmpeg 编码失败 (exit={proc.returncode}): {tail}")


def _encode_once(
    ffmpeg_bin: str,
    frames: list[np.ndarray],
    pix_fmt: str,
    fps: float,
    target_path: Path,
    fmt: AnimatedFormat,
    *,
    max_colors: int,
    dither: str,
    webp_quality: int,
    loop: int,
) -> int:
    """执行单次 FFmpeg 动图编码并返回输出文件字节数。"""
    height, width = frames[0].shape[:2]
    raw_bytes = b"".join(frame.tobytes() for frame in frames)
    input_args = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "pipe:0",
    ]

    if fmt is AnimatedFormat.GIF:
        reserve_transparent = "1" if pix_fmt == "rgba" else "0"
        with tempfile.TemporaryDirectory(prefix="anime_meme_pal_") as tmp_dir:
            palette_path = Path(tmp_dir) / "palette.png"
            # Pass 1: 生成针对当前动画运动区域优化的专属调色板
            pass1_cmd = [
                *input_args,
                "-vf",
                f"palettegen=max_colors={max_colors}:stats_mode=diff:reserve_transparent={reserve_transparent}",
                str(palette_path),
            ]
            _run_ffmpeg_pipe(pass1_cmd, raw_bytes)

            # Pass 2: 使用定制调色板 + 抖动算法编码高质量 GIF
            pass2_cmd = [
                *input_args,
                "-i",
                str(palette_path),
                "-lavfi",
                f"paletteuse=dither={dither}:diff_mode=rectangle",
                "-loop",
                str(loop),
                str(target_path),
            ]
            _run_ffmpeg_pipe(pass2_cmd, raw_bytes)
    elif fmt is AnimatedFormat.WEBP:
        cmd = [
            *input_args,
            "-c:v",
            "libwebp",
            "-lossless",
            "0",
            "-compression_level",
            "4",
            "-q:v",
            str(webp_quality),
            "-loop",
            str(loop),
            str(target_path),
        ]
        _run_ffmpeg_pipe(cmd, raw_bytes)
    elif fmt is AnimatedFormat.APNG:
        cmd = [
            *input_args,
            "-f",
            "apng",
            "-plays",
            str(loop),
            str(target_path),
        ]
        _run_ffmpeg_pipe(cmd, raw_bytes)
    else:
        raise ConfigError(f"不支持的动图格式: {fmt}")

    if not target_path.exists():
        raise ExportError(f"FFmpeg 未生成预期的动图文件: {target_path}")
    return target_path.stat().st_size


def encode_animated_frames(
    frames: Sequence[np.ndarray],
    output_path: str | Path,
    *,
    profile: MediaExportProfile | None = None,
    fps: float | None = None,
    loop: int = 0,
    dither: str = "sierra2_4a",
    max_colors: int = 256,
) -> ExportedAnimation:
    """将帧序列编码为高质量动图表情包，并按 ``gif_max_size_mb`` 自动降级重试。

    Args:
        frames: 同尺寸的 RGB/RGBA 帧数组序列。
        output_path: 目标输出路径（父目录自动创建）。
        profile: 可选 ``MediaExportProfile``；为 None 时采用默认配置（GIF, 12fps, 5MB上限）。
        fps: 可选帧率覆盖；为 None 时使用 ``profile.gif_fps``。
        loop: 循环次数（0 表示无限循环）。
        dither: GIF 抖动算法（默认 ``"sierra2_4a"``，动漫色彩过渡自然）。
        max_colors: GIF 初始调色板最大颜色数（16~256，默认 256）。

    Returns:
        ExportedAnimation: 导出结果元数据（含实际尺寸、帧率、体积与降级步数）。

    Raises:
        ConfigError: 帧序列或参数非法时抛出。
        DependencyError: 系统未安装 FFmpeg 时抛出。
        ExportError: FFmpeg 编码异常时抛出。
    """
    ffmpeg_bin = _ensure_ffmpeg()
    effective_profile = profile if profile is not None else MediaExportProfile()
    if not isinstance(effective_profile, MediaExportProfile):
        raise ConfigError("profile 必须为 MediaExportProfile 实例")

    base_fps = float(fps) if fps is not None else float(effective_profile.gif_fps)
    if base_fps <= 0.0 or base_fps > 60.0:
        raise ConfigError(f"fps 必须在 (0, 60] 范围内，当前值: {base_fps}")
    if isinstance(max_colors, bool) or not isinstance(max_colors, int) or not (16 <= max_colors <= 256):
        raise ConfigError(f"max_colors 必须在 16~256 范围内，当前值: {max_colors!r}")

    norm_frames, pix_fmt = _normalize_frames(frames)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    max_bytes = int(effective_profile.gif_max_size_mb * 1024 * 1024)
    fmt = effective_profile.animated_format

    # 体积预算梯度降级阶梯：(scale_factor, fps_factor, colors, webp_quality)
    attempts: list[tuple[float, float, int, int]] = [
        (1.00, 1.00, max_colors, 82),
        (1.00, 1.00, min(max_colors, 128), 68),
        (0.85, 1.00, min(max_colors, 128), 58),
        (0.72, 0.80, min(max_colors, 96), 48),
    ]

    final_size = 0
    final_frames = norm_frames
    final_fps = base_fps
    used_step = 0

    for step_idx, (scale_f, fps_f, colors, webp_q) in enumerate(attempts):
        cur_frames, cur_fps = _resample_and_scale_frames(
            norm_frames,
            scale_factor=scale_f,
            fps_factor=fps_f,
            base_fps=base_fps,
        )
        size_bytes = _encode_once(
            ffmpeg_bin,
            cur_frames,
            pix_fmt,
            cur_fps,
            target_path,
            fmt,
            max_colors=colors,
            dither=dither,
            webp_quality=webp_q,
            loop=loop,
        )
        final_size = size_bytes
        final_frames = cur_frames
        final_fps = cur_fps
        used_step = step_idx

        if size_bytes <= max_bytes:
            break
        if step_idx + 1 < len(attempts):
            logger.info(
                "动图 %s 体积 %.2f MB 超过预算 %.2f MB，触发第 %d 级自动降级重试...",
                target_path.name,
                size_bytes / (1024 * 1024),
                effective_profile.gif_max_size_mb,
                step_idx + 1,
            )

    out_h, out_w = final_frames[0].shape[:2]
    duration_sec = len(final_frames) / max(1e-6, final_fps)
    logger.info(
        "动图导出完成: %s (%s, %dx%d, %.1f fps, %d 帧, %.2f KB, 降级=%d)",
        target_path,
        fmt.value,
        out_w,
        out_h,
        final_fps,
        len(final_frames),
        final_size / 1024.0,
        used_step,
    )
    return ExportedAnimation(
        path=target_path,
        format=fmt,
        width=out_w,
        height=out_h,
        fps=final_fps,
        frame_count=len(final_frames),
        duration_sec=duration_sec,
        file_size_bytes=final_size,
        degraded_steps=used_step,
    )
