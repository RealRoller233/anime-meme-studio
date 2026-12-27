"""基于 FFmpeg 单遍滤镜图调色板（Lanczos + split/palettegen/paletteuse）的动图编码器。

默认导出高画质 GIF（``scale=W:H:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse``），
扩展支持 Animated WebP 与 APNG；默认不限体积、画质优先，当显式配置了
``MediaExportProfile.gif_max_size_mb`` 时自动按梯度温和降级重试，绝不内嵌 AGPL 的 ``gifski``。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from anime_meme.core.config import AnimatedFormat, MediaExportProfile
from anime_meme.core.exceptions import ConfigError, DependencyError, ExportError
from anime_meme.core.ffmpeg_utils import (
    resolve_ffmpeg_binary,
    subprocess_no_window_kwargs,
)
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
    """确认系统 PATH 或自定义配置中存在 ffmpeg，缺失时抛出清晰的 DependencyError。"""
    ffmpeg_bin = resolve_ffmpeg_binary()
    if ffmpeg_bin is None:
        raise DependencyError(
            "未找到 ffmpeg 可执行文件，无法编码动图（GIF / WebP / APNG）。"
            "请在系统安装 ffmpeg，或在桌面端「环境与模型管理」中手动指定 FFmpeg 路径。"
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


def _resample_frames(
    frames: list[np.ndarray],
    *,
    fps_factor: float,
    base_fps: float,
) -> tuple[list[np.ndarray], float]:
    """仅在触发极严体积预算降级时微降帧率。"""
    if fps_factor < 0.99 and len(frames) > 4:
        target_count = max(2, int(round(len(frames) * fps_factor)))
        indices = np.linspace(0, len(frames) - 1, target_count, dtype=int)
        selected = [frames[int(i)] for i in indices]
        new_fps = max(1.0, base_fps * (target_count / len(frames)))
        return selected, new_fps
    return frames, base_fps


def _even_dim(val: int, min_val: int = 16) -> int:
    clamped = max(min_val, val)
    return clamped if clamped % 2 == 0 else clamped - 1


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
            **subprocess_no_window_kwargs(),
        )
    except OSError as exc:
        raise ExportError(f"调用 FFmpeg 失败: {exc}") from exc

    if proc.returncode != 0:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        tail = "\n".join(stderr_msg.splitlines()[-6:])
        raise ExportError(f"FFmpeg 编码失败 (exit={proc.returncode}): {tail}")


def _encode_webp_with_pillow(
    frames: list[np.ndarray],
    pix_fmt: str,
    fps: float,
    target_path: Path,
    *,
    out_width: int,
    out_height: int,
    webp_quality: int,
    loop: int,
) -> None:
    """当系统 FFmpeg 未编入 libwebp（如部分 macOS Homebrew 构建）时，回退 Pillow 原生动画 WebP 编码。"""
    mode = "RGBA" if pix_fmt == "rgba" else "RGB"
    src_h, src_w = frames[0].shape[:2]
    need_resize = out_width != src_w or out_height != src_h

    pil_frames: list[Image.Image] = []
    for frame in frames:
        img = Image.fromarray(frame, mode=mode)
        if need_resize:
            img = img.resize((out_width, out_height), resample=Image.Resampling.LANCZOS)
        pil_frames.append(img)

    duration_ms = max(1, int(round(1000.0 / max(1.0, fps))))
    try:
        pil_frames[0].save(
            target_path,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=loop,
            quality=webp_quality,
            method=4,
        )
    except OSError as exc:
        raise ExportError(f"Pillow 回退编码 Animated WebP 失败 ({target_path}): {exc}") from exc


def _encode_once(
    ffmpeg_bin: str,
    frames: list[np.ndarray],
    pix_fmt: str,
    fps: float,
    target_path: Path,
    fmt: AnimatedFormat,
    *,
    out_width: int,
    out_height: int,
    max_colors: int,
    webp_quality: int,
    loop: int,
) -> int:
    """使用单次 FFmpeg 进程 + Lanczos 缩放与滤镜图编码动图并返回文件字节数。"""
    src_h, src_w = frames[0].shape[:2]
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
        f"{src_w}x{src_h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "pipe:0",
    ]

    scale_prefix = (
        f"scale={out_width}:{out_height}:flags=lanczos,"
        if (out_width != src_w or out_height != src_h)
        else ""
    )

    if fmt is AnimatedFormat.GIF:
        pal_opts: list[str] = []
        if max_colors < 256:
            pal_opts.append(f"max_colors={max_colors}")
        if pix_fmt == "rgba":
            pal_opts.append("reserve_transparent=1")
        pal_filter = (
            f"palettegen={':'.join(pal_opts)}" if pal_opts else "palettegen"
        )
        # 单进程滤镜图：Lanczos 缩放 -> split -> palettegen + paletteuse（无需写临时调色板）
        vf_expr = f"{scale_prefix}split[a][b];[a]{pal_filter}[p];[b][p]paletteuse"
        cmd = [
            *input_args,
            "-vf",
            vf_expr,
            "-loop",
            str(loop),
            str(target_path),
        ]
        _run_ffmpeg_pipe(cmd, raw_bytes)
    elif fmt is AnimatedFormat.WEBP:
        vf_args = ["-vf", f"scale={out_width}:{out_height}:flags=lanczos"] if scale_prefix else []
        cmd = [
            *input_args,
            *vf_args,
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
        try:
            _run_ffmpeg_pipe(cmd, raw_bytes)
        except ExportError as exc:
            err_lower = str(exc).lower()
            if "unknown encoder" in err_lower or "encoder not found" in err_lower:
                logger.info(
                    "系统 FFmpeg 未编入 libwebp 编码器，自动回退至 Pillow 原生 Animated WebP 编码。"
                )
                _encode_webp_with_pillow(
                    frames,
                    pix_fmt,
                    fps,
                    target_path,
                    out_width=out_width,
                    out_height=out_height,
                    webp_quality=webp_quality,
                    loop=loop,
                )
            else:
                raise
    elif fmt is AnimatedFormat.APNG:
        vf_args = ["-vf", f"scale={out_width}:{out_height}:flags=lanczos"] if scale_prefix else []
        cmd = [
            *input_args,
            *vf_args,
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
    target_size: tuple[int, int] | None = None,
    loop: int = 0,
    max_colors: int = 256,
) -> ExportedAnimation:
    """将帧序列通过 FFmpeg Lanczos + ``split/palettegen/paletteuse`` 编码为高画质动图。

    默认不限体积（``profile.gif_max_size_mb is None``），一次输出最佳画质；
    仅当显式设置 ``gif_max_size_mb`` 且超出预算时，才按梯度温和降级重试。

    Args:
        frames: 同尺寸的 RGB/RGBA 帧数组序列。
        output_path: 目标输出路径（父目录自动创建）。
        profile: 可选 ``MediaExportProfile``；为 None 时采用默认配置（GIF, 15fps, 不限体积）。
        fps: 可选帧率覆盖；为 None 时使用 ``profile.gif_fps``。
        target_size: 可选最终输出画布 ``(width, height)``，由 FFmpeg ``flags=lanczos`` 缩放。
        loop: 循环次数（0 表示无限循环）。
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
    src_h, src_w = norm_frames[0].shape[:2]
    if target_size is not None:
        base_w, base_h = target_size
        if base_w < 16 or base_h < 16:
            raise ConfigError(f"target_size 尺寸过小: {target_size}")
    else:
        base_w, base_h = src_w, src_h

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    max_bytes = (
        int(effective_profile.gif_max_size_mb * 1024 * 1024)
        if effective_profile.gif_max_size_mb is not None
        else None
    )
    fmt = effective_profile.animated_format

    # 不限体积时仅执行最高画质首遍；显式设定体积预算时支持最多 3 级温和降级
    if max_bytes is None:
        attempts: list[tuple[float, float, int, int]] = [(1.00, 1.00, max_colors, 84)]
    else:
        attempts = [
            (1.00, 1.00, max_colors, 84),
            (1.00, 1.00, min(max_colors, 128), 70),
            (0.85, 1.00, min(max_colors, 128), 58),
            (0.72, 0.80, min(max_colors, 96), 48),
        ]

    final_size = 0
    final_frames = norm_frames
    final_fps = base_fps
    final_w = base_w
    final_h = base_h
    used_step = 0

    for step_idx, (scale_f, fps_f, colors, webp_q) in enumerate(attempts):
        cur_frames, cur_fps = _resample_frames(
            norm_frames,
            fps_factor=fps_f,
            base_fps=base_fps,
        )
        cur_w = base_w if scale_f >= 0.99 else _even_dim(int(round(base_w * scale_f)))
        cur_h = base_h if scale_f >= 0.99 else _even_dim(int(round(base_h * scale_f)))

        size_bytes = _encode_once(
            ffmpeg_bin,
            cur_frames,
            pix_fmt,
            cur_fps,
            target_path,
            fmt,
            out_width=cur_w,
            out_height=cur_h,
            max_colors=colors,
            webp_quality=webp_q,
            loop=loop,
        )
        final_size = size_bytes
        final_frames = cur_frames
        final_fps = cur_fps
        final_w = cur_w
        final_h = cur_h
        used_step = step_idx

        if max_bytes is None or size_bytes <= max_bytes:
            break
        if step_idx + 1 < len(attempts):
            logger.info(
                "动图 %s 体积 %.2f MB 超过预算 %.2f MB，触发第 %d 级自动降级重试...",
                target_path.name,
                size_bytes / (1024 * 1024),
                effective_profile.gif_max_size_mb,
                step_idx + 1,
            )

    duration_sec = len(final_frames) / max(1e-6, final_fps)
    logger.info(
        "动图导出完成: %s (%s, %dx%d, %.1f fps, %d 帧, %.2f KB, 降级=%d)",
        target_path,
        fmt.value,
        final_w,
        final_h,
        final_fps,
        len(final_frames),
        final_size / 1024.0,
        used_step,
    )
    return ExportedAnimation(
        path=target_path,
        format=fmt,
        width=final_w,
        height=final_h,
        fps=final_fps,
        frame_count=len(final_frames),
        duration_sec=duration_sec,
        file_size_bytes=final_size,
        degraded_steps=used_step,
    )
