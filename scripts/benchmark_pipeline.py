"""Phase 6 端到端性能基准测试脚本（Benchmark）。

可零外部素材一键合成 8 秒 720p 多镜头动漫动作测试视频，或通过 ``--video`` 指定真实番剧，
对比实测：
1. 静态图提取（零 AI / 若本地已下载模型自动对比 ONNX Batch=1 vs Batch=8）；
2. 动图 GIF 并发编码（单进程 ``encode_workers=1`` vs 有界并发 ``encode_workers=4``）；
3. 实时进度与 ETA 回调事件统计。

运行方式：
    .venv/bin/python scripts/benchmark_pipeline.py
    .venv/bin/python scripts/benchmark_pipeline.py --video /path/to/episode.mkv --start 0 --end 60
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import av
import cv2
import numpy as np

from anime_meme.core.anime_ai import ModelManager
from anime_meme.core.config import (
    AnimatedFormat,
    AppConfig,
    DevicePreference,
    MediaExportProfile,
    SelectionProfile,
)
from anime_meme.core.pipeline import run_gif_pipeline, run_mvp_pipeline
from anime_meme.core.progress import ProgressEvent
from anime_meme.core.subject import OnnxSubjectAnalyzer


def _synthesize_benchmark_video(
    output_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    duration_sec: int = 8,
) -> Path:
    """合成含 4 个独立动作镜头的 720p 测试视频，用于可复现基准测试。"""
    total_frames = fps * duration_sec
    shot_len = max(1, total_frames // 4)
    bg_colors = [
        (215, 230, 245),
        (235, 220, 210),
        (210, 238, 222),
        (228, 218, 242),
    ]
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        cctx = getattr(stream, "cctx", stream.codec_context)
        cctx.width = width
        cctx.height = height
        cctx.pix_fmt = "yuv420p"

        for idx in range(total_frames):
            shot_id = min(3, idx // shot_len)
            local_i = idx - shot_id * shot_len
            img = np.full((height, width, 3), bg_colors[shot_id], dtype=np.uint8)
            cx = 360 + shot_id * 160
            cy = 340
            cv2.circle(img, (cx, cy), 105, (250, 222, 205), thickness=-1)
            cv2.circle(img, (cx, cy), 105, (30, 30, 35), thickness=4)
            swing = int(round(np.sin(local_i * 0.45) * 140))
            cv2.line(img, (cx + 80, cy + 70), (cx + 220 + swing, cy - abs(swing) // 2), (40, 85, 210), thickness=28)
            cv2.circle(img, (cx + 220 + swing, cy - abs(swing) // 2), 26, (250, 210, 185), thickness=-1)

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Anime Meme Studio Phase 6 性能基准测试")
    parser.add_argument("--video", default=None, help="可选真实视频路径（默认自动合成 8s 720p 视频）")
    parser.add_argument("--start", type=float, default=None, help="起始秒（可选）")
    parser.add_argument("--end", type=float, default=None, help="结束秒（可选）")
    parser.add_argument("--models-dir", default="models", help="本地 ONNX 模型目录")
    parser.add_argument("--workers", type=int, default=4, help="并发 GIF 编码对比线程数（默认 4）")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="anime_meme_bench_") as tmp:
        tmp_dir = Path(tmp)
        if args.video:
            video_path = Path(args.video)
        else:
            t_gen0 = time.perf_counter()
            video_path = _synthesize_benchmark_video(tmp_dir / "bench_720p.mp4")
            print(f"[准备] 已合成 8s 720p 4 镜头测试视频 ({time.perf_counter() - t_gen0:.2f}s)")

        sel = SelectionProfile(start_sec=args.start, end_sec=args.end)
        base_cfg = AppConfig(
            selection=sel,
            export=MediaExportProfile(
                animated_format=AnimatedFormat.GIF,
                gif_fps=12,
                gif_max_duration_sec=2.5,
                gif_max_width=480,
                gif_max_height=480,
            ),
        )

        # 1. 静态图零 AI + 进度回报测试
        events: list[ProgressEvent] = []
        t0 = time.perf_counter()
        mvp_rep = run_mvp_pipeline(
            video_path,
            config=base_cfg,
            output_dir=tmp_dir / "mvp_zero_ai",
            max_exports=12,
            progress_callback=events.append,
        )
        t_mvp = time.perf_counter() - t0
        print(
            f"[静图-零AI] 导出 {mvp_rep.exported_count} 张 | 耗时 {t_mvp:.2f}s | 进度事件 {len(events)} 次"
        )

        # 2. 若本地已下载 ONNX 模型，对比 Batch=1 vs Batch=8
        mgr = ModelManager(models_dir=args.models_dir)
        if mgr.check_status("anime_face").installed or mgr.check_status("wd_vit_tagger_v3").installed:
            analyzer = OnnxSubjectAnalyzer.from_model_manager(
                mgr, device_preference=DevicePreference.AUTO
            )
            t_b1 = time.perf_counter()
            rep_b1 = run_mvp_pipeline(
                video_path,
                config=base_cfg,
                output_dir=tmp_dir / "mvp_ai_b1",
                subject_analyzer=analyzer,
                max_exports=12,
                ai_batch_size=1,
            )
            dt_b1 = time.perf_counter() - t_b1

            t_b8 = time.perf_counter()
            rep_b8 = run_mvp_pipeline(
                video_path,
                config=base_cfg,
                output_dir=tmp_dir / "mvp_ai_b8",
                subject_analyzer=analyzer,
                max_exports=12,
                ai_batch_size=8,
            )
            dt_b8 = time.perf_counter() - t_b8
            speedup_ai = dt_b1 / max(dt_b8, 1e-6)
            print(
                f"[静图-ONNX] Batch=1: {dt_b1:.2f}s ({rep_b1.exported_count} 张) | "
                f"Batch=8: {dt_b8:.2f}s ({rep_b8.exported_count} 张) | 加速比 {speedup_ai:.2f}x"
            )
        else:
            print("[静图-ONNX] 未检测到本地模型，跳过 ONNX Batch=1 vs Batch=8 对比。")

        # 3. 动图 GIF 单进程 vs 有界并发对比
        t_g1 = time.perf_counter()
        gif_r1 = run_gif_pipeline(
            video_path,
            config=base_cfg,
            output_dir=tmp_dir / "gif_w1",
            encode_workers=1,
            max_exports=8,
        )
        dt_g1 = time.perf_counter() - t_g1

        t_gn = time.perf_counter()
        gif_rn = run_gif_pipeline(
            video_path,
            config=base_cfg,
            output_dir=tmp_dir / "gif_wn",
            encode_workers=max(1, args.workers),
            max_exports=8,
        )
        dt_gn = time.perf_counter() - t_gn
        speedup_gif = dt_g1 / max(dt_gn, 1e-6)
        print(
            f"[动图-GIF] workers=1: {dt_g1:.2f}s ({gif_r1.exported_count} 个) | "
            f"workers={args.workers}: {dt_gn:.2f}s ({gif_rn.exported_count} 个) | 加速比 {speedup_gif:.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
