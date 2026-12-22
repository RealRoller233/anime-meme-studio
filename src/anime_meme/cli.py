"""Anime Meme Studio 命令行入口（Phase 2 零 AI MVP CLI）。

基于 Python 标准库 ``argparse`` 提供轻量跨平台子命令：
- ``anime-meme env``：探测当前 Python / OS / FFmpeg / ONNX Runtime 环境；
- ``anime-meme extract <video>``：执行端到端静态表情包提取并生成 manifest.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace

from anime_meme import __version__
from anime_meme.core.config import (
    AnalysisPreset,
    AppConfig,
    ImageFormat,
)
from anime_meme.core.env_check import check_environment
from anime_meme.core.exceptions import AnimeMemeError
from anime_meme.core.logging_setup import setup_logging
from anime_meme.core.pipeline import run_mvp_pipeline
from anime_meme.core.vision.models import SamplingConfig


def build_parser() -> argparse.ArgumentParser:
    """构建顶层命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="anime-meme",
        description="Anime Meme Studio — 跨平台动漫表情包自动分析与提取命令行工具",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 子命令 1：env
    env_parser = subparsers.add_parser(
        "env",
        help="检查 Python、操作系统、FFmpeg 与 ONNX Runtime 运行环境",
    )
    env_parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出环境自检结果",
    )
    env_parser.add_argument(
        "--log-level",
        default="WARNING",
        help="日志级别（DEBUG/INFO/WARNING/ERROR），默认 WARNING",
    )

    # 子命令 2：extract
    extract_parser = subparsers.add_parser(
        "extract",
        help="从本地视频自动提取去重后的静态表情包（零 AI MVP 闭环）",
    )
    extract_parser.add_argument(
        "video",
        help="输入本地视频文件路径（如 .mp4 / .mkv）",
    )
    extract_parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="导出目录路径（默认读取配置中的 output_dir）",
    )
    extract_parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="可选 YAML 配置文件路径（默认使用内置默认配置）",
    )
    extract_parser.add_argument(
        "--preset",
        choices=[item.value for item in AnalysisPreset],
        default=None,
        help="覆盖分析速度/精度档位（fast / balanced / accurate）",
    )
    extract_parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="分析起始时间（秒）",
    )
    extract_parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="分析结束时间（秒）",
    )
    extract_parser.add_argument(
        "--format",
        dest="image_format",
        choices=[item.value for item in ImageFormat],
        default=None,
        help="覆盖静态图导出格式（png / jpeg / webp / avif）",
    )
    extract_parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=None,
        help="覆盖粗去重相似度阈值（0.0 ~ 1.0，越高越严格）",
    )
    extract_parser.add_argument(
        "--static-interval",
        type=float,
        default=None,
        help="覆盖静止镜头低频保底采样间隔（秒，如 0.8 或 1.2）",
    )
    extract_parser.add_argument(
        "--local-motion-threshold",
        type=float,
        default=None,
        help="覆盖局部变化区（转头/表情）峰值补采阈值（0.0 ~ 1.0，越小越灵敏）",
    )
    extract_parser.add_argument(
        "--max-export",
        type=int,
        default=None,
        help="最多导出的静态表情包张数（正整数）",
    )
    extract_parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="不在输出目录生成 manifest.json 清单文件",
    )
    extract_parser.add_argument(
        "--log-level",
        default=None,
        help="覆盖日志输出级别（DEBUG/INFO/WARNING/ERROR）",
    )

    return parser


def _handle_env(args: argparse.Namespace) -> int:
    """执行 env 环境检查子命令。"""
    setup_logging(level=args.log_level)
    info = check_environment()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print("Anime Meme Studio 运行环境检查：")
        print(f"  - Python 版本      : {info['python_version']}")
        print(f"  - 操作系统         : {info['platform_system']}")
        print(f"  - FFmpeg 可用      : {'是' if info['ffmpeg_available'] else '否'}")
        providers = ", ".join(info["onnxruntime_providers"]) or "未安装（待后续阶段接入）"
        print(f"  - ONNX 推理后端    : {providers}")
    return 0


def _handle_extract(args: argparse.Namespace) -> int:
    """执行 extract 零 AI 静态表情包提取子命令。"""
    config = AppConfig.from_yaml(args.config) if args.config else AppConfig()

    selection_updates: dict[str, object] = {}
    if args.preset is not None:
        selection_updates["analysis_preset"] = AnalysisPreset(args.preset)
    if args.start is not None:
        selection_updates["start_sec"] = args.start
    if args.end is not None:
        selection_updates["end_sec"] = args.end
    if args.dedup_threshold is not None:
        selection_updates["dedup_threshold"] = args.dedup_threshold

    if selection_updates:
        config = replace(
            config,
            selection=replace(config.selection, **selection_updates),  # type: ignore[arg-type]
        )

    if args.image_format is not None:
        config = replace(
            config,
            export=replace(config.export, image_format=ImageFormat(args.image_format)),
        )

    sampling_config: SamplingConfig | None = None
    if args.static_interval is not None or args.local_motion_threshold is not None:
        base_sampling = SamplingConfig.from_analysis_preset(
            config.selection.analysis_preset
        )
        sampling_overrides: dict[str, object] = {}
        if args.static_interval is not None:
            sampling_overrides["static_interval_sec"] = args.static_interval
            if args.static_interval < base_sampling.burst_min_interval_sec:
                sampling_overrides["burst_min_interval_sec"] = args.static_interval
        if args.local_motion_threshold is not None:
            sampling_overrides["local_motion_threshold"] = args.local_motion_threshold
        sampling_config = replace(base_sampling, **sampling_overrides)  # type: ignore[arg-type]

    effective_log_level = args.log_level if args.log_level is not None else config.log_level
    setup_logging(level=effective_log_level)

    report = run_mvp_pipeline(
        args.video,
        config=config,
        output_dir=args.output_dir,
        sampling_config=sampling_config,
        max_exports=args.max_export,
        write_manifest=not args.no_manifest,
    )

    print("提取完成：")
    print(f"  - 来源视频 : {report.source_video}")
    print(f"  - 原片规格 : {report.video_width}x{report.video_height} @ {report.video_fps:.2f} fps ({report.video_duration_sec:.2f}s)")
    print(f"  - 镜头数量 : {report.scene_count}")
    print(f"  - 初筛候选 : {report.sampled_count} 帧（粗去重拦截 {report.dedup_dropped_count} 帧）")
    print(f"  - 导出数量 : {report.exported_count} 张")
    print(f"  - 输出目录 : {report.output_dir}")
    if report.manifest_path is not None:
        print(f"  - 清单文件 : {report.manifest_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主入口函数，返回进程退出码（0 表示成功，非 0 表示失败）。"""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "env":
            return _handle_env(args)
        if args.command == "extract":
            return _handle_extract(args)
        parser.error(f"未知子命令: {args.command}")
        return 2
    except AnimeMemeError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
