"""Anime Meme Studio 命令行入口（支持零 AI MVP 与 Phase 3A ONNX 主体识别）。

基于 Python 标准库 ``argparse`` 提供轻量跨平台子命令：
- ``anime-meme env``：探测当前 Python / OS / FFmpeg / ONNX Runtime 环境；
- ``anime-meme models list|download``：查看或按需下载开源 ONNX 动漫视觉模型；
- ``anime-meme extract <video>``：执行端到端静态表情包提取并生成 manifest.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace

from anime_meme import __version__
from anime_meme.core.anime_ai import BUILTIN_MODELS, CcipOnnxExtractor, ModelManager
from anime_meme.core.config import (
    EXPRESSION_PRESET_VALUES,
    AnalysisPreset,
    AnimatedFormat,
    AppConfig,
    DevicePreference,
    ExpressionPreset,
    GifCropMode,
    ImageFormat,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.cropping import CropTargetStrategy, StaticCropConfig
from anime_meme.core.env_check import check_environment
from anime_meme.core.exceptions import AnimeMemeError, ConfigError
from anime_meme.core.logging_setup import setup_logging
from anime_meme.core.pipeline import run_gif_pipeline, run_mvp_pipeline
from anime_meme.core.scoring import parse_emotion_categories
from anime_meme.core.subject import OnnxSubjectAnalyzer
from anime_meme.core.subtitle import (
    RapidOcrHardSubtitleDetector,
    discover_external_subtitle,
    list_embedded_subtitles,
    select_best_embedded_subtitle,
)
from anime_meme.core.vision.models import SamplingConfig
from anime_meme.services import (
    cluster_library_characters,
    match_library_character_by_reference,
    reprocess_gif_asset,
    reprocess_image_asset,
)
from anime_meme.storage import AssetKind, AssetQuery, LibraryStore


def _parse_subjects_arg(raw: str) -> tuple[SubjectCategory, ...]:
    """解析逗号分隔的主体类别参数（如 ``human,animal`` 或 ``all``）。"""
    parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ConfigError("--subjects 至少需要指定一个类别（human / animal / scenery / all）")
    categories: list[SubjectCategory] = []
    for part in parts:
        try:
            cat = SubjectCategory(part)
        except ValueError as exc:
            valid = ", ".join(item.value for item in SubjectCategory)
            raise ConfigError(f"不支持的主体类别 {part!r}，可选值: {valid}") from exc
        if cat not in categories:
            categories.append(cat)
    return tuple(categories)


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

    # 子命令 2：models
    models_parser = subparsers.add_parser(
        "models",
        help="查看或按需下载开源 ONNX 动漫视觉模型到本地 models/ 目录",
    )
    models_subparsers = models_parser.add_subparsers(dest="models_command", required=True)

    models_list_parser = models_subparsers.add_parser(
        "list",
        help="列出所有内置模型清单、开源协议、预估大小与本地下载状态",
    )
    models_list_parser.add_argument(
        "--models-dir",
        default="models",
        help="本地模型根目录（默认 models）",
    )
    models_list_parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出模型状态列表",
    )

    models_dl_parser = models_subparsers.add_parser(
        "download",
        help="显式下载指定模型或全部模型到本地 models/ 目录",
    )
    models_dl_parser.add_argument(
        "--model",
        choices=[*BUILTIN_MODELS.keys(), "all"],
        default="all",
        help="要下载的模型标识（默认 all，可选 anime_face / anime_head / wd_vit_tagger_v3）",
    )
    models_dl_parser.add_argument(
        "--models-dir",
        default="models",
        help="本地模型保存根目录（默认 models）",
    )
    models_dl_parser.add_argument(
        "--mirror",
        default=None,
        help="可选 HuggingFace 镜像站地址（如 https://hf-mirror.com）",
    )
    models_dl_parser.add_argument(
        "--force",
        action="store_true",
        help="即使本地已存在也重新下载覆盖",
    )
    models_dl_parser.add_argument(
        "--log-level",
        default="INFO",
        help="日志级别，默认 INFO",
    )

    # 子命令 3：extract
    extract_parser = subparsers.add_parser(
        "extract",
        help="从本地视频自动提取去重后的静态表情包（支持零 AI 与 ONNX 主体筛选）",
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
        "--use-ai",
        action="store_true",
        help="启用本地 ONNX 动漫主体识别与人物正脸优先（需先运行 anime-meme models download）",
    )
    extract_parser.add_argument(
        "--subjects",
        default=None,
        help="多选素材主体类别（逗号分隔：human,animal,scenery 或 all；指定后自动启用 AI 筛选）",
    )
    extract_parser.add_argument(
        "--expression-preset",
        choices=[item.value for item in ExpressionPreset],
        default=None,
        help="表情夸张度偏好快捷选择：low（平静/三无）| medium（均衡）| high（夸张颜艺）| unlimited（不区分），绝不修改原图",
    )
    extract_parser.add_argument(
        "--expression-preference",
        type=float,
        default=None,
        help="表情夸张度连续偏好值（0.0=极平静 ~ 1.0=极夸张，优先级高于 --expression-preset）",
    )
    extract_parser.add_argument(
        "--emotions",
        default=None,
        help="可选按情绪筛选（逗号分隔：calm,happy,surprised,angry,sad,shy,sleepy,confused,smug）",
    )
    extract_parser.add_argument(
        "--subtitle",
        default=None,
        help="可选外挂字幕文件路径（.ass/.ssa/.srt）；不指定时自动探测同目录同名外挂或内嵌文本软字幕",
    )
    extract_parser.add_argument(
        "--subtitle-track",
        type=int,
        default=None,
        help="显式选用视频容器内嵌第 N 条软字幕轨（0-based，可先用 anime-meme subtitles 查看轨号）",
    )
    extract_parser.add_argument(
        "--subtitle-mode",
        choices=[item.value for item in SubtitleMode],
        default=None,
        help="字幕筛选模式：special_priority（默认特殊台词优先）| no_subtitle_priority（无字幕优先）| unlimited（不限制）",
    )
    extract_parser.add_argument(
        "--subtitle-strict",
        action="store_true",
        help="开启字幕严格剔除开关（默认关闭，采用软排序防止全硬字幕番剧 0 输出）",
    )
    extract_parser.add_argument(
        "--subtitle-max-occlusion",
        type=float,
        default=None,
        help="字幕区域最大可接受遮挡画面比例（0.0 ~ 1.0，默认 0.25）",
    )
    extract_parser.add_argument(
        "--detect-hard-subtitle",
        action="store_true",
        help="无软字幕时启用零模型 OpenCV 底部硬字幕带存在性估算",
    )
    extract_parser.add_argument(
        "--use-ocr",
        action="store_true",
        help="无软字幕时启用可选 RapidOCR 硬字幕文字识别（需先安装 .[ocr] 可选组）",
    )
    extract_parser.add_argument(
        "--burn-subtitle",
        action="store_true",
        help="将外挂/内嵌软字幕以白字黑边渲染（烧录）到导出图片底部（先裁剪再配字，默认关闭不改原图）",
    )
    extract_parser.add_argument(
        "--subtitle-font",
        default=None,
        help="配合 --burn-subtitle 使用的自定义字体文件路径（.ttf/.ttc/.otf，默认自动寻找系统中文字体）",
    )
    extract_parser.add_argument(
        "--models-dir",
        default="models",
        help="本地 ONNX 模型目录（默认 models）",
    )
    extract_parser.add_argument(
        "--device",
        choices=[item.value for item in DevicePreference],
        default=None,
        help="ONNX 推理设备偏好（auto / cpu / cuda / dml / coreml）",
    )
    extract_parser.add_argument(
        "--crop-subject",
        action="store_true",
        help="开启以人物/动物为中心的真实原图背景留白裁剪（自动启用 AI 定位）",
    )
    extract_parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="输出图片目标高宽比（如 1:1、4:3、3:4、16:9），零拉伸不变形",
    )
    extract_parser.add_argument(
        "--crop-padding",
        type=float,
        default=None,
        help="主体周围截取真实原图背景的留白比例（0.0 ~ 2.0，默认 0.35）",
    )
    extract_parser.add_argument(
        "--crop-strategy",
        choices=[item.value for item in CropTargetStrategy],
        default=None,
        help="多人裁剪策略：primary（默认单人主角）| union（全体合框）| index（指定第N人）| each（每人单独裁一张）",
    )
    extract_parser.add_argument(
        "--crop-target-index",
        type=int,
        default=1,
        help="在 --crop-strategy index 模式下，选择画面从左到右第 N 个人物（1-based，默认 1）",
    )
    extract_parser.add_argument(
        "--strict-target",
        action="store_true",
        help="在 --crop-strategy index 模式下，若帧内人数不足则跳过该帧（默认回退主角防 0 输出）",
    )
    extract_parser.add_argument(
        "--allow-crop-overflow",
        action="store_true",
        help="超大留白超出原图边界时允许模糊/纯色补边（默认关闭，确保 100%% 真实原图）",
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
        "--db",
        default=None,
        help="可选本地 SQLite 素材库路径（如 library.db）；指定后提取完成自动入库",
    )
    extract_parser.add_argument(
        "--log-level",
        default=None,
        help="覆盖日志输出级别（DEBUG/INFO/WARNING/ERROR）",
    )

    # 子命令 4：extract-gif
    gif_parser = subparsers.add_parser(
        "extract-gif",
        help="从本地视频自动提取动作片段并导出三层动态裁剪动图（GIF / Animated WebP / APNG）",
    )
    gif_parser.add_argument(
        "video",
        help="输入本地视频文件路径（如 .mp4 / .mkv）",
    )
    gif_parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="动图导出目录路径（默认读取配置中的 output_dir）",
    )
    gif_parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="可选 YAML 配置文件路径",
    )
    gif_parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="分析或截取起始时间（秒）",
    )
    gif_parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="分析或截取结束时间（秒）",
    )
    gif_parser.add_argument(
        "--single-clip",
        action="store_true",
        help="跳过自动选段，直接将 --start 到 --end 的精准片段压制成 1 张动图",
    )
    gif_parser.add_argument(
        "--format",
        dest="animated_format",
        choices=[item.value for item in AnimatedFormat],
        default=None,
        help="动图输出格式（默认 gif，可选 webp / apng）",
    )
    gif_parser.add_argument(
        "--crop-mode",
        choices=[item.value for item in GifCropMode],
        default=None,
        help="GIF 三层裁剪画布模式：motion_priority_flexible_ratio（默认运动完整优先）| strict_ratio_with_padding（严格比例+补边）",
    )
    gif_parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="在 strict_ratio_with_padding 模式下指定严格高宽比（如 1:1、4:3）",
    )
    gif_parser.add_argument(
        "--crop-padding",
        type=float,
        default=None,
        help="运动包络框四周的真实原图留白比例（0.0 ~ 2.0，默认读取配置）",
    )
    gif_parser.add_argument(
        "--crop-strategy",
        choices=[
            CropTargetStrategy.PRIMARY.value,
            CropTargetStrategy.UNION.value,
            CropTargetStrategy.INDEX.value,
        ],
        default=CropTargetStrategy.PRIMARY.value,
        help="多人场景下运动包络框的主体选择策略（primary / union / index）",
    )
    gif_parser.add_argument(
        "--crop-target-index",
        type=int,
        default=1,
        help="在 --crop-strategy index 模式下选择从左到右第 N 个人（1-based，默认 1）",
    )
    gif_parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="动图输出帧率（1 ~ 60，默认 15）",
    )
    gif_parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="单个动图最大时长（秒，默认 4.0）",
    )
    gif_parser.add_argument(
        "--max-size-mb",
        type=float,
        default=None,
        help="可选单个动图体积上限（MB，默认不限制画质优先；传入如 5.0 时超限自动降级）",
    )
    gif_parser.add_argument(
        "--max-width",
        type=int,
        default=None,
        help="动图输出画布最大宽度上限（像素，默认 640）",
    )
    gif_parser.add_argument(
        "--max-height",
        type=int,
        default=None,
        help="动图输出画布最大高度上限（像素，默认 640）",
    )
    gif_parser.add_argument(
        "--use-ai",
        action="store_true",
        help="启用本地 ONNX 主体检测辅助运动包络框定位与筛选",
    )
    gif_parser.add_argument(
        "--subjects",
        default=None,
        help="可选主体筛选（仅支持 human、animal 或 human,animal；传 all 自动等价于 human,animal，不支持 scenery；指定后自动启用 AI）",
    )
    gif_parser.add_argument(
        "--expression-preset",
        choices=[item.value for item in ExpressionPreset],
        default=None,
        help="表情夸张度偏好快捷选择：low（平静/三无）| medium（均衡）| high（夸张颜艺）| unlimited（不区分），绝不修改原图",
    )
    gif_parser.add_argument(
        "--expression-preference",
        type=float,
        default=None,
        help="表情夸张度连续偏好值（0.0=极平静 ~ 1.0=极夸张，优先级高于 --expression-preset）",
    )
    gif_parser.add_argument(
        "--emotions",
        default=None,
        help="可选按情绪筛选（逗号分隔：calm,happy,surprised,angry,sad,shy,sleepy,confused,smug）",
    )
    gif_parser.add_argument(
        "--subtitle",
        default=None,
        help="可选外挂字幕文件路径（.ass/.ssa/.srt）；不指定时自动探测同目录同名外挂或内嵌文本软字幕",
    )
    gif_parser.add_argument(
        "--subtitle-track",
        type=int,
        default=None,
        help="显式选用视频容器内嵌第 N 条软字幕轨（0-based，可先用 anime-meme subtitles 查看轨号）",
    )
    gif_parser.add_argument(
        "--subtitle-mode",
        choices=[item.value for item in SubtitleMode],
        default=None,
        help="字幕筛选模式：special_priority（默认特殊台词优先）| no_subtitle_priority（无字幕优先）| unlimited（不限制）",
    )
    gif_parser.add_argument(
        "--subtitle-strict",
        action="store_true",
        help="开启字幕严格剔除开关（默认关闭，采用软排序防 0 输出）",
    )
    gif_parser.add_argument(
        "--subtitle-max-occlusion",
        type=float,
        default=None,
        help="字幕区域最大可接受遮挡画面比例（0.0 ~ 1.0，默认 0.25）",
    )
    gif_parser.add_argument(
        "--detect-hard-subtitle",
        action="store_true",
        help="无软字幕时启用零模型 OpenCV 底部硬字幕带存在性估算",
    )
    gif_parser.add_argument(
        "--use-ocr",
        action="store_true",
        help="无软字幕时启用可选 RapidOCR 硬字幕文字识别（需先安装 .[ocr] 可选组）",
    )
    gif_parser.add_argument(
        "--burn-subtitle",
        action="store_true",
        help="将外挂/内嵌软字幕按帧时间戳同步渲染（烧录）到导出动图底部（先裁剪再配字，默认关闭）",
    )
    gif_parser.add_argument(
        "--subtitle-font",
        default=None,
        help="配合 --burn-subtitle 使用的自定义字体文件路径（.ttf/.ttc/.otf，默认自动寻找系统中文字体）",
    )
    gif_parser.add_argument(
        "--models-dir",
        default="models",
        help="本地 ONNX 模型目录（默认 models）",
    )
    gif_parser.add_argument(
        "--device",
        choices=[item.value for item in DevicePreference],
        default=None,
        help="ONNX 推理设备偏好（auto / cpu / cuda / dml / coreml）",
    )
    gif_parser.add_argument(
        "--max-export",
        type=int,
        default=None,
        help="最多导出的动图个数（正整数）",
    )
    gif_parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="不在输出目录生成 gif_manifest.json 清单文件",
    )
    gif_parser.add_argument(
        "--db",
        default=None,
        help="可选本地 SQLite 素材库路径（如 library.db）；指定后提取完成自动入库",
    )
    gif_parser.add_argument(
        "--log-level",
        default=None,
        help="覆盖日志输出级别（DEBUG/INFO/WARNING/ERROR）",
    )

    # 子命令 5：subtitles（像播放器一样列出 MKV/MP4 内嵌字幕轨与同目录外挂字幕）
    sub_parser = subparsers.add_parser(
        "subtitles",
        help="查看视频内嵌的多条字幕轨（编号/语言/标题/格式）及同目录外挂字幕，便于配合 --subtitle-track 选轨",
    )
    sub_parser.add_argument(
        "video",
        help="输入本地视频文件路径（如 .mkv / .mp4）",
    )
    sub_parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出全部轨道信息",
    )

    # 子命令 6：library（本地 SQLite 素材库管理、多维检索与秒级重裁/重编码）
    lib_parser = subparsers.add_parser(
        "library",
        help="管理本地 SQLite 素材库：导入清单、多维检索、角色改名合并、批量导出与秒级重裁/重编码",
    )
    lib_sub = lib_parser.add_subparsers(dest="library_command", required=True)

    lib_import = lib_sub.add_parser("import", help="将 manifest.json 或 gif_manifest.json 导入 SQLite 库")
    lib_import.add_argument("manifest", help="manifest.json 或 gif_manifest.json 路径")
    lib_import.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_stats = lib_sub.add_parser("stats", help="查看素材库汇总统计")
    lib_stats.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")
    lib_stats.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    lib_search = lib_sub.add_parser("search", help="按视频/主体/情绪/表情强度/字幕/角色名多维检索素材")
    lib_search.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")
    lib_search.add_argument("--kind", choices=[k.value for k in AssetKind], default=None, help="素材类型（image / gif）")
    lib_search.add_argument("--video", default=None, help="按源视频文件名关键词过滤")
    lib_search.add_argument("--subject", default=None, help="按主体类别过滤（human / animal / scenery）")
    lib_search.add_argument("--emotion", default=None, help="按主情绪过滤（calm / happy / surprised 等）")
    lib_search.add_argument("--min-intensity", type=float, default=None, help="最低表情夸张强度（0.0 ~ 1.0）")
    lib_search.add_argument("--max-intensity", type=float, default=None, help="最高表情夸张强度（0.0 ~ 1.0）")
    lib_search.add_argument("--subtitle-contains", default=None, help="按字幕台词关键词模糊搜索")
    lib_search.add_argument("--character", default=None, help="按角色名称或角色 ID 过滤")
    lib_search.add_argument("--include-deleted", action="store_true", help="包含已软删除的素材")
    lib_search.add_argument("--limit", type=int, default=50, help="最多返回条数（默认 50）")
    lib_search.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    lib_recrop = lib_sub.add_parser("recrop", help="秒级重新裁剪并重编码库内单张静态图（不重跑视频分析）")
    lib_recrop.add_argument("asset_id", type=int, help="素材 ID（可从 library search 查看）")
    lib_recrop.add_argument("-o", "--output", required=True, help="新输出图片文件路径（如 ./recropped.png）")
    lib_recrop.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")
    lib_recrop.add_argument("--aspect-ratio", default=None, help="目标高宽比（如 1:1、4:3、16:9）")
    lib_recrop.add_argument("--crop-padding", type=float, default=0.35, help="主体四周留白比例（默认 0.35）")
    lib_recrop.add_argument(
        "--crop-strategy",
        choices=[item.value for item in CropTargetStrategy],
        default=CropTargetStrategy.PRIMARY.value,
        help="多人裁剪策略（primary / union / index）",
    )
    lib_recrop.add_argument("--crop-target-index", type=int, default=1, help="index 模式下选择第 N 人（1-based）")
    lib_recrop.add_argument("--format", dest="image_format", choices=[item.value for item in ImageFormat], default=None, help="输出格式覆盖（png / jpeg / webp / avif）")
    lib_recrop.add_argument("--burn-subtitle", action="store_true", help="将字幕烧录到新裁图底部")
    lib_recrop.add_argument("--subtitle-text", default=None, help="自定义覆盖烧录台词文本")
    lib_recrop.add_argument("--subtitle-font", default=None, help="自定义字幕字体路径")
    lib_recrop.add_argument("--update-record", action="store_true", help="同时用新输出文件更新数据库原记录")

    lib_regif = lib_sub.add_parser("reencode-gif", help="秒级重新裁剪并重编库内单条动图（改帧率/体积/比例/补烧字幕）")
    lib_regif.add_argument("asset_id", type=int, help="动图素材 ID")
    lib_regif.add_argument("-o", "--output", required=True, help="新输出动图路径（如 ./reencoded.gif）")
    lib_regif.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")
    lib_regif.add_argument("--fps", type=int, default=None, help="新输出帧率")
    lib_regif.add_argument("--max-width", type=int, default=None, help="新画布最大宽度")
    lib_regif.add_argument("--max-height", type=int, default=None, help="新画布最大高度")
    lib_regif.add_argument("--max-size-mb", type=float, default=None, help="可选体积上限（MB）")
    lib_regif.add_argument("--format", dest="animated_format", choices=[item.value for item in AnimatedFormat], default=None, help="新动图格式（gif / webp / apng）")
    lib_regif.add_argument("--crop-mode", choices=[item.value for item in GifCropMode], default=None, help="GIF 裁剪画布模式")
    lib_regif.add_argument("--aspect-ratio", default=None, help="严格比例模式下的目标高宽比")
    lib_regif.add_argument("--crop-padding", type=float, default=None, help="留白比例")
    lib_regif.add_argument("--burn-subtitle", action="store_true", help="为动图补烧字幕")
    lib_regif.add_argument("--subtitle-text", default=None, help="自定义静态配字文本")
    lib_regif.add_argument("--subtitle-track", type=int, default=None, help="烧录内嵌字幕时指定的轨号")
    lib_regif.add_argument("--subtitle-font", default=None, help="自定义字体路径")
    lib_regif.add_argument("--update-record", action="store_true", help="同时用新输出更新数据库原记录")

    lib_del = lib_sub.add_parser("delete", help="批量软删除指定素材 ID（不删磁盘原图，可随时恢复）")
    lib_del.add_argument("asset_ids", nargs="+", type=int, help="一个或多个素材 ID")
    lib_del.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_restore = lib_sub.add_parser("restore", help="批量恢复已软删除的素材 ID")
    lib_restore.add_argument("asset_ids", nargs="+", type=int, help="一个或多个素材 ID")
    lib_restore.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_export = lib_sub.add_parser("export", help="将指定素材 ID 批量复制导出到精选目录")
    lib_export.add_argument("asset_ids", nargs="+", type=int, help="一个或多个素材 ID")
    lib_export.add_argument("-o", "--output-dir", required=True, help="精选导出目标目录")
    lib_export.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_chars = lib_sub.add_parser("characters", help="列出库内全部角色及其素材数量")
    lib_chars.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_rename = lib_sub.add_parser("rename-character", help="为聚类角色重命名（如将 char_001 改为“东云名乃”）")
    lib_rename.add_argument("character_id", help="原角色 ID")
    lib_rename.add_argument("new_name", help="新角色名称")
    lib_rename.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_merge = lib_sub.add_parser("merge-characters", help="将两个聚类角色合并为一个角色")
    lib_merge.add_argument("source_character_id", help="待合并的源角色 ID（合并后移除）")
    lib_merge.add_argument("target_character_id", help="保留的目标角色 ID")
    lib_merge.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")

    lib_cluster = lib_sub.add_parser(
        "cluster-characters",
        help="使用 CCIP ONNX 模型对库内人物素材做跨镜头无监督聚类（需先 models download --model ccip）",
    )
    lib_cluster.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")
    lib_cluster.add_argument("--models-dir", default="models", help="本地 ONNX 模型目录（默认 models）")
    lib_cluster.add_argument(
        "--device",
        choices=[item.value for item in DevicePreference],
        default=DevicePreference.AUTO.value,
        help="ONNX 推理设备偏好（auto / cpu / cuda / dml / coreml）",
    )
    lib_cluster.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="同角色判定最大距离阈值（默认按模型推荐 0.1785；越小越严格）",
    )
    lib_cluster.add_argument(
        "--min-cluster-size",
        type=int,
        default=2,
        help="独立角色簇最少包含素材数（默认 2，过滤孤立路人帧）",
    )
    lib_cluster.add_argument("--video", default=None, help="可选仅对某视频文件名的素材聚类")
    lib_cluster.add_argument(
        "--only-unassigned",
        action="store_true",
        help="仅对尚未归类角色的新素材做增量聚类，不覆盖已命名角色",
    )
    lib_cluster.add_argument("--json", action="store_true", help="以 JSON 格式输出聚类报告")

    lib_match = lib_sub.add_parser(
        "match-character",
        help="给定 1 张角色参考图与角色名字，用 CCIP 一键在素材库里标定全部同角色素材",
    )
    lib_match.add_argument("reference_image", help="目标角色的单人参考图片路径")
    lib_match.add_argument("character_name", help="赋予该角色的名称（如 东云名乃）")
    lib_match.add_argument("--db", default="library.db", help="SQLite 数据库路径（默认 library.db）")
    lib_match.add_argument("--models-dir", default="models", help="本地 ONNX 模型目录（默认 models）")
    lib_match.add_argument(
        "--device",
        choices=[item.value for item in DevicePreference],
        default=DevicePreference.AUTO.value,
        help="ONNX 推理设备偏好（auto / cpu / cuda / dml / coreml）",
    )
    lib_match.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="参考图匹配最大距离阈值（默认按模型推荐 0.1785）",
    )
    lib_match.add_argument("--video", default=None, help="可选仅在某视频的素材内检索匹配")
    lib_match.add_argument("--json", action="store_true", help="以 JSON 格式输出匹配结果")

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
        providers = ", ".join(info["onnxruntime_providers"]) or "未安装"
        print(f"  - ONNX 推理后端    : {providers}")
    return 0


def _handle_models(args: argparse.Namespace) -> int:
    """执行 models list / download 子命令。"""
    manager = ModelManager(models_dir=args.models_dir)
    if args.models_command == "list":
        statuses = manager.list_statuses()
        if args.json:
            payload = [
                {
                    "key": st.spec.key,
                    "display_name": st.spec.display_name,
                    "license": st.spec.license_name,
                    "repo_id": st.spec.repo_id,
                    "approx_size_mb": st.spec.approx_size_mb,
                    "installed": st.installed,
                    "missing_files": list(st.missing_files),
                    "local_dir": str(st.local_dir),
                }
                for st in statuses
            ]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"内置 ONNX 模型清单（本地目录: {manager.models_dir}）：")
            for st in statuses:
                flag = "已就绪" if st.installed else "未下载"
                print(
                    f"  - [{flag}] {st.spec.key:<18} | {st.spec.license_name:<10} | "
                    f"约 {st.spec.approx_size_mb:>3} MB | {st.spec.display_name}"
                )
                print(f"      用途: {st.spec.description}")
        return 0

    if args.models_command == "download":
        setup_logging(level=args.log_level)
        targets = list(BUILTIN_MODELS.keys()) if args.model == "all" else [args.model]
        for key in targets:
            paths = manager.download_model(
                key,
                endpoint=args.mirror,
                force=args.force,
            )
            print(f"[完成] {key}: {', '.join(str(p) for p in paths)}")
        return 0

    raise ConfigError(f"未知 models 子命令: {args.models_command}")


def _handle_extract(args: argparse.Namespace) -> int:
    """执行 extract 静态表情包提取子命令（支持可选 ONNX 主体识别）。"""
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
    if args.subjects is not None:
        selection_updates["subject_categories"] = _parse_subjects_arg(args.subjects)
    if args.expression_preset is not None:
        preset_enum = ExpressionPreset(args.expression_preset)
        selection_updates["expression_preset"] = preset_enum
        selection_updates["expression_preference"] = EXPRESSION_PRESET_VALUES[preset_enum]
    if args.expression_preference is not None:
        selection_updates["expression_preference"] = args.expression_preference
    if args.subtitle_mode is not None:
        selection_updates["subtitle_mode"] = SubtitleMode(args.subtitle_mode)
    if args.subtitle_strict:
        selection_updates["subtitle_strict_filter"] = True
    if args.subtitle_max_occlusion is not None:
        selection_updates["subtitle_max_occlusion"] = args.subtitle_max_occlusion
    parsed_emotions = (
        parse_emotion_categories(args.emotions) if args.emotions is not None else None
    )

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

    if args.device is not None:
        config = replace(config, device_preference=DevicePreference(args.device))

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

    crop_requested = bool(
        args.crop_subject
        or args.aspect_ratio is not None
        or args.crop_padding is not None
        or args.crop_strategy is not None
        or config.export.image_aspect_ratio is not None
    )
    crop_config: StaticCropConfig | None = None
    if crop_requested:
        crop_config = StaticCropConfig(
            aspect_ratio=(
                args.aspect_ratio
                if args.aspect_ratio is not None
                else config.export.image_aspect_ratio
            ),
            padding_ratio=(
                args.crop_padding
                if args.crop_padding is not None
                else 0.35
            ),
            target_strategy=(
                CropTargetStrategy(args.crop_strategy)
                if args.crop_strategy is not None
                else CropTargetStrategy.PRIMARY
            ),
            target_index=args.crop_target_index,
            strict_target=bool(args.strict_target),
            allow_overflow_padding=bool(args.allow_crop_overflow),
            padding_fill_mode=config.export.padding_fill_mode,
        )

    subject_analyzer = None
    expression_requested = bool(
        args.expression_preset is not None
        or args.expression_preference is not None
        or parsed_emotions is not None
    )
    ai_enabled = bool(
        args.use_ai
        or args.subjects is not None
        or args.crop_subject
        or args.crop_strategy is not None
        or expression_requested
    )
    if ai_enabled:
        resolved_subjects = set(config.selection.resolved_subject_categories)
        require_tagger = (
            expression_requested
            or SubjectCategory.ANIMAL in resolved_subjects
            or SubjectCategory.SCENERY in resolved_subjects
        )
        manager = ModelManager(models_dir=args.models_dir)
        subject_analyzer = OnnxSubjectAnalyzer.from_model_manager(
            manager,
            device_preference=config.device_preference,
            require_tagger=require_tagger,
        )

    ocr_detector = RapidOcrHardSubtitleDetector() if args.use_ocr else None

    report = run_mvp_pipeline(
        args.video,
        config=config,
        output_dir=args.output_dir,
        sampling_config=sampling_config,
        subject_analyzer=subject_analyzer,
        crop_config=crop_config,
        emotions=parsed_emotions,
        subtitle_path=args.subtitle,
        subtitle_stream_index=args.subtitle_track,
        detect_hard_subtitle=bool(args.detect_hard_subtitle),
        ocr_detector=ocr_detector,
        burn_subtitle=bool(args.burn_subtitle),
        subtitle_font_path=args.subtitle_font,
        max_exports=args.max_export,
        write_manifest=not args.no_manifest,
    )

    print("提取完成：")
    print(f"  - 来源视频 : {report.source_video}")
    print(
        f"  - 原片规格 : {report.video_width}x{report.video_height} "
        f"@ {report.video_fps:.2f} fps ({report.video_duration_sec:.2f}s)"
    )
    print(f"  - 镜头数量 : {report.scene_count}")
    print(
        f"  - 初筛候选 : {report.sampled_count} 帧（粗去重拦截 {report.dedup_dropped_count} 帧"
        + (
            f"，AI 主体筛选过滤 {report.subject_filtered_count} 帧"
            if ai_enabled
            else ""
        )
        + "）"
    )
    print(f"  - 导出数量 : {report.exported_count} 张")
    if report.subtitle_summary is not None:
        print(f"  - 字幕来源 : {report.subtitle_summary}")
    print(f"  - 输出目录 : {report.output_dir}")
    if report.manifest_path is not None:
        print(f"  - 清单文件 : {report.manifest_path}")
    if args.db:
        with LibraryStore(args.db) as store:
            imported = store.import_mvp_report(report)
        print(f"  - 素材入库 : 已写入 {imported} 条记录 -> {args.db}")
    return 0


def _handle_extract_gif(args: argparse.Namespace) -> int:
    """执行 extract-gif 动图表情包提取子命令（FFmpeg 两遍调色板 + 三层动态裁剪）。"""
    config = AppConfig.from_yaml(args.config) if args.config else AppConfig()

    selection_updates: dict[str, object] = {}
    if args.start is not None:
        selection_updates["start_sec"] = args.start
    if args.end is not None:
        selection_updates["end_sec"] = args.end
    if args.subjects is not None:
        parsed_subjects = _parse_subjects_arg(args.subjects)
        if SubjectCategory.SCENERY in parsed_subjects:
            raise ConfigError(
                "动态表情包（extract-gif）不支持风景（scenery）主体，请选择 human 和/或 animal。"
            )
        if SubjectCategory.ALL in parsed_subjects:
            parsed_subjects = (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
        selection_updates["subject_categories"] = parsed_subjects
    elif args.config is None:
        # 动图默认统一筛选人物与动物（Option A），不割裂人宠互动场景，保留 --subjects 供高级覆盖
        selection_updates["subject_categories"] = (
            SubjectCategory.HUMAN,
            SubjectCategory.ANIMAL,
        )
    else:
        cfg_subjects = config.selection.subject_categories
        if SubjectCategory.SCENERY in cfg_subjects:
            raise ConfigError(
                "动态表情包（extract-gif）不支持风景（scenery）主体，请调整配置文件中的 subject_categories。"
            )
        if SubjectCategory.ALL in cfg_subjects:
            selection_updates["subject_categories"] = (
                SubjectCategory.HUMAN,
                SubjectCategory.ANIMAL,
            )
    if args.expression_preset is not None:
        preset_enum = ExpressionPreset(args.expression_preset)
        selection_updates["expression_preset"] = preset_enum
        selection_updates["expression_preference"] = EXPRESSION_PRESET_VALUES[preset_enum]
    if args.expression_preference is not None:
        selection_updates["expression_preference"] = args.expression_preference
    if args.subtitle_mode is not None:
        selection_updates["subtitle_mode"] = SubtitleMode(args.subtitle_mode)
    if args.subtitle_strict:
        selection_updates["subtitle_strict_filter"] = True
    if args.subtitle_max_occlusion is not None:
        selection_updates["subtitle_max_occlusion"] = args.subtitle_max_occlusion
    parsed_emotions = (
        parse_emotion_categories(args.emotions) if args.emotions is not None else None
    )
    if selection_updates:
        config = replace(
            config,
            selection=replace(config.selection, **selection_updates),  # type: ignore[arg-type]
        )

    export_updates: dict[str, object] = {}
    if args.animated_format is not None:
        export_updates["animated_format"] = AnimatedFormat(args.animated_format)
    if args.crop_mode is not None:
        export_updates["gif_crop_mode"] = GifCropMode(args.crop_mode)
    if args.crop_padding is not None:
        export_updates["crop_padding_ratio"] = args.crop_padding
    if args.fps is not None:
        export_updates["gif_fps"] = args.fps
    if args.max_duration is not None:
        export_updates["gif_max_duration_sec"] = args.max_duration
    if args.max_size_mb is not None:
        export_updates["gif_max_size_mb"] = args.max_size_mb
    if args.max_width is not None:
        export_updates["gif_max_width"] = args.max_width
    if args.max_height is not None:
        export_updates["gif_max_height"] = args.max_height
    if export_updates:
        config = replace(
            config,
            export=replace(config.export, **export_updates),  # type: ignore[arg-type]
        )

    if args.device is not None:
        config = replace(config, device_preference=DevicePreference(args.device))

    effective_log_level = args.log_level if args.log_level is not None else config.log_level
    setup_logging(level=effective_log_level)

    subject_analyzer = None
    expression_requested = bool(
        args.expression_preset is not None
        or args.expression_preference is not None
        or parsed_emotions is not None
    )
    ai_enabled = bool(args.use_ai or args.subjects is not None or expression_requested)
    if ai_enabled:
        resolved_subjects = set(config.selection.resolved_subject_categories)
        require_tagger = (
            expression_requested
            or SubjectCategory.ANIMAL in resolved_subjects
            or SubjectCategory.SCENERY in resolved_subjects
        )
        manager = ModelManager(models_dir=args.models_dir)
        subject_analyzer = OnnxSubjectAnalyzer.from_model_manager(
            manager,
            device_preference=config.device_preference,
            require_tagger=require_tagger,
        )

    ocr_detector = RapidOcrHardSubtitleDetector() if args.use_ocr else None

    report = run_gif_pipeline(
        args.video,
        config=config,
        output_dir=args.output_dir,
        subject_analyzer=subject_analyzer,
        emotions=parsed_emotions,
        subtitle_path=args.subtitle,
        subtitle_stream_index=args.subtitle_track,
        detect_hard_subtitle=bool(args.detect_hard_subtitle),
        ocr_detector=ocr_detector,
        burn_subtitle=bool(args.burn_subtitle),
        subtitle_font_path=args.subtitle_font,
        aspect_ratio=args.aspect_ratio,
        crop_padding=args.crop_padding,
        crop_mode=config.export.gif_crop_mode,
        target_strategy=CropTargetStrategy(args.crop_strategy),
        target_index=args.crop_target_index,
        single_clip=bool(args.single_clip),
        max_exports=args.max_export,
        write_manifest=not args.no_manifest,
    )

    print("动图提取完成：")
    print(f"  - 来源视频 : {report.source_video}")
    print(
        f"  - 原片规格 : {report.video_width}x{report.video_height} "
        f"@ {report.video_fps:.2f} fps ({report.video_duration_sec:.2f}s)"
    )
    print(
        f"  - 候选片段 : {report.candidate_clip_count} 个"
        + (
            f"（AI 主体过滤 {report.subject_filtered_count} 个）"
            if ai_enabled
            else ""
        )
    )
    print(f"  - 导出动图 : {report.exported_count} 个（格式: {config.export.animated_format.value}）")
    if report.subtitle_summary is not None:
        print(f"  - 字幕来源 : {report.subtitle_summary}")
    print(f"  - 输出目录 : {report.output_dir}")
    if report.manifest_path is not None:
        print(f"  - 清单文件 : {report.manifest_path}")
    if args.db:
        with LibraryStore(args.db) as store:
            imported = store.import_gif_report(report)
        print(f"  - 素材入库 : 已写入 {imported} 条记录 -> {args.db}")
    return 0


def _handle_subtitles(args: argparse.Namespace) -> int:
    """执行 subtitles 子命令，列出 MKV/MP4 内嵌全部字幕轨与同目录外挂字幕。"""
    streams = list_embedded_subtitles(args.video)
    recommended = select_best_embedded_subtitle(streams)
    sidecar = discover_external_subtitle(args.video)

    if args.json:
        payload = {
            "video": str(args.video),
            "sidecar_external": str(sidecar) if sidecar else None,
            "recommended_track_index": (
                recommended.stream_index if recommended is not None else None
            ),
            "embedded_tracks": [item.to_dict() for item in streams],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"视频字幕轨道检查: {args.video}")
    if sidecar is not None:
        print(f"  - 同目录外挂字幕 : {sidecar.name}")
    if not streams:
        print("  - 容器内嵌字幕轨 : 未检测到内嵌字幕轨")
        return 0

    print(f"  - 容器内嵌字幕轨（共 {len(streams)} 条）:")
    for item in streams:
        kind_tag = "文本软字幕-支持筛选与烧录" if item.is_text else "位图字幕-不支持纯文本解析"
        rec_tag = (
            " [推荐]"
            if recommended is not None and item.stream_index == recommended.stream_index
            else ""
        )
        def_tag = " [默认轨]" if item.is_default else ""
        lang_str = item.language or "-"
        title_str = item.title or "-"
        print(
            f"    #{item.stream_index} | codec={item.codec:<18} | lang={lang_str:<5} | "
            f"title={title_str} | {kind_tag}{def_tag}{rec_tag}"
        )

    if recommended is not None:
        print(
            f"\n选轨示例：在 extract 或 extract-gif 中加上 "
            f"`--subtitle-track {recommended.stream_index} --burn-subtitle`"
        )
    else:
        print(
            "\n提示：该视频内嵌字幕均为蓝光位图字幕（如 PGS/VobSub），"
            "可改用外挂 `--subtitle xxx.ass` 或开启 `--detect-hard-subtitle` / `--use-ocr`。"
        )
    return 0


def _handle_library(args: argparse.Namespace) -> int:
    """执行 library 本地 SQLite 素材库管理子命令组。"""
    cmd = args.library_command
    with LibraryStore(args.db) as store:
        if cmd == "import":
            count = store.import_manifest_file(args.manifest)
            print(f"已从 {args.manifest} 导入 {count} 条素材记录 -> {store.db_path}")
            return 0

        if cmd == "stats":
            stats = store.get_stats()
            if args.json:
                print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(f"素材库统计 ({stats.db_path}):")
                print(f"  - 来源视频数 : {stats.video_count}")
                print(f"  - 有效静态图 : {stats.active_image_count}")
                print(f"  - 有效动图   : {stats.active_gif_count}")
                print(f"  - 已软删除   : {stats.deleted_count}")
                print(f"  - 角色数量   : {stats.character_count}")
            return 0

        if cmd == "search":
            query = AssetQuery(
                kind=AssetKind(args.kind) if args.kind else None,
                video_name_contains=args.video,
                subject=args.subject,
                emotion=args.emotion,
                min_expression_intensity=args.min_intensity,
                max_expression_intensity=args.max_intensity,
                subtitle_contains=args.subtitle_contains,
                character_query=args.character,
                include_deleted=bool(args.include_deleted),
                limit=args.limit,
            )
            items = store.query_assets(query)
            if args.json:
                print(
                    json.dumps(
                        [item.to_dict() for item in items],
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(f"共检索到 {len(items)} 条素材（库: {store.db_path}）：")
                for item in items:
                    emo = item.primary_emotion or "-"
                    char_label = item.character_name or item.character_id or "-"
                    sub_preview = (
                        f" | 字幕={item.subtitle_text[:24]}"
                        if item.subtitle_text
                        else ""
                    )
                    del_tag = " [已删除]" if item.is_deleted else ""
                    print(
                        f"  #{item.asset_id:<4} [{item.kind.value:<5}] {item.width}x{item.height} "
                        f"| 主体={item.primary_subject or '-':<7} | 情绪={emo:<9} "
                        f"| 角色={char_label}{sub_preview}{del_tag} -> {item.file_name}"
                    )
            return 0

        if cmd == "recrop":
            saved = reprocess_image_asset(
                store,
                args.asset_id,
                args.output,
                aspect_ratio=args.aspect_ratio,
                crop_padding=args.crop_padding,
                target_strategy=CropTargetStrategy(args.crop_strategy),
                target_index=args.crop_target_index,
                image_format=(
                    ImageFormat(args.image_format) if args.image_format else None
                ),
                burn_subtitle=bool(args.burn_subtitle),
                subtitle_text=args.subtitle_text,
                subtitle_font_path=args.subtitle_font,
                update_record=bool(args.update_record),
            )
            print(
                f"秒级重裁完成: asset #{args.asset_id} -> {saved.path} "
                f"({saved.width}x{saved.height}, {saved.format.value})"
            )
            return 0

        if cmd == "reencode-gif":
            exported = reprocess_gif_asset(
                store,
                args.asset_id,
                args.output,
                fps=args.fps,
                max_width=args.max_width,
                max_height=args.max_height,
                max_size_mb=args.max_size_mb,
                animated_format=(
                    AnimatedFormat(args.animated_format)
                    if args.animated_format
                    else None
                ),
                crop_mode=GifCropMode(args.crop_mode) if args.crop_mode else None,
                aspect_ratio=args.aspect_ratio,
                crop_padding=args.crop_padding,
                burn_subtitle=bool(args.burn_subtitle),
                subtitle_text=args.subtitle_text,
                subtitle_stream_index=args.subtitle_track,
                subtitle_font_path=args.subtitle_font,
                update_record=bool(args.update_record),
            )
            print(
                f"秒级重编动图完成: asset #{args.asset_id} -> {exported.path} "
                f"({exported.width}x{exported.height} @ {exported.fps:.1f}fps, "
                f"{exported.file_size_bytes / 1024:.1f} KB)"
            )
            return 0

        if cmd == "delete":
            changed = store.soft_delete_assets(args.asset_ids)
            print(f"已软删除 {changed} 条素材记录（原磁盘文件保留，可随时 restore 恢复）。")
            return 0

        if cmd == "restore":
            changed = store.restore_assets(args.asset_ids)
            print(f"已恢复 {changed} 条素材记录。")
            return 0

        if cmd == "export":
            paths = store.export_assets(args.asset_ids, args.output_dir)
            print(f"已复制导出 {len(paths)} 个精选素材 -> {args.output_dir}")
            return 0

        if cmd == "characters":
            chars = store.list_characters()
            if not chars:
                print("素材库中暂无已归类的角色记录。")
                return 0
            print(f"素材库角色列表（共 {len(chars)} 位）：")
            for ch in chars:
                print(f"  - {ch.character_id:<12} | 名称: {ch.display_name} | 有效素材: {ch.asset_count}")
            return 0

        if cmd == "rename-character":
            rec = store.rename_character(args.character_id, args.new_name)
            print(f"角色已重命名: {rec.character_id} -> {rec.display_name}（关联素材 {rec.asset_count} 条）")
            return 0

        if cmd == "merge-characters":
            migrated = store.merge_characters(
                args.source_character_id, args.target_character_id
            )
            print(
                f"已将角色 {args.source_character_id} 合并入 {args.target_character_id}（迁移素材 {migrated} 条）"
            )
            return 0

        if cmd == "cluster-characters":
            manager = ModelManager(models_dir=args.models_dir)
            extractor = CcipOnnxExtractor.from_model_manager(
                manager,
                device_preference=DevicePreference(args.device),
            )
            report = cluster_library_characters(
                store,
                extractor,
                threshold=args.threshold,
                min_cluster_size=args.min_cluster_size,
                video_name_contains=args.video,
                only_unassigned=bool(args.only_unassigned),
            )
            if args.json:
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(
                    f"角色聚类完成（阈值={report.threshold:.4f}，评估人物 {report.evaluated_assets} 条，"
                    f"跳过非人物 {report.skipped_non_human} 条，聚出 {len(report.clusters)} 位角色）："
                )
                for cl in report.clusters:
                    samples = ", ".join(p.name for p in cl.sample_files)
                    print(
                        f"  - {cl.character_id} [{cl.display_name}] ({len(cl.asset_ids)} 条素材) | 代表样本: {samples}"
                    )
                if report.clusters:
                    first_id = report.clusters[0].character_id
                    print(
                        f"\n下一步：查看代表图后可用 "
                        f"`anime-meme library rename-character {first_id} \"角色名\" --db {store.db_path}` 改名，"
                        f"再按 `--character \"角色名\"` 检索！"
                    )
            return 0

        if cmd == "match-character":
            manager = ModelManager(models_dir=args.models_dir)
            extractor = CcipOnnxExtractor.from_model_manager(
                manager,
                device_preference=DevicePreference(args.device),
            )
            match_rep = match_library_character_by_reference(
                store,
                extractor,
                args.reference_image,
                args.character_name,
                threshold=args.threshold,
                video_name_contains=args.video,
            )
            if args.json:
                print(json.dumps(match_rep.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(
                    f"参考图定向认人完成：{match_rep.display_name} ({match_rep.character_id}) "
                    f"共命中 {len(match_rep.matched_asset_ids)} / {match_rep.evaluated_assets} 条人物素材"
                )
                for sample in match_rep.sample_files:
                    print(f"  - {sample}")
            return 0

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主入口函数，返回进程退出码（0 表示成功，非 0 表示失败）。"""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "env":
            return _handle_env(args)
        if args.command == "models":
            return _handle_models(args)
        if args.command == "extract":
            return _handle_extract(args)
        if args.command == "extract-gif":
            return _handle_extract_gif(args)
        if args.command == "subtitles":
            return _handle_subtitles(args)
        if args.command == "library":
            return _handle_library(args)
        parser.error(f"未知子命令: {args.command}")
        return 2
    except AnimeMemeError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
