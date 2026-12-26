"""GUI 表单状态校验、配置映射与任务执行器（纯 Python，不导入 PySide6）。

将图形界面中的各项用户输入（视频路径、主体多选、表情夸张度滑杆、字幕模式/内嵌轨/烧录、
静图智能裁剪参数、GIF 三层动态裁剪参数与自动入库路径）安全映射为 ``AppConfig`` 并驱动
``run_mvp_pipeline`` / ``run_gif_pipeline``，便于在无头三端 CI 中独立单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from anime_meme.core.anime_ai import ModelManager
from anime_meme.core.config import (
    AnalysisPreset,
    AnimatedFormat,
    AppConfig,
    DevicePreference,
    ExpressionPreset,
    GifCropMode,
    ImageFormat,
    MediaExportProfile,
    SelectionProfile,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.cropping import CropTargetStrategy, StaticCropConfig
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.pipeline import (
    GifPipelineReport,
    MvpPipelineReport,
    run_gif_pipeline,
    run_mvp_pipeline,
)
from anime_meme.core.progress import ProgressCallback, TaskControl
from anime_meme.core.scoring import EmotionCategory, parse_emotion_categories
from anime_meme.core.subject import OnnxSubjectAnalyzer
from anime_meme.core.subtitle import EmbeddedSubtitleStreamInfo
from anime_meme.storage import LibraryStore


class ExtractMode(str, Enum):
    """工作台提取模式：静态表情包 或 动图 GIF。"""

    STATIC_IMAGE = "image"
    ANIMATED_GIF = "gif"


@dataclass(frozen=True)
class ExtractTaskSummary:
    """后台提取任务完成后的简洁 UI 汇报摘要。"""

    mode: ExtractMode
    source_video: Path
    output_dir: Path
    exported_count: int
    imported_db_count: int
    db_path: Path | None
    subtitle_summary: str | None
    manifest_path: Path | None
    detail_text: str


@dataclass(frozen=True)
class ExtractTaskSpec:
    """GUI「视频提取工作台」表单的完整任务规格对象。"""

    mode: ExtractMode
    video_path: str
    output_dir: str
    use_ai: bool = True
    subjects: tuple[SubjectCategory, ...] = (SubjectCategory.HUMAN,)
    expression_preset: ExpressionPreset = ExpressionPreset.MEDIUM
    expression_preference: float = 0.50
    emotions_text: str = ""
    subtitle_mode: SubtitleMode = SubtitleMode.SPECIAL_PRIORITY
    subtitle_strict: bool = False
    subtitle_max_occlusion: float = 0.25
    external_subtitle_path: str = ""
    embedded_subtitle_track: int | None = None
    detect_hard_subtitle: bool = False
    burn_subtitle: bool = False
    subtitle_font_path: str = ""
    start_sec: float | None = None
    end_sec: float | None = None
    analysis_preset: AnalysisPreset = AnalysisPreset.BALANCED
    device_preference: DevicePreference = DevicePreference.AUTO
    models_dir: str = "models"
    max_exports: int | None = None
    # 静态图专属参数
    image_format: ImageFormat = ImageFormat.PNG
    crop_subject: bool = True
    aspect_ratio: str = ""
    crop_padding: float = 0.35
    crop_strategy: CropTargetStrategy = CropTargetStrategy.PRIMARY
    crop_target_index: int = 1
    # 动图 GIF 专属参数
    animated_format: AnimatedFormat = AnimatedFormat.GIF
    gif_crop_mode: GifCropMode = GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO
    gif_fps: int = 15
    gif_max_duration_sec: float = 4.0
    gif_max_width: int = 640
    gif_max_height: int = 640
    gif_max_size_mb: float | None = None
    single_clip: bool = False
    # 可选自动入库 SQLite
    auto_save_db: bool = True
    db_path: str = "library.db"

    def validate(self) -> None:
        """校验表单字段合法性，不合法时抛出带清晰中文提示的 ``ConfigError``。"""
        vpath = Path(self.video_path.strip()) if self.video_path else Path("")
        if not self.video_path.strip() or not vpath.exists() or not vpath.is_file():
            raise ConfigError("请先选择一个存在的本地视频文件（如 .mkv / .mp4）。")
        if not self.output_dir.strip():
            raise ConfigError("请指定导出输出目录。")
        if not self.subjects:
            if self.mode is ExtractMode.ANIMATED_GIF:
                raise ConfigError("请至少勾选一个动态表情包主体类别（人物 / 动物 / 全部）。")
            raise ConfigError("请至少勾选一个素材主体类别（人物 / 动物 / 风景 / 全部）。")
        if self.mode is ExtractMode.ANIMATED_GIF and SubjectCategory.SCENERY in self.subjects:
            raise ConfigError("动态表情包模式不支持「风景」主体，请选择人物和/或动物。")
        if self.max_exports is not None and self.max_exports < 1:
            raise ConfigError("最大导出数量必须为正整数，或留空表示不限制。")
        if self.external_subtitle_path.strip():
            sp = Path(self.external_subtitle_path.strip())
            if not sp.exists() or not sp.is_file():
                raise ConfigError(f"指定的外挂字幕文件不存在: {sp}")
        if self.emotions_text.strip():
            parse_emotion_categories(self.emotions_text)

    def resolved_emotions(self) -> tuple[EmotionCategory, ...] | None:
        """解析可选情绪筛选文本。"""
        if not self.emotions_text.strip():
            return None
        return parse_emotion_categories(self.emotions_text)

    def build_app_config(self) -> AppConfig:
        """将 GUI 表单规格转换为标准 ``AppConfig``（复用全部核心约束校验）。"""
        effective_subjects = self.subjects
        if self.mode is ExtractMode.ANIMATED_GIF:
            if SubjectCategory.SCENERY in effective_subjects:
                raise ConfigError("动态表情包模式不支持「风景」主体，请选择人物和/或动物。")
            if SubjectCategory.ALL in effective_subjects:
                effective_subjects = (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
        selection = SelectionProfile(
            expression_preset=self.expression_preset,
            expression_preference=self.expression_preference,
            subtitle_mode=self.subtitle_mode,
            subtitle_strict_filter=self.subtitle_strict,
            subtitle_max_occlusion=self.subtitle_max_occlusion,
            subject_categories=effective_subjects,
            analysis_preset=self.analysis_preset,
            start_sec=self.start_sec,
            end_sec=self.end_sec,
        )
        export = MediaExportProfile(
            image_format=self.image_format,
            animated_format=self.animated_format,
            gif_crop_mode=self.gif_crop_mode,
            crop_padding_ratio=self.crop_padding,
            gif_max_width=self.gif_max_width,
            gif_max_height=self.gif_max_height,
            gif_fps=self.gif_fps,
            gif_max_duration_sec=self.gif_max_duration_sec,
            gif_max_size_mb=self.gif_max_size_mb,
        )
        return AppConfig(
            selection=selection,
            export=export,
            device_preference=self.device_preference,
            output_dir=self.output_dir.strip(),
        )

    def build_static_crop_config(self) -> StaticCropConfig | None:
        """构造静态图智能裁剪配置；未开启裁剪时返回 None。"""
        ratio_text = self.aspect_ratio.strip()
        if not self.crop_subject and not ratio_text:
            return None
        return StaticCropConfig(
            aspect_ratio=ratio_text if ratio_text else None,
            padding_ratio=self.crop_padding,
            target_strategy=self.crop_strategy,
            target_index=self.crop_target_index,
        )


def format_embedded_track_label(stream: EmbeddedSubtitleStreamInfo) -> str:
    """格式化内嵌字幕轨在 GUI 下拉框中的清晰展示文案。"""
    title_or_lang = " / ".join(
        part for part in (stream.title, stream.language) if part
    ) or "未知语言"
    kind = "文本软字幕" if stream.is_text else "位图字幕-不可解析"
    default_tag = " [默认]" if stream.is_default else ""
    return f"#{stream.stream_index} {title_or_lang} ({stream.codec}, {kind}){default_tag}"


def execute_extract_task(
    spec: ExtractTaskSpec,
    *,
    progress_callback: ProgressCallback | None = None,
    task_control: TaskControl | None = None,
) -> ExtractTaskSummary:
    """在后台线程中执行完整提取任务（可选 ONNX AI + 字幕烧录 + 自动入库 SQLite）。"""
    spec.validate()
    config = spec.build_app_config()
    emotions = spec.resolved_emotions()

    subject_analyzer = None
    need_ai = spec.use_ai or (
        spec.mode is ExtractMode.STATIC_IMAGE and spec.crop_subject
    ) or (emotions is not None)
    if need_ai:
        resolved_subjects = set(config.selection.resolved_subject_categories)
        require_tagger = (
            emotions is not None
            or SubjectCategory.ANIMAL in resolved_subjects
            or SubjectCategory.SCENERY in resolved_subjects
            or True  # 表情夸张度评分默认复用 WD-Tagger（若已下载自动加载）
        )
        manager = ModelManager(models_dir=spec.models_dir)
        # 若用户仅下载了人脸/人头模型且未显式筛选动物/风景/情绪，则优雅降级不强求 tagger
        strict_tagger = (
            emotions is not None
            or SubjectCategory.ANIMAL in resolved_subjects
            or SubjectCategory.SCENERY in resolved_subjects
        )
        subject_analyzer = OnnxSubjectAnalyzer.from_model_manager(
            manager,
            device_preference=config.device_preference,
            require_tagger=strict_tagger and require_tagger,
        )

    ext_sub = spec.external_subtitle_path.strip() or None
    font_path = spec.subtitle_font_path.strip() or None
    imported_count = 0
    resolved_db: Path | None = None

    if spec.mode is ExtractMode.STATIC_IMAGE:
        report: MvpPipelineReport = run_mvp_pipeline(
            spec.video_path.strip(),
            config=config,
            output_dir=spec.output_dir.strip(),
            subject_analyzer=subject_analyzer,
            crop_config=spec.build_static_crop_config(),
            emotions=emotions,
            subtitle_path=ext_sub,
            subtitle_stream_index=spec.embedded_subtitle_track,
            detect_hard_subtitle=spec.detect_hard_subtitle,
            burn_subtitle=spec.burn_subtitle,
            subtitle_font_path=font_path,
            max_exports=spec.max_exports,
            write_manifest=True,
            progress_callback=progress_callback,
            task_control=task_control,
        )
        if spec.auto_save_db and spec.db_path.strip():
            resolved_db = Path(spec.db_path.strip())
            with LibraryStore(resolved_db) as store:
                imported_count = store.import_mvp_report(report)
        detail = (
            f"静态图提取完成：共导出 {report.exported_count} 张"
            f"（镜头 {report.scene_count} 个，初筛 {report.sampled_count} 帧，去重拦截 {report.dedup_dropped_count} 帧）"
        )
        return ExtractTaskSummary(
            mode=spec.mode,
            source_video=report.source_video,
            output_dir=report.output_dir,
            exported_count=report.exported_count,
            imported_db_count=imported_count,
            db_path=resolved_db,
            subtitle_summary=report.subtitle_summary,
            manifest_path=report.manifest_path,
            detail_text=detail,
        )

    gif_report: GifPipelineReport = run_gif_pipeline(
        spec.video_path.strip(),
        config=config,
        output_dir=spec.output_dir.strip(),
        subject_analyzer=subject_analyzer,
        emotions=emotions,
        subtitle_path=ext_sub,
        subtitle_stream_index=spec.embedded_subtitle_track,
        detect_hard_subtitle=spec.detect_hard_subtitle,
        burn_subtitle=spec.burn_subtitle,
        subtitle_font_path=font_path,
        aspect_ratio=spec.aspect_ratio.strip() or None,
        crop_padding=spec.crop_padding,
        crop_mode=config.export.gif_crop_mode,
        target_strategy=spec.crop_strategy,
        target_index=spec.crop_target_index,
        single_clip=spec.single_clip,
        max_exports=spec.max_exports,
        write_manifest=True,
        progress_callback=progress_callback,
        task_control=task_control,
    )
    if spec.auto_save_db and spec.db_path.strip():
        resolved_db = Path(spec.db_path.strip())
        with LibraryStore(resolved_db) as store:
            imported_count = store.import_gif_report(gif_report)
    detail = (
        f"动图提取完成：共导出 {gif_report.exported_count} 个"
        f"（候选片段 {gif_report.candidate_clip_count} 个，格式 {config.export.animated_format.value}）"
    )
    return ExtractTaskSummary(
        mode=spec.mode,
        source_video=gif_report.source_video,
        output_dir=gif_report.output_dir,
        exported_count=gif_report.exported_count,
        imported_db_count=imported_count,
        db_path=resolved_db,
        subtitle_summary=gif_report.subtitle_summary,
        manifest_path=gif_report.manifest_path,
        detail_text=detail,
    )
