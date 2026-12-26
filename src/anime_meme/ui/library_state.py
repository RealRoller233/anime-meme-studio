"""可视化素材库工作台的纯 Python 状态校验、查询映射与后台服务封装（严禁导入 PySide6）。

封装素材库多维检索、卡片/详情格式化、单图与动图秒级重裁、CCIP 全库角色聚类与参考图认人，
便于在三端无头 CI 中独立进行完整单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from anime_meme.core.anime_ai import CcipOnnxExtractor, ModelManager
from anime_meme.core.config import (
    AnimatedFormat,
    DevicePreference,
    GifCropMode,
    ImageFormat,
)
from anime_meme.core.cropping import CropTargetStrategy
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.progress import ProgressCallback
from anime_meme.services import (
    CharacterClusteringReport,
    ReferenceMatchReport,
    cluster_library_characters,
    match_library_character_by_reference,
    reprocess_gif_asset,
    reprocess_image_asset,
)
from anime_meme.storage import (
    AssetKind,
    AssetQuery,
    AssetRecord,
    CharacterRecord,
    LibraryStats,
    LibraryStore,
)


@dataclass(frozen=True)
class LibraryFilterState:
    """素材库工作台顶部多维筛选栏状态。"""

    kind: AssetKind | None = None
    video_name_contains: str = ""
    subject: str = ""
    emotion: str = ""
    min_expression: float | None = None
    max_expression: float | None = None
    subtitle_contains: str = ""
    character_query: str = ""
    include_deleted: bool = False
    limit: int = 200
    offset: int = 0

    def to_asset_query(self) -> AssetQuery:
        """校验筛选区间并构造标准 ``AssetQuery``。"""
        if (
            self.min_expression is not None
            and self.max_expression is not None
            and self.min_expression > self.max_expression
        ):
            raise ConfigError(
                f"表情夸张度下限 ({self.min_expression:.2f}) 不能大于上限 ({self.max_expression:.2f})。"
            )
        return AssetQuery(
            kind=self.kind,
            video_name_contains=self.video_name_contains.strip() or None,
            subject=self.subject.strip().lower() or None,
            emotion=self.emotion.strip().lower() or None,
            min_expression_intensity=self.min_expression,
            max_expression_intensity=self.max_expression,
            subtitle_contains=self.subtitle_contains.strip() or None,
            character_query=self.character_query.strip() or None,
            include_deleted=self.include_deleted,
            limit=max(1, int(self.limit)),
            offset=max(0, int(self.offset)),
        )


@dataclass(frozen=True)
class LibrarySnapshot:
    """一次查询返回给界面的完整素材库快照。"""

    db_path: Path
    stats: LibraryStats
    assets: tuple[AssetRecord, ...]
    characters: tuple[CharacterRecord, ...]
    character_sample_files: dict[str, Path]
    character_preview_assets: dict[str, AssetRecord] = field(default_factory=dict)


@dataclass(frozen=True)
class ReprocessAssetSpec:
    """素材库右侧「秒级重裁 / 重编」面板参数规格。"""

    db_path: str
    asset_id: int
    output_path: str = ""
    update_record: bool = False
    # 静图参数
    crop_subject: bool = True
    aspect_ratio: str = ""
    crop_padding: float = 0.35
    target_strategy: CropTargetStrategy = CropTargetStrategy.PRIMARY
    target_index: int = 1
    image_format: ImageFormat | None = None
    # 动图参数
    gif_crop_mode: GifCropMode = GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO
    gif_fps: int | None = None
    gif_max_width: int = 640
    gif_max_height: int = 640
    gif_max_size_mb: float | None = None
    animated_format: AnimatedFormat | None = None
    # 共用字幕烧录参数
    burn_subtitle: bool = False
    subtitle_text: str | None = None

    def validate(self) -> None:
        """校验秒级重裁输入参数合法性。"""
        if not self.db_path.strip():
            raise ConfigError("请先指定 SQLite 素材库路径。")
        if self.asset_id < 1:
            raise ConfigError("请先在素材网格中选中一条素材。")
        if not (0.0 <= self.crop_padding <= 2.0):
            raise ConfigError("留白比例必须在 0.0 ~ 2.0 之间。")
        if self.gif_fps is not None and not (1 <= self.gif_fps <= 60):
            raise ConfigError("动图 FPS 必须在 1 ~ 60 之间。")
        if self.gif_max_size_mb is not None and self.gif_max_size_mb <= 0.0:
            raise ConfigError("动图体积上限必须大于 0，或留空表示不限制。")


@dataclass(frozen=True)
class ReprocessResult:
    """秒级重裁 / 重编完成后的精简结果对象。"""

    asset_id: int
    kind: AssetKind
    output_path: Path
    width: int
    height: int
    file_size_bytes: int
    detail_text: str


def _pick_character_samples_and_previews(
    store: LibraryStore,
    characters: list[CharacterRecord],
) -> tuple[dict[str, Path], dict[str, AssetRecord]]:
    """为每位角色挑选代表头像路径与合并预览素材（合并预览优先该聚类第一个 GIF，无 GIF 则回退首张静图）。"""
    samples: dict[str, Path] = {}
    previews: dict[str, AssetRecord] = {}
    for ch in characters:
        rows = store.query_assets(
            AssetQuery(character_query=ch.character_id, include_deleted=False, limit=50)
        )
        existing = [r for r in rows if r.file_path.exists()]
        if not existing:
            continue
        best_avatar = max(
            existing,
            key=lambda a: (
                1 if a.kind is AssetKind.IMAGE else 0,
                1 if a.has_front_face else 0,
                a.front_face_score,
                a.width * a.height,
            ),
        )
        samples[ch.character_id] = best_avatar.file_path

        first_gif = next((r for r in existing if r.kind is AssetKind.GIF), None)
        previews[ch.character_id] = first_gif if first_gif is not None else existing[0]
    return (samples, previews)


def load_library_snapshot(
    db_path: str | Path,
    filter_state: LibraryFilterState | None = None,
) -> LibrarySnapshot:
    """打开 SQLite 素材库并一次性拉取统计、筛选素材列表与角色清单。"""
    resolved_db = Path(db_path)
    query = (filter_state or LibraryFilterState()).to_asset_query()
    with LibraryStore(resolved_db) as store:
        stats = store.get_stats()
        assets = store.query_assets(query)
        characters = store.list_characters()
        samples, previews = _pick_character_samples_and_previews(store, characters)
    return LibrarySnapshot(
        db_path=resolved_db,
        stats=stats,
        assets=tuple(assets),
        characters=tuple(characters),
        character_sample_files=samples,
        character_preview_assets=previews,
    )


def _human_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"


def format_asset_card_caption(asset: AssetRecord) -> str:
    """格式化缩略图网格单张卡片的紧凑两行标题。"""
    kind_tag = "动图" if asset.kind is AssetKind.GIF else "静图"
    del_tag = " [回收站]" if asset.is_deleted else ""
    who = asset.character_name or asset.primary_subject or "未分类"
    line1 = f"#{asset.asset_id} [{kind_tag}] {who}{del_tag}"

    parts: list[str] = []
    if asset.primary_emotion:
        if asset.expression_intensity is not None:
            parts.append(f"{asset.primary_emotion} {asset.expression_intensity:.2f}")
        else:
            parts.append(asset.primary_emotion)
    if asset.kind is AssetKind.GIF and asset.duration_sec is not None:
        parts.append(f"{asset.duration_sec:.1f}s")
    elif asset.subtitle_text:
        short_sub = asset.subtitle_text.strip()
        parts.append(short_sub[:10] + ("…" if len(short_sub) > 10 else ""))
    line2 = " | ".join(parts) if parts else f"{asset.width}x{asset.height}"
    return f"{line1}\n{line2}"


def format_asset_detail_text(asset: AssetRecord) -> str:
    """格式化右侧详情面板的可读多行元数据摘要。"""
    kind_label = "动态表情包" if asset.kind is AssetKind.GIF else "静态表情包"
    if asset.kind is AssetKind.GIF and asset.start_sec is not None and asset.end_sec is not None:
        time_text = (
            f"{asset.start_sec:.2f}s ~ {asset.end_sec:.2f}s"
            f"（时长 {asset.duration_sec or (asset.end_sec - asset.start_sec):.2f}s，"
            f"{asset.fps or 0:.1f} fps / {asset.frame_count or 0} 帧）"
        )
    elif asset.timestamp_sec is not None:
        time_text = f"t = {asset.timestamp_sec:.2f}s（镜头 #{asset.scene_index}）"
    else:
        time_text = f"镜头 #{asset.scene_index}"

    subjects_str = ", ".join(asset.matched_subjects) if asset.matched_subjects else (asset.primary_subject or "未识别")
    char_str = (
        f"{asset.character_name} ({asset.character_id})"
        if asset.character_name and asset.character_id
        else "未归类角色"
    )
    if asset.primary_emotion is not None or asset.expression_intensity is not None:
        emo_name = asset.primary_emotion or "未知"
        inten_str = f"{asset.expression_intensity:.2f}" if asset.expression_intensity is not None else "-"
        expr_str = f"{emo_name}（夸张度 {inten_str}）"
    else:
        expr_str = "无表情评分"

    sub_str = asset.subtitle_text.strip() if asset.subtitle_text.strip() else "无"
    status_str = "已移入回收站（软删除）" if asset.is_deleted else "正常"

    lines = [
        f"素材 #{asset.asset_id}  |  {kind_label}  |  状态：{status_str}",
        f"文件：{asset.file_name}（{asset.width}x{asset.height}，{asset.format.upper()}，{_human_file_size(asset.file_size_bytes)}）",
        f"来源：{asset.source_video_path.name}  @  {time_text}",
        f"主体：{subjects_str}   |   角色：{char_str}",
        f"表情：{expr_str}",
        f"台词：{sub_str}",
    ]
    return "\n".join(lines)


def _derive_reprocess_output_path(asset: AssetRecord, spec: ReprocessAssetSpec) -> Path:
    """当用户未手动填写导出路径时，在原素材同目录自动生成不覆盖原图的新文件名。"""
    if spec.output_path.strip():
        return Path(spec.output_path.strip())

    if asset.kind is AssetKind.IMAGE:
        fmt = spec.image_format.value if spec.image_format is not None else (asset.file_path.suffix.lstrip(".") or "png")
        ext = "jpg" if fmt == "jpeg" else fmt
    else:
        fmt = spec.animated_format.value if spec.animated_format is not None else (asset.file_path.suffix.lstrip(".") or "gif")
        ext = fmt

    parent = asset.file_path.parent
    stem = asset.file_path.stem
    candidate = parent / f"{stem}_recrop.{ext}"
    idx = 2
    while candidate.exists():
        candidate = parent / f"{stem}_recrop{idx}.{ext}"
        idx += 1
    return candidate


def execute_reprocess_asset(spec: ReprocessAssetSpec) -> ReprocessResult:
    """在后台线程执行单条素材的秒级重裁或重编。"""
    spec.validate()
    with LibraryStore(spec.db_path) as store:
        asset = store.get_asset(spec.asset_id)
        if asset is None:
            raise ConfigError(f"素材库中不存在记录 #{spec.asset_id}")
        out_path = _derive_reprocess_output_path(asset, spec)
        sub_text = spec.subtitle_text if (spec.subtitle_text is not None and spec.subtitle_text.strip()) else None

        if asset.kind is AssetKind.IMAGE:
            exported_img = reprocess_image_asset(
                store,
                asset.asset_id,
                out_path,
                crop_subject=spec.crop_subject,
                aspect_ratio=spec.aspect_ratio.strip() or None,
                crop_padding=spec.crop_padding,
                target_strategy=spec.target_strategy,
                target_index=spec.target_index,
                image_format=spec.image_format,
                burn_subtitle=spec.burn_subtitle,
                subtitle_text=sub_text,
                update_record=spec.update_record,
            )
            detail = (
                f"秒级重裁静图完成：{exported_img.path.name} "
                f"({exported_img.width}x{exported_img.height}，{_human_file_size(exported_img.file_size_bytes)})"
            )
            return ReprocessResult(
                asset_id=asset.asset_id,
                kind=AssetKind.IMAGE,
                output_path=exported_img.path,
                width=exported_img.width,
                height=exported_img.height,
                file_size_bytes=exported_img.file_size_bytes,
                detail_text=detail,
            )

        exported_gif = reprocess_gif_asset(
            store,
            asset.asset_id,
            out_path,
            fps=spec.gif_fps,
            max_width=spec.gif_max_width,
            max_height=spec.gif_max_height,
            max_size_mb=spec.gif_max_size_mb,
            animated_format=spec.animated_format,
            crop_mode=spec.gif_crop_mode,
            aspect_ratio=spec.aspect_ratio.strip() or None,
            crop_padding=spec.crop_padding,
            burn_subtitle=spec.burn_subtitle,
            subtitle_text=sub_text,
            update_record=spec.update_record,
        )
        detail = (
            f"秒级重编动图完成：{exported_gif.path.name} "
            f"({exported_gif.width}x{exported_gif.height} @ {exported_gif.fps:.1f}fps，"
            f"{_human_file_size(exported_gif.file_size_bytes)})"
        )
        return ReprocessResult(
            asset_id=asset.asset_id,
            kind=AssetKind.GIF,
            output_path=exported_gif.path,
            width=exported_gif.width,
            height=exported_gif.height,
            file_size_bytes=exported_gif.file_size_bytes,
            detail_text=detail,
        )


def run_library_character_clustering(
    db_path: str | Path,
    *,
    models_dir: str | Path = "models",
    device_preference: DevicePreference = DevicePreference.AUTO,
    threshold: float | None = None,
    min_cluster_size: int = 2,
    only_unassigned: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> CharacterClusteringReport:
    """在后台线程加载本地 CCIP 模型并对全库人物素材执行自动聚类。"""
    manager = ModelManager(models_dir=models_dir)
    extractor = CcipOnnxExtractor.from_model_manager(
        manager,
        device_preference=device_preference,
    )
    with LibraryStore(db_path) as store:
        return cluster_library_characters(
            store,
            extractor,
            threshold=threshold,
            min_cluster_size=min_cluster_size,
            only_unassigned=only_unassigned,
            progress_callback=progress_callback,
        )


def run_library_reference_match(
    db_path: str | Path,
    reference_image_path: str | Path,
    character_name: str,
    *,
    models_dir: str | Path = "models",
    device_preference: DevicePreference = DevicePreference.AUTO,
    threshold: float | None = None,
    replace_existing: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> ReferenceMatchReport:
    """在后台线程加载本地 CCIP 模型并按单张参考图一键定向认人。"""
    manager = ModelManager(models_dir=models_dir)
    extractor = CcipOnnxExtractor.from_model_manager(
        manager,
        device_preference=device_preference,
    )
    with LibraryStore(db_path) as store:
        return match_library_character_by_reference(
            store,
            extractor,
            reference_image_path,
            character_name,
            threshold=threshold,
            replace_existing=replace_existing,
            progress_callback=progress_callback,
        )
