"""基于 CCIP 特征向量的素材库跨镜头角色聚类与参考图认人服务。

提供两种面向日常使用的按人物归类能力：
1. ``cluster_library_characters``：全自动无监督聚类，把 SQLite 库内所有人物静态图
   与动图归类为 ``char_001（角色 1）``、``char_002（角色 2）``……并返回代表样本路径，
   用户改名一次即可按人物名称检索全集；
2. ``match_library_character_by_reference``：参考图定向认人，给定 1 张某角色的单人图
   与名字（如“东云名乃”），自动把库内所有同角色素材一键归到该角色名下。

严格遵守架构约束：仅对人物（``human``）运行角色特征提取，自动跳过纯动物与纯风景。
严禁导入 PySide6。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from anime_meme.core.anime_ai.ccip import (
    CharacterFeatureExtractorProtocol,
    cluster_character_embeddings,
)
from anime_meme.core.cropping import (
    CropTargetStrategy,
    StaticCropConfig,
    apply_crop,
    plan_static_crops,
)
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.progress import ProgressCallback, ProgressTracker
from anime_meme.core.subject import BoundingBox, SubjectDetection
from anime_meme.storage.database import LibraryStore
from anime_meme.storage.models import AssetKind, AssetQuery, AssetRecord

logger = get_logger(__name__)

_HUMAN_DET_KINDS: frozenset[str] = frozenset({"face", "head", "person"})


@dataclass(frozen=True)
class CharacterClusterSummary:
    """单个自动聚类角色簇的汇总信息与代表样本图路径。"""

    character_id: str
    display_name: str
    asset_ids: tuple[int, ...]
    sample_files: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "character_id": self.character_id,
            "display_name": self.display_name,
            "asset_count": len(self.asset_ids),
            "asset_ids": list(self.asset_ids),
            "sample_files": [str(p) for p in self.sample_files],
        }


@dataclass(frozen=True)
class CharacterClusteringReport:
    """全库角色无监督聚类完成后的汇总报告。"""

    threshold: float
    min_cluster_size: int
    evaluated_assets: int
    skipped_non_human: int
    skipped_missing_files: int
    unassigned_assets: int
    clusters: tuple[CharacterClusterSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "threshold": round(self.threshold, 4),
            "min_cluster_size": self.min_cluster_size,
            "evaluated_assets": self.evaluated_assets,
            "skipped_non_human": self.skipped_non_human,
            "skipped_missing_files": self.skipped_missing_files,
            "unassigned_assets": self.unassigned_assets,
            "cluster_count": len(self.clusters),
            "clusters": [c.to_dict() for c in self.clusters],
        }


@dataclass(frozen=True)
class ReferenceMatchReport:
    """基于单张参考图在素材库中定向认人的结果报告。"""

    character_id: str
    display_name: str
    reference_image: Path
    threshold: float
    evaluated_assets: int
    matched_asset_ids: tuple[int, ...]
    matched_distances: tuple[tuple[int, float], ...]
    sample_files: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好字典。"""
        return {
            "character_id": self.character_id,
            "display_name": self.display_name,
            "reference_image": str(self.reference_image),
            "threshold": round(self.threshold, 4),
            "evaluated_assets": self.evaluated_assets,
            "matched_count": len(self.matched_asset_ids),
            "matched_asset_ids": list(self.matched_asset_ids),
            "matched_distances": [
                [aid, round(dist, 4)] for aid, dist in self.matched_distances
            ],
            "sample_files": [str(p) for p in self.sample_files],
        }


def _is_human_cluster_candidate(asset: AssetRecord) -> bool:
    """仅允许含人物主体的素材参与角色特征聚类，严格跳过纯动物与纯风景。"""
    if asset.primary_subject in ("animal", "scenery"):
        return False
    if asset.primary_subject == "human":
        return True
    if "human" in asset.matched_subjects:
        return True
    if asset.has_front_face:
        return True
    return any(
        str(det.get("kind") or "").lower() in _HUMAN_DET_KINDS
        for det in asset.detections
    )


def _load_rgb_image_file(path: Path, *, is_animated: bool = False) -> np.ndarray | None:
    """读取本地静态图或动图代表帧（动图取中间帧）为 RGB uint8 数组。"""
    if not path.exists() or not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            if is_animated:
                n_frames = int(getattr(img, "n_frames", 1))
                if n_frames > 1:
                    img.seek(n_frames // 2)
            rgb = img.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except (OSError, UnidentifiedImageError) as exc:
        logger.warning("读取素材图像失败 (%s): %s", path, exc)
        return None


def _reconstruct_human_detections(asset: AssetRecord) -> list[SubjectDetection]:
    """从素材记录恢复人物相关的检测框（用于对未裁剪全画面切出单人特征区）。"""
    dets: list[SubjectDetection] = []
    for item in asset.detections:
        kind = str(item.get("kind") or "").lower()
        if kind not in _HUMAN_DET_KINDS:
            continue
        bbox_raw = item.get("bbox")
        if not isinstance(bbox_raw, dict):
            continue
        try:
            dets.append(
                SubjectDetection(
                    kind=kind,
                    confidence=float(item.get("confidence") or 0.9),
                    bbox=BoundingBox(
                        x1=float(bbox_raw["x1"]),
                        y1=float(bbox_raw["y1"]),
                        x2=float(bbox_raw["x2"]),
                        y2=float(bbox_raw["y2"]),
                    ),
                )
            )
        except (KeyError, TypeError, ValueError, ConfigError):
            continue
    return dets


def _load_asset_character_patch(asset: AssetRecord) -> np.ndarray | None:
    """加载单条素材的 CCIP 单人特征裁剪图。

    - 若素材在导出时已做过主体裁剪（``crop_info`` 非空），直接复用该裁图；
    - 若导出的是未裁剪原画全图且库内有人物检测框，则以主角头部为中心带 0.65 留白
      裁出单人特征区（保留发型、发色、眼睛与衣领特征，大幅提升 CCIP 准确率）。
    """
    rgb = _load_rgb_image_file(
        asset.file_path, is_animated=(asset.kind is AssetKind.GIF)
    )
    if rgb is None:
        return None

    if asset.kind is AssetKind.IMAGE and asset.crop_info is None:
        human_dets = _reconstruct_human_detections(asset)
        if human_dets:
            h, w = rgb.shape[:2]
            cfg = StaticCropConfig(
                aspect_ratio="1:1",
                padding_ratio=0.65,
                target_strategy=CropTargetStrategy.PRIMARY,
            )
            regions = plan_static_crops(w, h, human_dets, config=cfg)
            if regions:
                return apply_crop(rgb, regions[0])
    return rgb


def _next_character_seq(store: LibraryStore) -> int:
    """计算下一个不冲突的 ``char_XXX`` 编号起始值。"""
    max_num = 0
    for ch in store.list_characters():
        m = re.match(r"^char_(\d+)$", ch.character_id)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def _extract_embeddings_batched(
    extractor: CharacterFeatureExtractorProtocol,
    patches: list[np.ndarray],
    *,
    batch_size: int = 8,
    tracker: ProgressTracker | None = None,
    stage: str = "ccip_extract",
) -> list[np.ndarray]:
    """按微批提取 CCIP 角色特征向量并实时回报进度，兼容仅实现单图接口的 Mock 提取器。"""
    if not patches:
        return []
    batch_fn = getattr(extractor, "extract_embeddings_batch", None)
    total = len(patches)
    step = max(1, int(batch_size))
    out: list[np.ndarray] = []

    for start in range(0, total, step):
        chunk = patches[start : start + step]
        if callable(batch_fn):
            out.extend(batch_fn(chunk, batch_size=step))
        else:
            out.extend(extractor.extract_embedding(p) for p in chunk)
        if tracker is not None:
            tracker.update(
                stage,
                min(total, start + len(chunk)),
                total,
                message=f"已提取 {min(total, start + len(chunk))}/{total} 张人物特征",
            )
    return out


def cluster_library_characters(
    store: LibraryStore,
    extractor: CharacterFeatureExtractorProtocol,
    *,
    threshold: float | None = None,
    min_cluster_size: int = 2,
    video_name_contains: str | None = None,
    only_unassigned: bool = False,
    batch_size: int = 8,
    progress_callback: ProgressCallback | None = None,
) -> CharacterClusteringReport:
    """对 SQLite 素材库内的人物素材执行 CCIP 无监督角色聚类并写入 ``characters`` 表。"""
    tracker = ProgressTracker(
        progress_callback,
        stage_weights=(
            ("load_patches", "加载人物裁剪图", 0.20),
            ("ccip_extract", "CCIP 微批特征提取", 0.65),
            ("clustering", "凝聚层次聚类与入库", 0.15),
        ),
    )
    tracker.update("load_patches", 0, 1, message="正在检索人物素材...", force=True)
    eff_threshold = (
        float(threshold) if threshold is not None else float(extractor.default_threshold)
    )
    all_assets = store.query_assets(
        AssetQuery(
            video_name_contains=video_name_contains,
            include_deleted=False,
            limit=10000,
        )
    )

    skipped_non_human = 0
    skipped_missing = 0
    candidates: list[AssetRecord] = []
    patches: list[np.ndarray] = []
    total_rows = len(all_assets)

    for idx_a, asset in enumerate(all_assets, start=1):
        if only_unassigned and asset.character_id is not None:
            continue
        if not _is_human_cluster_candidate(asset):
            skipped_non_human += 1
            continue
        patch = _load_asset_character_patch(asset)
        if patch is None:
            skipped_missing += 1
            continue
        candidates.append(asset)
        patches.append(patch)
        tracker.update("load_patches", idx_a, max(1, total_rows), message=f"已准备 {len(patches)} 张人物图")

    if not candidates:
        tracker.finish("没有可聚类的人物素材")
        return CharacterClusteringReport(
            threshold=eff_threshold,
            min_cluster_size=min_cluster_size,
            evaluated_assets=0,
            skipped_non_human=skipped_non_human,
            skipped_missing_files=skipped_missing,
            unassigned_assets=0,
            clusters=(),
        )

    embeddings_list = _extract_embeddings_batched(
        extractor,
        patches,
        batch_size=batch_size,
        tracker=tracker,
        stage="ccip_extract",
    )

    tracker.update("clustering", 0, 2, message="正在计算角色距离矩阵与凝聚聚类...", force=True)
    emb_matrix = np.stack(embeddings_list, axis=0).astype(np.float32)
    dist_matrix = extractor.compute_distance_matrix(emb_matrix)
    raw_clusters = cluster_character_embeddings(
        dist_matrix,
        threshold=eff_threshold,
        min_cluster_size=min_cluster_size,
    )
    tracker.update("clustering", 1, 2, message=f"聚出 {len(raw_clusters)} 位角色，正在写入数据库...", force=True)

    seq = _next_character_seq(store) if only_unassigned else 1
    assigned_count = 0
    summaries: list[CharacterClusterSummary] = []

    for cluster_indices in raw_clusters:
        cid = f"char_{seq:03d}"
        display_name = f"角色 {seq}"
        seq += 1

        store.upsert_character(cid, display_name)
        member_assets = [candidates[idx] for idx in cluster_indices]
        for asset in member_assets:
            store.assign_asset_character(asset.asset_id, cid)
            assigned_count += 1

        # 优先挑选正脸清晰度最高的 3 张作为该角色的代表预览样本
        sorted_samples = sorted(
            member_assets,
            key=lambda a: (1 if a.has_front_face else 0, a.front_face_score, a.width * a.height),
            reverse=True,
        )
        summaries.append(
            CharacterClusterSummary(
                character_id=cid,
                display_name=display_name,
                asset_ids=tuple(a.asset_id for a in member_assets),
                sample_files=tuple(a.file_path for a in sorted_samples[:3]),
            )
        )

    unassigned = max(0, len(candidates) - assigned_count)
    logger.info(
        "角色聚类完成: 评估人物素材 %d 条（跳过非人物 %d 条），聚出 %d 位角色，未归类孤立帧 %d 条",
        len(candidates),
        skipped_non_human,
        len(summaries),
        unassigned,
    )
    tracker.finish(f"角色聚类完成，识别 {len(summaries)} 位角色")
    return CharacterClusteringReport(
        threshold=eff_threshold,
        min_cluster_size=min_cluster_size,
        evaluated_assets=len(candidates),
        skipped_non_human=skipped_non_human,
        skipped_missing_files=skipped_missing,
        unassigned_assets=unassigned,
        clusters=tuple(summaries),
    )


def match_library_character_by_reference(
    store: LibraryStore,
    extractor: CharacterFeatureExtractorProtocol,
    reference_image_path: str | Path,
    character_name: str,
    *,
    character_id: str | None = None,
    threshold: float | None = None,
    video_name_contains: str | None = None,
    replace_existing: bool = False,
    batch_size: int = 8,
    progress_callback: ProgressCallback | None = None,
) -> ReferenceMatchReport:
    """给定 1 张角色参考图与角色名字，用 CCIP 将素材库内所有同角色素材一键归类命名。"""
    tracker = ProgressTracker(
        progress_callback,
        stage_weights=(
            ("load_patches", "加载参考图与素材", 0.20),
            ("ccip_extract", "CCIP 微批特征比对", 0.65),
            ("assign", "归类写入素材库", 0.15),
        ),
    )
    tracker.update("load_patches", 0, 1, message="正在读取参考图与人物素材...", force=True)
    ref_path = Path(reference_image_path)
    clean_name = character_name.strip()
    if not clean_name:
        raise ConfigError("角色名称 character_name 不能为空")
    if not ref_path.exists() or not ref_path.is_file():
        raise ConfigError(f"角色参考图文件不存在: {ref_path}")

    ref_rgb = _load_rgb_image_file(ref_path, is_animated=False)
    if ref_rgb is None:
        raise ConfigError(f"无法读取角色参考图文件: {ref_path}")

    eff_threshold = (
        float(threshold) if threshold is not None else float(extractor.default_threshold)
    )

    all_assets = store.query_assets(
        AssetQuery(
            video_name_contains=video_name_contains,
            include_deleted=False,
            limit=10000,
        )
    )

    candidates: list[AssetRecord] = []
    patches: list[np.ndarray] = [ref_rgb]
    total_rows = len(all_assets)
    for idx_a, asset in enumerate(all_assets, start=1):
        if not _is_human_cluster_candidate(asset):
            continue
        patch = _load_asset_character_patch(asset)
        if patch is None:
            continue
        candidates.append(asset)
        patches.append(patch)
        tracker.update("load_patches", idx_a, max(1, total_rows), message=f"已准备 {len(candidates)} 张人物图")

    # 复用已有同名角色或显式指定 character_id，否则自动分配新编号
    resolved_cid = character_id.strip() if character_id else None
    if resolved_cid is None:
        for ch in store.list_characters():
            if ch.display_name == clean_name:
                resolved_cid = ch.character_id
                break
    if resolved_cid is None:
        resolved_cid = f"char_{_next_character_seq(store):03d}"

    store.upsert_character(resolved_cid, clean_name)

    if replace_existing:
        old_members = store.query_assets(
            AssetQuery(
                character_query=resolved_cid,
                video_name_contains=video_name_contains,
                include_deleted=True,
                limit=10000,
            )
        )
        if old_members:
            store.unassign_assets_character([a.asset_id for a in old_members])

    if not candidates:
        tracker.finish("没有可比对的人物素材")
        return ReferenceMatchReport(
            character_id=resolved_cid,
            display_name=clean_name,
            reference_image=ref_path,
            threshold=eff_threshold,
            evaluated_assets=0,
            matched_asset_ids=(),
            matched_distances=(),
            sample_files=(),
        )

    emb_rows = _extract_embeddings_batched(
        extractor,
        patches,
        batch_size=batch_size,
        tracker=tracker,
        stage="ccip_extract",
    )
    tracker.update("assign", 0, 1, message="正在计算角色距离并归类...", force=True)

    all_embs = np.stack(emb_rows, axis=0).astype(np.float32)
    dist_matrix = extractor.compute_distance_matrix(all_embs)
    ref_dists = dist_matrix[0, 1:]

    matched_pairs: list[tuple[AssetRecord, float]] = []
    for asset, dist_val in zip(candidates, ref_dists):
        d = float(dist_val)
        if d <= eff_threshold:
            matched_pairs.append((asset, d))

    matched_pairs.sort(key=lambda pair: pair[1])
    for asset, _ in matched_pairs:
        store.assign_asset_character(asset.asset_id, resolved_cid)

    logger.info(
        "参考图认人完成 (%s -> %s[%s]): 评估 %d 条，命中 %d 条（阈值 <= %.4f）",
        ref_path.name,
        clean_name,
        resolved_cid,
        len(candidates),
        len(matched_pairs),
        eff_threshold,
    )
    tracker.finish(f"参考图认人完成，命中 {len(matched_pairs)} 条素材")
    return ReferenceMatchReport(
        character_id=resolved_cid,
        display_name=clean_name,
        reference_image=ref_path,
        threshold=eff_threshold,
        evaluated_assets=len(candidates),
        matched_asset_ids=tuple(a.asset_id for a, _ in matched_pairs),
        matched_distances=tuple((a.asset_id, d) for a, d in matched_pairs),
        sample_files=tuple(a.file_path for a, _ in matched_pairs[:5]),
    )
