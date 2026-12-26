"""主体类别多选路由（人物 / 动物 / 风景）与正脸优先分析模块。

融合动漫正脸/人头边界框检测与 WD-Tagger 多标签分类，落地核心产品约束 3：
支持“主类别 + 次标签”判定，输出精确原图边界框供后续智能居中留白裁剪复用。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from anime_meme.core.anime_ai.registry import ModelManager
from anime_meme.core.anime_ai.runtime import OnnxSessionWrapper
from anime_meme.core.config import DevicePreference, SubjectCategory
from anime_meme.core.exceptions import DependencyError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.subject.models import FrameSubjectAnalysis, SubjectDetection

logger = get_logger(__name__)

# Danbooru / WD-Tagger v3 常见主体标签映射集合
# 注意：排除 solo / portrait / looking_at_viewer / upper_body / face 等动物特写也会命中的中性构图标签
HUMAN_TAGS: frozenset[str] = frozenset(
    {
        "1girl",
        "1boy",
        "2girls",
        "2boys",
        "3girls",
        "3boys",
        "4girls",
        "4boys",
        "5girls",
        "5boys",
        "6+girls",
        "6+boys",
        "multiple_girls",
        "multiple_boys",
        "chibi",
        "couple",
        "crowd",
    }
)

ANIMAL_TAGS: frozenset[str] = frozenset(
    {
        "animal",
        "animal_focus",
        "cat",
        "black_cat",
        "white_cat",
        "tabby_cat",
        "calico_cat",
        "kitten",
        "feline",
        "dog",
        "puppy",
        "canine",
        "bird",
        "fox",
        "wolf",
        "rabbit",
        "bunny",
        "horse",
        "bear",
        "fish",
        "deer",
        "tiger",
        "lion",
        "mouse",
        "hamster",
        "penguin",
        "owl",
        "crow",
        "dragon",
        "pet",
        "creature",
        "mascot",
    }
)

SCENERY_TAGS: frozenset[str] = frozenset(
    {
        "scenery",
        "no_humans",
        "landscape",
        "cityscape",
        "outdoors",
        "sky",
        "cloud",
        "cloudy_sky",
        "blue_sky",
        "night_sky",
        "sunset",
        "sunrise",
        "building",
        "architecture",
        "nature",
        "tree",
        "forest",
        "mountain",
        "ocean",
        "water",
        "starry_sky",
        "street",
        "indoors",
    }
)


class BoxDetectorProtocol(Protocol):
    """目标框检测器最小协议（便于离线单元测试注入 Mock）。"""

    def detect(self, rgb: np.ndarray) -> list[SubjectDetection]: ...


class TagPredictorProtocol(Protocol):
    """多标签预测器最小协议（便于离线单元测试注入 Mock）。"""

    def predict_tags(self, rgb: np.ndarray) -> dict[str, float]: ...


class SubjectAnalyzerProtocol(Protocol):
    """帧级主体分析器统一接口。"""

    def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis: ...


def classify_subject_from_signals(
    detections: list[SubjectDetection],
    tags: Mapping[str, float],
    *,
    top_k_tags: int = 12,
) -> FrameSubjectAnalysis:
    """根据检测框与动漫标签综合判定画面主类别、次标签与正脸得分。

    Args:
        detections: 人脸/人头/动物等目标框列表。
        tags: 多标签预测得分字典 ``{tag_name: score}``。
        top_k_tags: 结果中保留的最高置信度标签个数。

    Returns:
        FrameSubjectAnalysis: 结构化主体分析结果。
    """
    face_boxes = [det for det in detections if det.kind == "face"]
    head_boxes = [det for det in detections if det.kind == "head"]
    animal_boxes = [det for det in detections if det.kind == "animal"]

    has_front_face = len(face_boxes) > 0
    front_face_score = max((det.confidence for det in face_boxes), default=0.0)
    has_head_or_face = has_front_face or len(head_boxes) > 0

    human_tag_score = max(
        (float(score) for name, score in tags.items() if name in HUMAN_TAGS),
        default=0.0,
    )
    animal_tag_score = max(
        (float(score) for name, score in tags.items() if name in ANIMAL_TAGS),
        default=0.0,
    )
    scenery_tag_score = max(
        (
            float(score)
            for name, score in tags.items()
            if name in SCENERY_TAGS and name != "no_humans"
        ),
        default=0.0,
    )
    no_humans_score = float(tags.get("no_humans", 0.0))
    animal_focus_score = float(tags.get("animal_focus", 0.0))

    has_animal = len(animal_boxes) > 0 or animal_tag_score >= 0.45

    # 当多标签模型强烈判定无人类或纯动物主导（如拟人化大眼黑猫）时，否决轻量检测器的误检人脸/人头框
    strong_no_humans = bool(tags) and no_humans_score >= 0.65 and human_tag_score < 0.35
    pure_animal_override = (
        bool(tags)
        and animal_tag_score >= 0.60
        and no_humans_score >= 0.45
        and human_tag_score < 0.30
    )
    veto_human = strong_no_humans or pure_animal_override

    resolved_detections: list[SubjectDetection] = list(detections)
    if veto_human:
        has_human = False
        has_front_face = False
        front_face_score = 0.0
        if has_animal:
            # 将拟人化动物的误检 face/head 框降级重标为 animal，供 --subjects animal 居中裁剪复用
            resolved_detections = [
                SubjectDetection(
                    kind="animal",
                    confidence=det.confidence,
                    bbox=det.bbox,
                    character_id=det.character_id,
                )
                if det.kind in ("face", "head")
                else det
                for det in detections
            ]
        else:
            resolved_detections = [
                det for det in detections if det.kind not in ("face", "head")
            ]
    else:
        has_human = has_head_or_face or (
            human_tag_score >= 0.45 and no_humans_score < 0.70
        )

    # 风景判定：
    # - 无动物时：明确风景标签或高置信度 no_humans 可判为风景；
    # - 已有动物时（如猫咪特写自带 no_humans）：仅在同时命中明确风景标签（如 sky/landscape/scenery）时记为次标签
    if tags:
        has_scenery = (not has_human) and (
            scenery_tag_score >= 0.45 or (not has_animal and no_humans_score >= 0.50)
        )
    else:
        # 仅运行人脸/人头检测器（未加载标签器）时，完全无人脸与人头视作潜在非人物/风景画面
        has_scenery = (not has_human) and (not has_animal)

    matched: list[SubjectCategory] = []
    if has_human:
        matched.append(SubjectCategory.HUMAN)
    if has_animal:
        matched.append(SubjectCategory.ANIMAL)
    if has_scenery:
        matched.append(SubjectCategory.SCENERY)

    # 确定主类别（允许同时保留多个 matched_categories 作为次标签）
    primary: SubjectCategory | None = None
    if has_animal and (not has_human or animal_focus_score >= 0.55):
        primary = SubjectCategory.ANIMAL
    elif has_human:
        primary = SubjectCategory.HUMAN
    elif has_animal:
        primary = SubjectCategory.ANIMAL
    elif has_scenery:
        primary = SubjectCategory.SCENERY

    # 将主类别排在 matched_categories 首位，语义更清晰
    if primary is not None and primary in matched:
        matched = [primary] + [cat for cat in matched if cat is not primary]

    all_sorted_tags = tuple(
        sorted(
            ((str(k), float(v)) for k, v in tags.items()),
            key=lambda item: item[1],
            reverse=True,
        )
    )
    sorted_tags = all_sorted_tags[:top_k_tags]

    return FrameSubjectAnalysis(
        primary_category=primary,
        matched_categories=tuple(matched),
        has_front_face=has_front_face,
        front_face_score=front_face_score,
        detections=tuple(resolved_detections),
        top_tags=sorted_tags,
        tag_scores=all_sorted_tags,
    )


class OnnxSubjectAnalyzer:
    """基于 ONNX 检测器与多标签分类器的组合主体分析器。"""

    def __init__(
        self,
        *,
        face_detector: BoxDetectorProtocol | None = None,
        head_detector: BoxDetectorProtocol | None = None,
        tagger: TagPredictorProtocol | None = None,
    ) -> None:
        if face_detector is None and head_detector is None and tagger is None:
            raise DependencyError("OnnxSubjectAnalyzer 至少需要一个已加载的检测器或标签器。")
        self._face_detector = face_detector
        self._head_detector = head_detector
        self._tagger = tagger

    @classmethod
    def from_model_manager(
        cls,
        manager: ModelManager,
        *,
        device_preference: DevicePreference | str = DevicePreference.AUTO,
        require_tagger: bool = False,
        conf_threshold: float = 0.35,
    ) -> OnnxSubjectAnalyzer:
        """从本地 ``models/`` 加载 ONNX 模型并构建分析器。

        策略：
        - 优先加载 ``anime_face`` 与 ``anime_head``（轻量 60 MB，解决正脸优先与人物定位）；
        - 若 ``require_tagger=True``（如用户选了 ``animal`` / ``scenery`` / ``all``），
          或本地已存在 ``wd_vit_tagger_v3``，则同时加载多标签模型；
        - 若关键模型未下载，抛出带清晰下载命令指引的 ``DependencyError``。
        """
        from anime_meme.core.anime_ai.detectors import WdTaggerOnnx, YoloOnnxDetector

        face_detector: YoloOnnxDetector | None = None
        head_detector: YoloOnnxDetector | None = None
        tagger: WdTaggerOnnx | None = None

        face_status = manager.check_status("anime_face")
        head_status = manager.check_status("anime_head")
        tagger_status = manager.check_status("wd_vit_tagger_v3")

        if face_status.installed:
            face_sess = OnnxSessionWrapper(
                manager.get_model_file("anime_face", "model.onnx"),
                device_preference=device_preference,
            )
            face_detector = YoloOnnxDetector(
                face_sess, label_kind="face", conf_threshold=conf_threshold
            )

        if head_status.installed:
            head_sess = OnnxSessionWrapper(
                manager.get_model_file("anime_head", "model.onnx"),
                device_preference=device_preference,
            )
            head_detector = YoloOnnxDetector(
                head_sess, label_kind="head", conf_threshold=conf_threshold
            )

        if require_tagger or tagger_status.installed:
            # 若 require_tagger=True 且未下载，get_model_file 会给出明确下载命令提示
            tagger_onnx = manager.get_model_file("wd_vit_tagger_v3", "model.onnx")
            tagger_csv = manager.get_model_file("wd_vit_tagger_v3", "selected_tags.csv")
            tagger_sess = OnnxSessionWrapper(
                tagger_onnx,
                device_preference=device_preference,
            )
            tagger = WdTaggerOnnx(tagger_sess, tagger_csv)

        if face_detector is None and head_detector is None and tagger is None:
            raise DependencyError(
                "本地 models/ 目录尚未下载任何 AI 模型。"
                "请先运行 `.venv/bin/anime-meme models download --model anime_face`（或 `--model all`）下载模型。"
            )

        logger.info(
            "主体分析器初始化完成 (face=%s, head=%s, tagger=%s)",
            face_detector is not None,
            head_detector is not None,
            tagger is not None,
        )
        return cls(
            face_detector=face_detector,
            head_detector=head_detector,
            tagger=tagger,
        )

    def analyze(self, rgb: np.ndarray) -> FrameSubjectAnalysis:
        """分析单帧原图，返回主体类别、正脸标记与检测框。"""
        detections: list[SubjectDetection] = []
        if self._face_detector is not None:
            detections.extend(self._face_detector.detect(rgb))
        if self._head_detector is not None:
            detections.extend(self._head_detector.detect(rgb))

        tags: dict[str, float] = {}
        if self._tagger is not None:
            tags = self._tagger.predict_tags(rgb)

        return classify_subject_from_signals(detections, tags)

    def analyze_batch(
        self,
        rgbs: Sequence[np.ndarray],
        *,
        batch_size: int = 8,
    ) -> list[FrameSubjectAnalysis]:
        """批量分析多帧原图（自动利用 ONNX 微批推理，向下兼容仅实现单帧方法的自定义检测器）。"""
        n = len(rgbs)
        if n == 0:
            return []
        if n == 1:
            return [self.analyze(rgbs[0])]

        per_frame_dets: list[list[SubjectDetection]] = [[] for _ in range(n)]

        if self._face_detector is not None:
            detect_batch = getattr(self._face_detector, "detect_batch", None)
            face_batches = (
                detect_batch(rgbs, batch_size=batch_size)
                if callable(detect_batch)
                else [self._face_detector.detect(rgb) for rgb in rgbs]
            )
            for idx, dets in enumerate(face_batches):
                per_frame_dets[idx].extend(dets)

        if self._head_detector is not None:
            detect_batch = getattr(self._head_detector, "detect_batch", None)
            head_batches = (
                detect_batch(rgbs, batch_size=batch_size)
                if callable(detect_batch)
                else [self._head_detector.detect(rgb) for rgb in rgbs]
            )
            for idx, dets in enumerate(head_batches):
                per_frame_dets[idx].extend(dets)

        if self._tagger is not None:
            predict_batch = getattr(self._tagger, "predict_tags_batch", None)
            tag_batches = (
                predict_batch(rgbs, batch_size=batch_size)
                if callable(predict_batch)
                else [self._tagger.predict_tags(rgb) for rgb in rgbs]
            )
        else:
            tag_batches = [{} for _ in range(n)]

        return [
            classify_subject_from_signals(per_frame_dets[idx], tag_batches[idx])
            for idx in range(n)
        ]
