"""纯 NumPy/OpenCV 前后处理的轻量 ONNX 动漫视觉推理器。

包含：
1. Letterbox 临时推理草稿纸缩放与坐标逆还原（绝不影响最终导出图像）；
2. 纯 NumPy NMS（非极大值抑制）与 YOLOv8 ONNX 输出解码；
3. ``YoloOnnxDetector``（复用于动漫正脸与动漫人头检测）；
4. ``WdTaggerOnnx``（复用于 SmilingWolf WD-ViT-Tagger-v3 动漫多标签识别）。

属于纯 Python 核心层，严禁导入 PySide6，且不依赖任何 GPL/AGPL 库。
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from anime_meme.core.exceptions import ConfigError, DependencyError
from anime_meme.core.subject.models import BoundingBox, SubjectDetection


class OnnxRunnerProtocol(Protocol):
    """ONNX 推理会话最小鸭子类型协议（便于测试离线注入 Mock 会话）。"""

    @property
    def input_names(self) -> list[str]: ...

    @property
    def input_shapes(self) -> list[list[object]]: ...

    def run(self, inputs: Mapping[str, np.ndarray]) -> list[np.ndarray]: ...


@dataclass(frozen=True)
class LetterboxResult:
    """Letterbox 临时推理草稿纸的缩放与偏移记录。"""

    image: np.ndarray
    scale: float
    pad_x: float
    pad_y: float
    src_width: int
    src_height: int
    target_size: int


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    """校验输入为非空 uint8 3 通道 RGB 图像。"""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ConfigError("推理输入必须为形状 (H, W, 3) 的 RGB numpy.ndarray")
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ConfigError("推理输入图像宽或高不能为 0")
    if rgb.dtype != np.uint8:
        return np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def letterbox_image(
    rgb: np.ndarray,
    *,
    target_size: int = 640,
    pad_value: int = 114,
) -> LetterboxResult:
    """将 RGB 图像等比例缩放并补中性灰边至正方形，供检测模型内部推理使用。

    注意：生成的带灰边图像仅用于模型前向推理计算坐标，用完即弃，绝不用于导出。
    """
    valid_rgb = _validate_rgb(rgb)
    if isinstance(target_size, bool) or not isinstance(target_size, int) or target_size < 32:
        raise ConfigError(f"target_size 必须为不小于 32 的整数，当前值: {target_size!r}")

    src_h, src_w = valid_rgb.shape[:2]
    scale = min(target_size / src_w, target_size / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(valid_rgb, (new_w, new_h), interpolation=interp)

    dw = (target_size - new_w) / 2.0
    dh = (target_size - new_h) / 2.0
    left = int(round(dw - 0.1))
    right = target_size - new_w - left
    top = int(round(dh - 0.1))
    bottom = target_size - new_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    return LetterboxResult(
        image=padded,
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        src_width=src_w,
        src_height=src_h,
        target_size=target_size,
    )


def unletterbox_boxes(
    boxes_xyxy: np.ndarray,
    letterbox: LetterboxResult,
) -> np.ndarray:
    """将 Letterbox 草稿纸坐标系下的 ``[x1, y1, x2, y2]`` 精确还原回原图像素坐标。"""
    if boxes_xyxy.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    restored = boxes_xyxy.astype(np.float32).copy()
    restored[:, [0, 2]] = (restored[:, [0, 2]] - letterbox.pad_x) / letterbox.scale
    restored[:, [1, 3]] = (restored[:, [1, 3]] - letterbox.pad_y) / letterbox.scale

    restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0.0, float(letterbox.src_width))
    restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0.0, float(letterbox.src_height))
    return restored


def nms_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    *,
    iou_threshold: float = 0.45,
) -> list[int]:
    """纯 NumPy 非极大值抑制（NMS），保留高置信度框并去除高度重叠冗余框。"""
    if boxes_xyxy.size == 0 or scores.size == 0:
        return []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter_area = inter_w * inter_h
        union_area = areas[idx] + areas[rest] - inter_area
        iou = np.where(union_area > 0.0, inter_area / union_area, 0.0)

        order = rest[iou <= iou_threshold]

    return keep


def decode_yolo_output(
    raw_output: np.ndarray,
    *,
    letterbox: LetterboxResult,
    label_kind: str,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> list[SubjectDetection]:
    """解码 YOLOv8/YOLO11 常见 ONNX 输出张量并还原为原图坐标下的检测列表。"""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise DependencyError(f"无法识别的 YOLO 输出维度: {arr.shape}")

    # YOLOv8 ONNX 默认通道在前，如 (5, 8400)，需转置为 (8400, 5)
    if (arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128) or (
        arr.shape[1] < 5 and arr.shape[0] >= 5
    ):
        arr = arr.T

    if arr.shape[1] < 5:
        raise DependencyError(f"YOLO 输出列数不足 5: {arr.shape}")

    coords = arr[:, :4]
    cls_scores = arr[:, 4:]
    scores = cls_scores.max(axis=1)

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    filtered_coords = coords[mask]
    filtered_scores = scores[mask]

    # 兼容极少数输出 [0, 1] 归一化坐标的模型
    if float(filtered_coords[:, 2:4].max()) <= 1.5:
        filtered_coords = filtered_coords * float(letterbox.target_size)

    cx, cy, w, h = (
        filtered_coords[:, 0],
        filtered_coords[:, 1],
        filtered_coords[:, 2],
        filtered_coords[:, 3],
    )
    boxes_xyxy = np.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], axis=1)
    restored = unletterbox_boxes(boxes_xyxy, letterbox)

    # 过滤掉还原后退化为 0 面积的无效框
    valid_area = (restored[:, 2] - restored[:, 0] >= 2.0) & (
        restored[:, 3] - restored[:, 1] >= 2.0
    )
    if not np.any(valid_area):
        return []

    restored = restored[valid_area]
    filtered_scores = filtered_scores[valid_area]

    keep_indices = nms_boxes(restored, filtered_scores, iou_threshold=iou_threshold)
    detections: list[SubjectDetection] = []
    for idx in keep_indices:
        x1, y1, x2, y2 = (float(v) for v in restored[idx])
        detections.append(
            SubjectDetection(
                kind=label_kind,
                confidence=float(np.clip(filtered_scores[idx], 0.0, 1.0)),
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            )
        )
    return detections


class YoloOnnxDetector:
    """通用轻量 YOLO-ONNX 检测器（复用于动漫正脸与动漫人头检测）。"""

    def __init__(
        self,
        session: OnnxRunnerProtocol,
        *,
        label_kind: str,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        self._session = session
        self._label_kind = label_kind
        self._input_size = input_size
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold

    def detect(self, rgb: np.ndarray) -> list[SubjectDetection]:
        """对输入原图 RGB 数组执行检测，返回原图坐标系下的目标列表。"""
        lb = letterbox_image(rgb, target_size=self._input_size)
        # YOLO ONNX 输入：RGB 归一化到 [0, 1]，形状 (1, 3, H, W)
        blob = lb.image.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        input_name = self._session.input_names[0]
        outputs = self._session.run({input_name: blob})
        return decode_yolo_output(
            outputs[0],
            letterbox=lb,
            label_kind=self._label_kind,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
        )


def load_wd_tag_names(csv_path: str | Path) -> list[tuple[str, int]]:
    """读取 SmilingWolf WD-Tagger 的 ``selected_tags.csv`` 标签列表。

    Returns:
        list[tuple[str, int]]: 按模型输出索引对齐的 ``(tag_name, category_id)`` 列表。
    """
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise DependencyError(f"WD-Tagger 标签文件不存在: {path}")

    tags: list[tuple[str, int]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                name = str(row["name"]).strip()
                category = int(row["category"])
                tags.append((name, category))
    except (OSError, KeyError, ValueError) as exc:
        raise DependencyError(f"解析 WD-Tagger 标签文件失败 ({path}): {exc}") from exc

    if not tags:
        raise DependencyError(f"WD-Tagger 标签文件为空: {path}")
    return tags


def preprocess_wd_tagger(
    rgb: np.ndarray,
    *,
    target_size: int = 448,
    channels_first: bool = False,
) -> np.ndarray:
    """按 WD-Tagger v3 规范将 RGB 图等比缩放至白底正方形并转为 BGR float32 张量。"""
    lb = letterbox_image(rgb, target_size=target_size, pad_value=255)
    bgr = cv2.cvtColor(lb.image, cv2.COLOR_RGB2BGR).astype(np.float32)
    if channels_first:
        return np.transpose(bgr, (2, 0, 1))[None, ...]
    return bgr[None, ...]


class WdTaggerOnnx:
    """基于 ONNX Runtime 的动漫多标签分类器（适配 SmilingWolf WD-Tagger v3）。"""

    def __init__(
        self,
        session: OnnxRunnerProtocol,
        tags_csv_path: str | Path,
        *,
        input_size: int = 448,
        general_threshold: float = 0.35,
    ) -> None:
        self._session = session
        self._tags = load_wd_tag_names(tags_csv_path)
        self._input_size = input_size
        self._general_threshold = general_threshold

        # 自动兼容 NHWC (1, 448, 448, 3) 与 NCHW (1, 3, 448, 448) 输入布局
        shapes = session.input_shapes
        self._channels_first = bool(
            shapes and len(shapes[0]) == 4 and shapes[0][1] == 3
        )

    def predict_tags(
        self,
        rgb: np.ndarray,
        *,
        threshold: float | None = None,
    ) -> dict[str, float]:
        """预测图像命中的动漫通用标签及置信度字典（按置信度降序）。"""
        min_conf = self._general_threshold if threshold is None else threshold
        tensor = preprocess_wd_tagger(
            rgb,
            target_size=self._input_size,
            channels_first=self._channels_first,
        )
        input_name = self._session.input_names[0]
        outputs = self._session.run({input_name: tensor})
        probs = np.asarray(outputs[0], dtype=np.float32).ravel()

        limit = min(len(self._tags), probs.size)
        matched: list[tuple[str, float]] = []
        for idx in range(limit):
            tag_name, category_id = self._tags[idx]
            # category_id == 0 为通用标签（人物/动物/风景/表情等）
            if category_id != 0:
                continue
            score = float(probs[idx])
            if score >= min_conf:
                matched.append((tag_name, score))

        matched.sort(key=lambda pair: pair[1], reverse=True)
        return dict(matched)
