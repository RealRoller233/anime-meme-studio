"""静态智能裁剪模块的数据结构与配置定义。

支持自定义目标高宽比、主体周围真实原图背景留白比例以及多人策略
（单人主角 / 全体合框 / 按序号或角色 ID 选特定人物 / 逐人分别导出）。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from anime_meme.core.config import PaddingFillMode
from anime_meme.core.exceptions import ConfigError
from anime_meme.core.subject.models import BoundingBox


class CropTargetStrategy(str, Enum):
    """多人同框时的主体裁剪选择策略。"""

    PRIMARY = "primary"
    UNION = "union"
    INDEX = "index"
    EACH = "each"


def parse_aspect_ratio(raw: str | float | int) -> float:
    """将高宽比字符串或数值解析为正浮点比例 ``width / height``。

    支持格式：``"1:1"``、``"4:3"``、``"3:4"``、``"16:9"``、``"1.5"`` 或正数字。

    Raises:
        ConfigError: 格式非法或比例非正数时抛出。
    """
    if isinstance(raw, bool):
        raise ConfigError(f"高宽比不能为布尔值: {raw!r}")

    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ConfigError(f"高宽比必须为大于 0 的有限数值，当前值: {raw!r}")
        if val < 0.1 or val > 10.0:
            raise ConfigError(f"高宽比超出合理范围 [0.1, 10.0]: {val}")
        return val

    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"高宽比必须为非空字符串或正数，实际为 {raw!r}")

    text = raw.strip().replace("：", ":")
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 2:
            raise ConfigError(f"高宽比格式无效 {raw!r}，示例: '1:1'、'4:3'、'16:9'")
        try:
            w = float(parts[0].strip())
            h = float(parts[1].strip())
        except ValueError as exc:
            raise ConfigError(f"高宽比数值无效 {raw!r}，示例: '4:3'") from exc
        if not (math.isfinite(w) and math.isfinite(h)) or w <= 0.0 or h <= 0.0:
            raise ConfigError(f"高宽比分子与分母必须均大于 0，当前值: {raw!r}")
        ratio = w / h
    else:
        try:
            ratio = float(text)
        except ValueError as exc:
            raise ConfigError(f"无法解析高宽比 {raw!r}，示例: '1:1'、'4:3' 或 '1.5'") from exc
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ConfigError(f"高宽比必须大于 0，当前值: {raw!r}")

    if ratio < 0.1 or ratio > 10.0:
        raise ConfigError(f"高宽比超出合理范围 [0.1, 10.0]: {ratio:.4f}")
    return ratio


@dataclass(frozen=True)
class SubjectEntity:
    """将重叠的 ``face`` 与 ``head`` 框聚合后的独立人物/动物实体。

    Attributes:
        entity_index: 画面内按从左到右（``center_x`` 升序）排列的 1-based 序号。
        bbox: 实体在原图坐标系下的完整边界框。
        has_front_face: 是否包含清晰正脸检测框。
        confidence: 实体综合置信度。
        primary_kind: 实体来源类型（``"face_head"`` / ``"face"`` / ``"head"`` / ``"animal"``）。
        character_id: 可选角色聚类标识（为后续 CCIP 角色筛选预留）。
    """

    entity_index: int
    bbox: BoundingBox
    has_front_face: bool
    confidence: float
    primary_kind: str
    character_id: str | None = None


@dataclass(frozen=True)
class CropRegion:
    """原图坐标系下的整数像素裁剪区域。

    默认 ``used_overflow_padding=False`` 时，坐标严格满足
    ``0 <= x1 < x2 <= image_width`` 且 ``0 <= y1 < y2 <= image_height``，
    确保 100% 切自真实原图、零假边、零变形。
    """

    x1: int
    y1: int
    x2: int
    y2: int
    image_width: int
    image_height: int
    used_overflow_padding: bool = False
    target_label: str = "primary"

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ConfigError(
                f"无效裁剪区域: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    @property
    def width(self) -> int:
        """裁剪区域宽度（像素）。"""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """裁剪区域高度（像素）。"""
        return self.y2 - self.y1

    @property
    def aspect_ratio(self) -> float:
        """裁剪区域实际宽高比。"""
        return self.width / self.height

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 manifest.json 的字典。"""
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "used_overflow_padding": self.used_overflow_padding,
            "target_label": self.target_label,
        }


@dataclass(frozen=True)
class StaticCropConfig:
    """静态图智能居中留白裁剪配置。

    Attributes:
        aspect_ratio: 可选目标高宽比（如 ``"1:1"``、``"4:3"``、``"3:4"``）；None 表示自然比例。
        padding_ratio: 主体四周额外截取真实原图背景的留白比例（0.0 ~ 2.0，默认 0.35）。
        target_strategy: 多人选择策略（默认 ``primary`` 单人主角；可选 ``union`` / ``index`` / ``each``）。
        target_index: ``index`` 模式下选择从左到右第 N 个人（1-based，默认 1）。
        target_character_id: 可选目标角色 ID（预留给后续 CCIP 角色聚类筛选）。
        strict_target: ``index`` 模式下若人数不足或目标角色未命中，True 则跳过该帧，False 回退主角。
        allow_overflow_padding: 当目标裁剪框超出原图尺寸时是否允许补边；默认 False（100% 真原图优先）。
        padding_fill_mode: 允许补边时的边缘填充方式（blur / solid / transparent）。
    """

    aspect_ratio: str | None = None
    padding_ratio: float = 0.35
    target_strategy: CropTargetStrategy = CropTargetStrategy.PRIMARY
    target_index: int = 1
    target_character_id: str | None = None
    strict_target: bool = False
    allow_overflow_padding: bool = False
    padding_fill_mode: PaddingFillMode = PaddingFillMode.BLUR

    def __post_init__(self) -> None:
        if self.aspect_ratio is not None:
            parse_aspect_ratio(self.aspect_ratio)

        if isinstance(self.padding_ratio, bool) or not isinstance(
            self.padding_ratio, (int, float)
        ):
            raise ConfigError(
                f"padding_ratio 必须为数字，实际为 {type(self.padding_ratio).__name__}"
            )
        pad = float(self.padding_ratio)
        if not math.isfinite(pad) or pad < 0.0 or pad > 2.0:
            raise ConfigError(
                f"padding_ratio 必须在 [0.0, 2.0] 范围内，当前值: {self.padding_ratio!r}"
            )

        if isinstance(self.target_strategy, str) and not isinstance(
            self.target_strategy, CropTargetStrategy
        ):
            try:
                parsed_strategy = CropTargetStrategy(self.target_strategy.strip().lower())
            except ValueError as exc:
                valid = ", ".join(item.value for item in CropTargetStrategy)
                raise ConfigError(
                    f"不支持的多人裁剪策略 {self.target_strategy!r}，可选值: {valid}"
                ) from exc
            object.__setattr__(self, "target_strategy", parsed_strategy)
        elif not isinstance(self.target_strategy, CropTargetStrategy):
            raise ConfigError("target_strategy 必须为 CropTargetStrategy 或有效字符串")

        if isinstance(self.target_index, bool) or not isinstance(self.target_index, int) or self.target_index < 1:
            raise ConfigError(f"target_index 必须为不小于 1 的整数，当前值: {self.target_index!r}")

        if not isinstance(self.strict_target, bool):
            raise ConfigError("strict_target 必须为布尔值")
        if not isinstance(self.allow_overflow_padding, bool):
            raise ConfigError("allow_overflow_padding 必须为布尔值")

        if isinstance(self.padding_fill_mode, str) and not isinstance(
            self.padding_fill_mode, PaddingFillMode
        ):
            try:
                parsed_fill = PaddingFillMode(self.padding_fill_mode.strip().lower())
            except ValueError as exc:
                valid = ", ".join(item.value for item in PaddingFillMode)
                raise ConfigError(
                    f"不支持的补边模式 {self.padding_fill_mode!r}，可选值: {valid}"
                ) from exc
            object.__setattr__(self, "padding_fill_mode", parsed_fill)
        elif not isinstance(self.padding_fill_mode, PaddingFillMode):
            raise ConfigError("padding_fill_mode 必须为 PaddingFillMode 实例")

    @property
    def parsed_aspect_ratio(self) -> float | None:
        """返回解析后的浮点高宽比（width / height），未指定时为 None。"""
        if self.aspect_ratio is None:
            return None
        return parse_aspect_ratio(self.aspect_ratio)
