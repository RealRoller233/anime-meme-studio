"""传统 CV 便宜质检与混合自适应抽帧的数据模型与参数配置。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from anime_meme.core.config import AnalysisPreset
from anime_meme.core.exceptions import ConfigError


class QualityRejectReason(str, Enum):
    """低清便宜质检剔除原因。"""

    NONE = "none"
    TOO_DARK = "too_dark"
    TOO_BRIGHT = "too_bright"
    FLAT_COLOR = "flat_color"
    TOO_BLURRY = "too_blurry"


class SampleReason(str, Enum):
    """混合自适应抽帧的选中原因。"""

    SCENE_START = "scene_start"
    STATIC_INTERVAL = "static_interval"
    MOTION_PEAK = "motion_peak"


def _validate_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    inclusive_min: bool = True,
) -> float:
    """校验有限浮点数及其范围（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"参数 {field_name} 必须为数字，实际为 {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"参数 {field_name} 必须为有限数值，当前值: {value!r}")
    if min_val is not None:
        if inclusive_min and result < min_val:
            raise ConfigError(f"参数 {field_name} 不能小于 {min_val}，当前值: {result}")
        if not inclusive_min and result <= min_val:
            raise ConfigError(f"参数 {field_name} 必须大于 {min_val}，当前值: {result}")
    if max_val is not None and result > max_val:
        raise ConfigError(f"参数 {field_name} 不能大于 {max_val}，当前值: {result}")
    return result


def _validate_int(
    value: Any,
    field_name: str,
    *,
    min_val: int,
    max_val: int | None = None,
) -> int:
    """校验整型参数范围（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"参数 {field_name} 必须为整数，实际为 {type(value).__name__}"
        )
    if value < min_val:
        raise ConfigError(f"参数 {field_name} 不能小于 {min_val}，当前值: {value}")
    if max_val is not None and value > max_val:
        raise ConfigError(f"参数 {field_name} 不能大于 {max_val}，当前值: {value}")
    return value


@dataclass(frozen=True)
class QualityConfig:
    """低清便宜质检阈值配置（针对动漫平涂风格采用保守防误杀默认值）。

    Attributes:
        eval_width: 归一化清晰度评估的目标宽度（像素），消除不同分辨率量纲差异。
        dark_luma_threshold: 平均亮度不高于该值时判定为黑屏（0~255）。
        bright_luma_threshold: 平均亮度不低于该值且低对比度时判定为白屏（0~255）。
        flat_std_threshold: 亮度标准差低于该值时判定为纯色无信息画面。
        min_sharpness: 拉普拉斯方差低于该值时判定为极度模糊/拖影。
    """

    eval_width: int = 320
    dark_luma_threshold: float = 12.0
    bright_luma_threshold: float = 245.0
    flat_std_threshold: float = 8.0
    min_sharpness: float = 15.0

    def __post_init__(self) -> None:
        _validate_int(self.eval_width, "eval_width", min_val=32, max_val=1920)
        dark = _validate_float(
            self.dark_luma_threshold, "dark_luma_threshold", min_val=0.0, max_val=255.0
        )
        bright = _validate_float(
            self.bright_luma_threshold,
            "bright_luma_threshold",
            min_val=0.0,
            max_val=255.0,
        )
        if dark >= bright:
            raise ConfigError(
                f"dark_luma_threshold ({dark}) 必须小于 bright_luma_threshold ({bright})"
            )
        _validate_float(
            self.flat_std_threshold, "flat_std_threshold", min_val=0.0, max_val=128.0
        )
        _validate_float(self.min_sharpness, "min_sharpness", min_val=0.0)


@dataclass(frozen=True)
class FrameQualityMetrics:
    """单帧低清质检结果。

    Attributes:
        mean_luma: 灰度平均亮度（0.0~255.0）。
        luma_std: 灰度亮度标准差（反映画面明暗对比度）。
        sharpness: 归一化宽度下的拉普拉斯方差（越高越锐利）。
        passed: 是否通过便宜质检。
        reject_reason: 未通过时的剔除原因；通过时为 ``QualityRejectReason.NONE``。
    """

    mean_luma: float
    luma_std: float
    sharpness: float
    passed: bool
    reject_reason: QualityRejectReason


@dataclass(frozen=True)
class SamplingConfig:
    """混合自适应抽帧参数配置。

    Attributes:
        scan_fps: 底层流式扫描帧率（帧/秒）。
        scan_max_width: 底层解码缩略图最大宽度（像素）。
        scan_max_height: 底层解码缩略图最大高度（像素）。
        static_interval_sec: 静止镜头低频保底采样间隔（秒）。
        motion_threshold: 全图归一化帧间运动强度触发阈值（0.0~1.0）。
        local_motion_threshold: 局部高变化区（Top-K%）归一化运动触发阈值（0.0~1.0），
            专门用于捕捉“背景静止、人物转头或表情突变”的局部变化。
        local_motion_top_ratio: 局部运动统计取变化最剧烈像素的比例（0.01~0.5，默认 0.15）。
        burst_min_interval_sec: 剧烈运动峰值补采的最小冷却间隔（秒）。
        scene_settle_sec: 镜头起首稳定等待时间（秒），避免长镜头刚切入时的转头/淡入帧抢占首帧。
        quality: 便宜质检阈值配置。
    """

    scan_fps: float = 4.0
    scan_max_width: int = 320
    scan_max_height: int = 320
    static_interval_sec: float = 1.0
    motion_threshold: float = 0.08
    local_motion_threshold: float = 0.14
    local_motion_top_ratio: float = 0.15
    burst_min_interval_sec: float = 0.25
    scene_settle_sec: float = 0.25
    quality: QualityConfig = field(default_factory=QualityConfig)

    def __post_init__(self) -> None:
        _validate_float(self.scan_fps, "scan_fps", min_val=0.0, inclusive_min=False)
        _validate_int(self.scan_max_width, "scan_max_width", min_val=32, max_val=3840)
        _validate_int(self.scan_max_height, "scan_max_height", min_val=32, max_val=2160)
        static_interval = _validate_float(
            self.static_interval_sec,
            "static_interval_sec",
            min_val=0.0,
            inclusive_min=False,
        )
        _validate_float(
            self.motion_threshold,
            "motion_threshold",
            min_val=0.0,
            max_val=1.0,
            inclusive_min=False,
        )
        _validate_float(
            self.local_motion_threshold,
            "local_motion_threshold",
            min_val=0.0,
            max_val=1.0,
            inclusive_min=False,
        )
        _validate_float(
            self.local_motion_top_ratio,
            "local_motion_top_ratio",
            min_val=0.01,
            max_val=0.5,
        )
        burst_interval = _validate_float(
            self.burst_min_interval_sec,
            "burst_min_interval_sec",
            min_val=0.0,
            inclusive_min=False,
        )
        _validate_float(
            self.scene_settle_sec,
            "scene_settle_sec",
            min_val=0.0,
            max_val=2.0,
        )
        if burst_interval > static_interval:
            raise ConfigError(
                f"burst_min_interval_sec ({burst_interval}) 不能大于 "
                f"static_interval_sec ({static_interval})"
            )
        if not isinstance(self.quality, QualityConfig):
            raise ConfigError("quality 必须为 QualityConfig 实例")

    @classmethod
    def from_analysis_preset(
        cls,
        preset: AnalysisPreset | str,
        **overrides: Any,
    ) -> SamplingConfig:
        """根据分析精度档位（fast / balanced / accurate）生成推荐抽帧配置。"""
        if isinstance(preset, AnalysisPreset):
            parsed = preset
        elif isinstance(preset, str):
            try:
                parsed = AnalysisPreset(preset.strip().lower())
            except ValueError as exc:
                valid = ", ".join(item.value for item in AnalysisPreset)
                raise ConfigError(
                    f"不支持的分析档位 {preset!r}，可选值: {valid}"
                ) from exc
        else:
            raise ConfigError(
                f"preset 必须为 AnalysisPreset 或字符串，实际为 {type(preset).__name__}"
            )

        preset_defaults: dict[AnalysisPreset, dict[str, Any]] = {
            AnalysisPreset.FAST: {
                "scan_fps": 2.0,
                "static_interval_sec": 1.5,
                "burst_min_interval_sec": 0.4,
                "local_motion_threshold": 0.18,
            },
            AnalysisPreset.BALANCED: {
                "scan_fps": 4.0,
                "static_interval_sec": 1.0,
                "burst_min_interval_sec": 0.25,
                "local_motion_threshold": 0.14,
            },
            AnalysisPreset.ACCURATE: {
                "scan_fps": 6.0,
                "static_interval_sec": 0.7,
                "burst_min_interval_sec": 0.2,
                "local_motion_threshold": 0.10,
            },
        }
        params = dict(preset_defaults[parsed])
        params.update(overrides)
        return cls(**params)


@dataclass(frozen=True)
class SampledFrame:
    """混合自适应抽帧产出的候选帧。

    Attributes:
        scene_index: 所属镜头编号。
        frame_index: 在原视频中的逻辑帧序号。
        timestamp_sec: 时间戳（秒）。
        width: 当前低清帧宽度（像素）。
        height: 当前低清帧高度（像素）。
        reason: 被选中的采样原因（镜头首帧/静止保底/剧烈变化峰值）。
        quality: 该帧的便宜质检指标。
        motion_score: 相对同镜头上一有效帧的归一化运动强度（0.0~1.0）。
        rgb: 可选 RGB 图像数组（当 ``keep_rgb=False`` 时为 None 以进一步节省内存）。
    """

    scene_index: int
    frame_index: int
    timestamp_sec: float
    width: int
    height: int
    reason: SampleReason
    quality: FrameQualityMetrics
    motion_score: float
    rgb: np.ndarray | None
