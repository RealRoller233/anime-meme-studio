"""核心配置模型与 YAML 读写模块。

本模块将四项不可违背的产品约束直接固化到强校验配置结构中：
1. 表情夸张程度可调（筛选偏好，不修改原图像素）；
2. 字幕双维度筛选（软排序优先 + 可选严格剔除）；
3. 素材主体类别多选（human / animal / scenery / all）；
4. GIF 三层动态裁剪模式（运动完整优先 / 严格比例补边）。

属于纯 Python 核心层，严禁导入任何 GUI 框架。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

import yaml

from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import parse_log_level

EnumT = TypeVar("EnumT", bound=Enum)


class ExpressionPreset(str, Enum):
    """表情夸张程度快捷预设（仅用于筛选偏好，含不区分模式）。"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNLIMITED = "unlimited"


EXPRESSION_PRESET_VALUES: dict[ExpressionPreset, float] = {
    ExpressionPreset.LOW: 0.15,
    ExpressionPreset.MEDIUM: 0.50,
    ExpressionPreset.HIGH: 0.85,
    ExpressionPreset.UNLIMITED: 0.50,
}


class SubtitleMode(str, Enum):
    """字幕筛选模式。"""

    SPECIAL_PRIORITY = "special_priority"
    NO_SUBTITLE_PRIORITY = "no_subtitle_priority"
    UNLIMITED = "unlimited"


class SubjectCategory(str, Enum):
    """素材主体类别。"""

    HUMAN = "human"
    ANIMAL = "animal"
    SCENERY = "scenery"
    ALL = "all"


_CONCRETE_SUBJECT_CATEGORIES: tuple[SubjectCategory, ...] = (
    SubjectCategory.HUMAN,
    SubjectCategory.ANIMAL,
    SubjectCategory.SCENERY,
)


class AnalysisPreset(str, Enum):
    """分析精度与性能优先级预设。"""

    FAST = "fast"
    BALANCED = "balanced"
    ACCURATE = "accurate"


class GifCropMode(str, Enum):
    """GIF 三层动态裁剪的输出画布策略。"""

    MOTION_PRIORITY_FLEXIBLE_RATIO = "motion_priority_flexible_ratio"
    STRICT_RATIO_WITH_PADDING = "strict_ratio_with_padding"


class PaddingFillMode(str, Enum):
    """严格比例模式下的边缘填充方式。"""

    BLUR = "blur"
    SOLID = "solid"
    TRANSPARENT = "transparent"


class ImageFormat(str, Enum):
    """静态表情包输出格式（默认 PNG）。"""

    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"
    AVIF = "avif"


class AnimatedFormat(str, Enum):
    """动态表情包输出格式（默认 GIF）。"""

    GIF = "gif"
    WEBP = "webp"
    APNG = "apng"


class DevicePreference(str, Enum):
    """ONNX Runtime 跨平台推理设备偏好。"""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    DML = "dml"
    COREML = "coreml"


def _parse_enum(value: Any, enum_cls: type[EnumT], field_name: str) -> EnumT:
    """将枚举成员或字符串转换为目标枚举类型，非法值抛出 ConfigError。"""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value.strip().lower())
        except ValueError as exc:
            valid = ", ".join(member.value for member in enum_cls)
            raise ConfigError(
                f"字段 {field_name} 的值 {value!r} 无效，可选值: {valid}"
            ) from exc
    raise ConfigError(
        f"字段 {field_name} 期望为 {enum_cls.__name__} 或字符串，实际为 {type(value).__name__}"
    )


def _validate_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    inclusive_min: bool = True,
    inclusive_max: bool = True,
) -> float:
    """校验有限浮点数及其取值区间（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"字段 {field_name} 必须为数字，实际为 {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"字段 {field_name} 必须为有限数值，当前值: {value!r}")
    if min_val is not None:
        if inclusive_min and result < min_val:
            raise ConfigError(f"字段 {field_name} 不能小于 {min_val}，当前值: {result}")
        if not inclusive_min and result <= min_val:
            raise ConfigError(f"字段 {field_name} 必须大于 {min_val}，当前值: {result}")
    if max_val is not None:
        if inclusive_max and result > max_val:
            raise ConfigError(f"字段 {field_name} 不能大于 {max_val}，当前值: {result}")
        if not inclusive_max and result >= max_val:
            raise ConfigError(f"字段 {field_name} 必须小于 {max_val}，当前值: {result}")
    return result


def _validate_int(
    value: Any,
    field_name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """校验整数及其闭区间范围（显式排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"字段 {field_name} 必须为整数，实际为 {type(value).__name__}"
        )
    if min_val is not None and value < min_val:
        raise ConfigError(f"字段 {field_name} 不能小于 {min_val}，当前值: {value}")
    if max_val is not None and value > max_val:
        raise ConfigError(f"字段 {field_name} 不能大于 {max_val}，当前值: {value}")
    return value


def _validate_bool(value: Any, field_name: str) -> bool:
    """校验布尔值字段。"""
    if not isinstance(value, bool):
        raise ConfigError(
            f"字段 {field_name} 必须为布尔值，实际为 {type(value).__name__}"
        )
    return value


def _check_unknown_keys(
    data: dict[str, Any], allowed_keys: set[str], section: str
) -> None:
    """检测配置字典中是否存在未定义的键，避免拼写错误被悄悄忽略。"""
    unknown = sorted(set(data.keys()) - allowed_keys)
    if unknown:
        raise ConfigError(f"配置节 {section} 包含未识别的字段: {', '.join(unknown)}")


def _normalize_subject_categories(
    raw_categories: Any,
) -> tuple[SubjectCategory, ...]:
    """校验并去重规范化素材主体多选类别。"""
    if isinstance(raw_categories, (str, SubjectCategory)):
        raise ConfigError("字段 subject_categories 必须为列表或元组，不能为单个字符串")
    if not isinstance(raw_categories, (list, tuple, set)):
        raise ConfigError(
            f"字段 subject_categories 必须为列表或元组，实际为 {type(raw_categories).__name__}"
        )

    deduped: list[SubjectCategory] = []
    for item in raw_categories:
        parsed = _parse_enum(item, SubjectCategory, "subject_categories")
        if parsed not in deduped:
            deduped.append(parsed)

    if not deduped:
        raise ConfigError("字段 subject_categories 至少需要选择一个主体类别")

    return tuple(deduped)


@dataclass
class SelectionProfile:
    """视频分析与候选筛选偏好配置。

    Attributes:
        expression_preset: 表情夸张度三档快捷预设（low/medium/high）。
        expression_preference: 表情夸张度连续偏好值（0.0=极平静，1.0=极夸张）。
        expression_sigma: 表情强度钟形匹配曲线的带宽参数，控制容忍区间。
        subtitle_mode: 字幕筛选模式（特殊字幕优先/无字幕优先/不限制）。
        subtitle_strict_filter: 是否开启严格剔除；默认 False（软排序防 0 输出）。
        subtitle_max_occlusion: 字幕区域最大可接受遮挡比例（0.0~1.0）。
        subject_categories: 多选素材主体类别（human/animal/scenery/all）。
        analysis_preset: 分析精度与速度权衡档位（fast/balanced/accurate）。
        start_sec: 可选分析起始时间（秒）。
        end_sec: 可选分析结束时间（秒）。
        dedup_threshold: 去重相似度阈值（0.0~1.0，越高越严格）。
    """

    expression_preset: ExpressionPreset = ExpressionPreset.MEDIUM
    expression_preference: float = 0.50
    expression_sigma: float = 0.25
    subtitle_mode: SubtitleMode = SubtitleMode.SPECIAL_PRIORITY
    subtitle_strict_filter: bool = False
    subtitle_max_occlusion: float = 0.25
    subject_categories: tuple[SubjectCategory, ...] = (SubjectCategory.HUMAN,)
    analysis_preset: AnalysisPreset = AnalysisPreset.BALANCED
    start_sec: float | None = None
    end_sec: float | None = None
    dedup_threshold: float = 0.90

    def __post_init__(self) -> None:
        self.expression_preset = _parse_enum(
            self.expression_preset, ExpressionPreset, "expression_preset"
        )
        self.expression_preference = _validate_float(
            self.expression_preference,
            "expression_preference",
            min_val=0.0,
            max_val=1.0,
        )
        self.expression_sigma = _validate_float(
            self.expression_sigma,
            "expression_sigma",
            min_val=0.0,
            max_val=1.0,
            inclusive_min=False,
        )
        self.subtitle_mode = _parse_enum(
            self.subtitle_mode, SubtitleMode, "subtitle_mode"
        )
        self.subtitle_strict_filter = _validate_bool(
            self.subtitle_strict_filter, "subtitle_strict_filter"
        )
        self.subtitle_max_occlusion = _validate_float(
            self.subtitle_max_occlusion,
            "subtitle_max_occlusion",
            min_val=0.0,
            max_val=1.0,
        )
        self.subject_categories = _normalize_subject_categories(self.subject_categories)
        self.analysis_preset = _parse_enum(
            self.analysis_preset, AnalysisPreset, "analysis_preset"
        )
        if self.start_sec is not None:
            self.start_sec = _validate_float(self.start_sec, "start_sec", min_val=0.0)
        if self.end_sec is not None:
            self.end_sec = _validate_float(
                self.end_sec, "end_sec", min_val=0.0, inclusive_min=False
            )
        if (
            self.start_sec is not None
            and self.end_sec is not None
            and self.end_sec <= self.start_sec
        ):
            raise ConfigError(
                f"分析时间范围无效: end_sec ({self.end_sec}) 必须大于 start_sec ({self.start_sec})"
            )
        self.dedup_threshold = _validate_float(
            self.dedup_threshold, "dedup_threshold", min_val=0.0, max_val=1.0
        )

    @property
    def resolved_subject_categories(self) -> tuple[SubjectCategory, ...]:
        """返回展开 ``all`` 后的具体主体类别元组。"""
        if SubjectCategory.ALL in self.subject_categories:
            return _CONCRETE_SUBJECT_CATEGORIES
        return self.subject_categories

    def includes_subject(self, category: SubjectCategory | str) -> bool:
        """判断指定主体类别是否在当前配置中启用。"""
        parsed = _parse_enum(category, SubjectCategory, "category")
        if parsed is SubjectCategory.ALL:
            return SubjectCategory.ALL in self.subject_categories or set(
                _CONCRETE_SUBJECT_CATEGORIES
            ).issubset(set(self.subject_categories))
        return parsed in self.resolved_subject_categories

    @classmethod
    def from_expression_preset(
        cls, preset: ExpressionPreset | str, **kwargs: Any
    ) -> SelectionProfile:
        """根据三档表情夸张预设构建配置，并自动填入对应的连续偏好值。"""
        parsed_preset = _parse_enum(preset, ExpressionPreset, "expression_preset")
        kwargs.setdefault(
            "expression_preference", EXPRESSION_PRESET_VALUES[parsed_preset]
        )
        return cls(expression_preset=parsed_preset, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 YAML/JSON 的纯字典。"""
        return {
            "expression_preset": self.expression_preset.value,
            "expression_preference": self.expression_preference,
            "expression_sigma": self.expression_sigma,
            "subtitle_mode": self.subtitle_mode.value,
            "subtitle_strict_filter": self.subtitle_strict_filter,
            "subtitle_max_occlusion": self.subtitle_max_occlusion,
            "subject_categories": [cat.value for cat in self.subject_categories],
            "analysis_preset": self.analysis_preset.value,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "dedup_threshold": self.dedup_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionProfile:
        """从字典构建并校验 ``SelectionProfile``。"""
        if not isinstance(data, dict):
            raise ConfigError(
                f"selection 配置节必须为映射字典，实际为 {type(data).__name__}"
            )

        allowed = {
            "expression_preset",
            "expression_preference",
            "expression_sigma",
            "subtitle_mode",
            "subtitle_strict_filter",
            "subtitle_max_occlusion",
            "subject_categories",
            "analysis_preset",
            "start_sec",
            "end_sec",
            "dedup_threshold",
        }
        _check_unknown_keys(data, allowed, "selection")

        normalized = dict(data)
        # 若仅指定了 expression_preset 而未显式覆盖连续滑杆值，自动联动预设基准值
        if (
            "expression_preset" in normalized
            and "expression_preference" not in normalized
        ):
            preset = _parse_enum(
                normalized["expression_preset"], ExpressionPreset, "expression_preset"
            )
            normalized["expression_preference"] = EXPRESSION_PRESET_VALUES[preset]

        return cls(**normalized)


@dataclass
class MediaExportProfile:
    """静态图与动态图裁剪及编码输出配置。

    Attributes:
        image_format: 静态图默认格式（默认 png）。
        image_max_width: 静态图最大宽度（像素）。
        image_max_height: 静态图最大高度（像素）。
        image_quality: 有损静态图格式质量（1~100）。
        animated_format: 动态图默认格式（默认 gif）。
        gif_crop_mode: GIF 三层裁剪输出画布策略（默认运动完整优先）。
        crop_padding_ratio: 从 MotionEnvelope 扩展到 CropRegion 的留白边距比例。
        padding_fill_mode: 严格比例模式下的补边方式（blur/solid/transparent）。
        gif_max_width: 动态图最大宽度（像素）。
        gif_max_height: 动态图最大高度（像素）。
        gif_fps: 动态图帧率（1~60）。
        gif_max_duration_sec: 单个动态表情包最大时长（秒）。
        gif_max_size_mb: 动态图目标文件大小预算上限（MB）。
    """

    image_format: ImageFormat = ImageFormat.PNG
    image_max_width: int = 1024
    image_max_height: int = 1024
    image_quality: int = 92
    image_aspect_ratio: str | None = None
    animated_format: AnimatedFormat = AnimatedFormat.GIF
    gif_crop_mode: GifCropMode = GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO
    crop_padding_ratio: float = 0.12
    padding_fill_mode: PaddingFillMode = PaddingFillMode.BLUR
    gif_max_width: int = 640
    gif_max_height: int = 640
    gif_fps: int = 15
    gif_max_duration_sec: float = 4.0
    gif_max_size_mb: float | None = None

    def __post_init__(self) -> None:
        self.image_format = _parse_enum(
            self.image_format, ImageFormat, "image_format"
        )
        self.image_max_width = _validate_int(
            self.image_max_width, "image_max_width", min_val=64, max_val=8192
        )
        self.image_max_height = _validate_int(
            self.image_max_height, "image_max_height", min_val=64, max_val=8192
        )
        self.image_quality = _validate_int(
            self.image_quality, "image_quality", min_val=1, max_val=100
        )
        if self.image_aspect_ratio is not None:
            if not isinstance(self.image_aspect_ratio, str) or not self.image_aspect_ratio.strip():
                raise ConfigError("字段 image_aspect_ratio 必须为非空比例字符串（如 '1:1'、'4:3'）")
            normalized_ar = self.image_aspect_ratio.strip().replace("：", ":")
            if ":" in normalized_ar:
                parts = normalized_ar.split(":")
                if len(parts) != 2:
                    raise ConfigError(f"字段 image_aspect_ratio 格式无效: {self.image_aspect_ratio!r}")
                try:
                    w_val, h_val = float(parts[0]), float(parts[1])
                except ValueError as exc:
                    raise ConfigError(f"字段 image_aspect_ratio 数值无效: {self.image_aspect_ratio!r}") from exc
                if not (math.isfinite(w_val) and math.isfinite(h_val)) or w_val <= 0 or h_val <= 0:
                    raise ConfigError(f"字段 image_aspect_ratio 分子分母必须大于 0: {self.image_aspect_ratio!r}")
                ratio_val = w_val / h_val
            else:
                try:
                    ratio_val = float(normalized_ar)
                except ValueError as exc:
                    raise ConfigError(f"字段 image_aspect_ratio 无法解析: {self.image_aspect_ratio!r}") from exc
                if not math.isfinite(ratio_val) or ratio_val <= 0:
                    raise ConfigError(f"字段 image_aspect_ratio 必须大于 0: {self.image_aspect_ratio!r}")
            if ratio_val < 0.1 or ratio_val > 10.0:
                raise ConfigError(f"字段 image_aspect_ratio 超出合理范围 [0.1, 10.0]: {self.image_aspect_ratio!r}")
            self.image_aspect_ratio = normalized_ar
        self.animated_format = _parse_enum(
            self.animated_format, AnimatedFormat, "animated_format"
        )
        self.gif_crop_mode = _parse_enum(
            self.gif_crop_mode, GifCropMode, "gif_crop_mode"
        )
        self.crop_padding_ratio = _validate_float(
            self.crop_padding_ratio, "crop_padding_ratio", min_val=0.0, max_val=2.0
        )
        self.padding_fill_mode = _parse_enum(
            self.padding_fill_mode, PaddingFillMode, "padding_fill_mode"
        )
        self.gif_max_width = _validate_int(
            self.gif_max_width, "gif_max_width", min_val=64, max_val=4096
        )
        self.gif_max_height = _validate_int(
            self.gif_max_height, "gif_max_height", min_val=64, max_val=4096
        )
        self.gif_fps = _validate_int(self.gif_fps, "gif_fps", min_val=1, max_val=60)
        self.gif_max_duration_sec = _validate_float(
            self.gif_max_duration_sec,
            "gif_max_duration_sec",
            min_val=0.2,
            max_val=30.0,
        )
        if self.gif_max_size_mb is not None:
            self.gif_max_size_mb = _validate_float(
                self.gif_max_size_mb,
                "gif_max_size_mb",
                min_val=0.0,
                max_val=100.0,
                inclusive_min=False,
            )

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 YAML/JSON 的纯字典。"""
        return {
            "image_format": self.image_format.value,
            "image_max_width": self.image_max_width,
            "image_max_height": self.image_max_height,
            "image_quality": self.image_quality,
            "image_aspect_ratio": self.image_aspect_ratio,
            "animated_format": self.animated_format.value,
            "gif_crop_mode": self.gif_crop_mode.value,
            "crop_padding_ratio": self.crop_padding_ratio,
            "padding_fill_mode": self.padding_fill_mode.value,
            "gif_max_width": self.gif_max_width,
            "gif_max_height": self.gif_max_height,
            "gif_fps": self.gif_fps,
            "gif_max_duration_sec": self.gif_max_duration_sec,
            "gif_max_size_mb": self.gif_max_size_mb,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MediaExportProfile:
        """从字典构建并校验 ``MediaExportProfile``。"""
        if not isinstance(data, dict):
            raise ConfigError(
                f"export 配置节必须为映射字典，实际为 {type(data).__name__}"
            )

        allowed = {
            "image_format",
            "image_max_width",
            "image_max_height",
            "image_quality",
            "image_aspect_ratio",
            "animated_format",
            "gif_crop_mode",
            "crop_padding_ratio",
            "padding_fill_mode",
            "gif_max_width",
            "gif_max_height",
            "gif_fps",
            "gif_max_duration_sec",
            "gif_max_size_mb",
        }
        _check_unknown_keys(data, allowed, "export")
        return cls(**data)


@dataclass
class AppConfig:
    """应用程序顶层总配置，聚合筛选偏好、导出策略与运行环境设置。"""

    selection: SelectionProfile = field(default_factory=SelectionProfile)
    export: MediaExportProfile = field(default_factory=MediaExportProfile)
    device_preference: DevicePreference = DevicePreference.AUTO
    log_level: str = "INFO"
    output_dir: str = "output"

    def __post_init__(self) -> None:
        if not isinstance(self.selection, SelectionProfile):
            raise ConfigError("selection 必须为 SelectionProfile 实例")
        if not isinstance(self.export, MediaExportProfile):
            raise ConfigError("export 必须为 MediaExportProfile 实例")
        self.device_preference = _parse_enum(
            self.device_preference, DevicePreference, "device_preference"
        )
        if not isinstance(self.log_level, str):
            raise ConfigError(
                f"字段 log_level 必须为字符串，实际为 {type(self.log_level).__name__}"
            )
        parse_log_level(self.log_level)
        self.log_level = self.log_level.strip().upper()
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ConfigError("字段 output_dir 必须为非空路径字符串")
        self.output_dir = self.output_dir.strip()

    def to_dict(self) -> dict[str, Any]:
        """将总配置转换为可持久化的嵌套字典。"""
        return {
            "selection": self.selection.to_dict(),
            "export": self.export.to_dict(),
            "device_preference": self.device_preference.value,
            "log_level": self.log_level,
            "output_dir": self.output_dir,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        """从嵌套字典构建并校验 ``AppConfig``。"""
        if not isinstance(data, dict):
            raise ConfigError(
                f"顶层配置必须为映射字典，实际为 {type(data).__name__}"
            )

        allowed = {
            "selection",
            "export",
            "device_preference",
            "log_level",
            "output_dir",
        }
        _check_unknown_keys(data, allowed, "root")

        selection_data = data.get("selection")
        export_data = data.get("export")

        selection = (
            SelectionProfile.from_dict(selection_data)
            if selection_data is not None
            else SelectionProfile()
        )
        export = (
            MediaExportProfile.from_dict(export_data)
            if export_data is not None
            else MediaExportProfile()
        )

        kwargs: dict[str, Any] = {
            "selection": selection,
            "export": export,
        }
        for key in ("device_preference", "log_level", "output_dir"):
            if key in data:
                kwargs[key] = data[key]

        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        """从 YAML 文件加载并校验配置。

        Args:
            path: YAML 配置文件路径。

        Returns:
            AppConfig: 校验通过的配置对象。

        Raises:
            ConfigError: 文件不存在、读取失败、YAML 语法错误或字段非法时抛出。
        """
        config_path = Path(path)
        try:
            content = config_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"无法读取配置文件 {config_path}: {exc}") from exc

        try:
            loaded = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ConfigError(f"配置文件 YAML 语法错误 ({config_path}): {exc}") from exc

        if loaded is None:
            return cls()
        if not isinstance(loaded, dict):
            raise ConfigError(
                f"配置文件 {config_path} 顶层必须为 YAML 映射对象，实际为 {type(loaded).__name__}"
            )
        return cls.from_dict(loaded)

    def to_yaml(self, path: str | Path) -> Path:
        """将当前配置写入 YAML 文件。

        Args:
            path: 目标保存路径（若父目录不存在将自动创建）。

        Returns:
            Path: 实际写入的文件路径。

        Raises:
            ConfigError: 写入磁盘失败时抛出。
        """
        target_path = Path(path)
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = yaml.safe_dump(
                self.to_dict(),
                allow_unicode=True,
                sort_keys=False,
            )
            target_path.write_text(serialized, encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"无法写入配置文件 {target_path}: {exc}") from exc
        return target_path
