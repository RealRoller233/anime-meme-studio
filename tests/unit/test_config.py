"""核心配置模型（config.py）与架构红线的单元测试。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from anime_meme.core.config import (
    EXPRESSION_PRESET_VALUES,
    AnimatedFormat,
    AppConfig,
    DevicePreference,
    ExpressionPreset,
    GifCropMode,
    ImageFormat,
    MediaExportProfile,
    PaddingFillMode,
    SelectionProfile,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.exceptions import ConfigError


def test_default_config_matches_four_product_constraints() -> None:
    """验证默认配置满足四项不可违背的核心产品约束。"""
    cfg = AppConfig()

    # 1. 表情夸张度默认均衡档 0.50
    assert cfg.selection.expression_preset is ExpressionPreset.MEDIUM
    assert cfg.selection.expression_preference == pytest.approx(0.50)

    # 2. 字幕筛选默认特殊字幕优先且关闭严格剔除（软排序防 0 输出）
    assert cfg.selection.subtitle_mode is SubtitleMode.SPECIAL_PRIORITY
    assert cfg.selection.subtitle_strict_filter is False

    # 3. 主体类别支持多选，默认启用人物
    assert cfg.selection.subject_categories == (SubjectCategory.HUMAN,)
    assert cfg.selection.includes_subject(SubjectCategory.HUMAN) is True
    assert cfg.selection.includes_subject(SubjectCategory.SCENERY) is False

    # 4. GIF 三层动态裁剪默认运动完整优先，静态默认 PNG、动态默认 GIF
    assert cfg.export.image_format is ImageFormat.PNG
    assert cfg.export.animated_format is AnimatedFormat.GIF
    assert cfg.export.gif_crop_mode is GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO
    assert cfg.export.padding_fill_mode is PaddingFillMode.BLUR
    assert cfg.device_preference is DevicePreference.AUTO


def test_expression_preset_mapping_and_custom_slider() -> None:
    """验证三档快捷预设映射，以及显式连续滑杆可覆盖基准值。"""
    calm = SelectionProfile.from_expression_preset(ExpressionPreset.LOW)
    assert calm.expression_preference == pytest.approx(
        EXPRESSION_PRESET_VALUES[ExpressionPreset.LOW]
    )

    from_dict_high = SelectionProfile.from_dict({"expression_preset": "high"})
    assert from_dict_high.expression_preference == pytest.approx(0.85)

    custom_slider = SelectionProfile.from_dict(
        {"expression_preset": "low", "expression_preference": 0.22}
    )
    assert custom_slider.expression_preset is ExpressionPreset.LOW
    assert custom_slider.expression_preference == pytest.approx(0.22)


def test_subject_categories_multiselect_and_all_semantics() -> None:
    """验证主体类别多选去重以及 all 展开语义。"""
    multi = SelectionProfile(
        subject_categories=("human", "animal", "human")  # type: ignore[arg-type]
    )
    assert multi.subject_categories == (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
    assert multi.includes_subject("animal") is True
    assert multi.includes_subject("scenery") is False

    all_profile = SelectionProfile(subject_categories=(SubjectCategory.ALL,))
    assert all_profile.resolved_subject_categories == (
        SubjectCategory.HUMAN,
        SubjectCategory.ANIMAL,
        SubjectCategory.SCENERY,
    )
    assert all_profile.includes_subject(SubjectCategory.SCENERY) is True
    assert all_profile.includes_subject(SubjectCategory.ALL) is True


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"expression_preference": 1.2},
        {"expression_preference": -0.1},
        {"expression_preference": True},
        {"expression_sigma": 0.0},
        {"subtitle_mode": "invalid_mode"},
        {"subtitle_strict_filter": "yes"},
        {"subject_categories": ()},
        {"subject_categories": "human"},
        {"start_sec": 10.0, "end_sec": 5.0},
        {"dedup_threshold": float("nan")},
    ],
)
def test_selection_profile_rejects_invalid_values(bad_kwargs: dict[str, object]) -> None:
    """SelectionProfile 对越界、错误类型和非法枚举应抛出 ConfigError。"""
    with pytest.raises(ConfigError):
        SelectionProfile(**bad_kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"image_format": "bmp"},
        {"image_max_width": 32},
        {"image_quality": 101},
        {"gif_crop_mode": "center_only"},
        {"crop_padding_ratio": 2.5},
        {"image_aspect_ratio": "0:1"},
        {"image_aspect_ratio": "bad_ratio"},
        {"gif_fps": 0},
        {"gif_max_duration_sec": 0.1},
        {"gif_max_size_mb": 0.0},
    ],
)
def test_media_export_profile_rejects_invalid_values(
    bad_kwargs: dict[str, object],
) -> None:
    """MediaExportProfile 对非法输出参数应抛出 ConfigError。"""
    with pytest.raises(ConfigError):
        MediaExportProfile(**bad_kwargs)  # type: ignore[arg-type]


def test_app_config_yaml_roundtrip(tmp_path: Path) -> None:
    """验证 AppConfig 写入 YAML 后再加载，内容完全一致。"""
    original = AppConfig(
        selection=SelectionProfile(
            expression_preset=ExpressionPreset.LOW,
            expression_preference=0.18,
            subtitle_mode=SubtitleMode.NO_SUBTITLE_PRIORITY,
            subtitle_strict_filter=True,
            subject_categories=(SubjectCategory.HUMAN, SubjectCategory.SCENERY),
            start_sec=12.5,
            end_sec=45.0,
        ),
        export=MediaExportProfile(
            image_format=ImageFormat.WEBP,
            gif_crop_mode=GifCropMode.STRICT_RATIO_WITH_PADDING,
            padding_fill_mode=PaddingFillMode.SOLID,
            gif_fps=15,
            gif_max_size_mb=3.5,
        ),
        device_preference=DevicePreference.CUDA,
        log_level="DEBUG",
        output_dir="custom_out",
    )

    yaml_path = tmp_path / "config.yaml"
    original.to_yaml(yaml_path)
    reloaded = AppConfig.from_yaml(yaml_path)

    assert reloaded == original


def test_default_config_yaml_template_matches_code_defaults() -> None:
    """验证仓库中的 configs/default_config.yaml 可正常加载且与代码默认值一致。"""
    repo_root = Path(__file__).resolve().parents[2]
    default_yaml = repo_root / "configs" / "default_config.yaml"

    loaded = AppConfig.from_yaml(default_yaml)
    assert loaded == AppConfig()


def test_from_yaml_and_from_dict_error_handling(tmp_path: Path) -> None:
    """验证未知配置键、缺失文件及损坏 YAML 均抛出 ConfigError。"""
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"unknown_top_key": 123})

    with pytest.raises(ConfigError):
        AppConfig.from_dict({"selection": {"typo_field": 1}})

    with pytest.raises(ConfigError):
        AppConfig.from_yaml(tmp_path / "not_exists.yaml")

    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("selection:\n  expression_preset: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        AppConfig.from_yaml(broken_yaml)


def test_core_package_never_imports_pyside6() -> None:
    """架构红线守卫：src/anime_meme/core/ 下任何模块均严禁导入 PySide6。"""
    repo_root = Path(__file__).resolve().parents[2]
    core_dir = repo_root / "src" / "anime_meme" / "core"

    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"{py_file} 导入了 PySide6"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), f"{py_file} 导入了 PySide6"
