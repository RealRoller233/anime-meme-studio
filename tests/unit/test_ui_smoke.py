"""Phase 5A PySide6 桌面主窗口无头冒烟测试（安装 PySide6 时自动运行，未装 gui 组时优雅跳过）。"""

from __future__ import annotations

import os

import pytest

# 无头测试环境强制使用 Qt offscreen 平台插件，避免依赖物理显示器
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from anime_meme.core.anime_ai import BUILTIN_MODELS  # noqa: E402
from anime_meme.core.config import (  # noqa: E402
    ExpressionPreset,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.subtitle import EmbeddedSubtitleStreamInfo  # noqa: E402
from anime_meme.ui.main_window import MainWindow  # noqa: E402
from anime_meme.ui.state import ExtractMode  # noqa: E402


def test_main_window_and_tabs_offscreen_smoke() -> None:
    """验证 MainWindow、视频提取工作台四项交互优化与模型管理页可正常构建并响应联动。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow()
    try:
        assert "Anime Meme Studio" in window.windowTitle()
        tab = window.extract_tab

        # 1. 验证勾选「全部」自动联动人物/动物/风景三项，取消任一项则自动取消「全部」
        tab._cb_all.setChecked(True)
        assert tab._cb_human.isChecked() is True
        assert tab._cb_animal.isChecked() is True
        assert tab._cb_scenery.isChecked() is True
        tab._cb_scenery.setChecked(False)
        assert tab._cb_all.isChecked() is False
        tab._cb_scenery.setChecked(True)
        assert tab._cb_all.isChecked() is True

        # 2. 验证表情夸张度「不区分」与三档滑杆联动
        tab._apply_expr_preset(ExpressionPreset.UNLIMITED)
        assert tab._expr_slider.isEnabled() is False
        assert tab.build_task_spec().expression_preset is ExpressionPreset.UNLIMITED

        tab._apply_expr_preset(ExpressionPreset.LOW)
        assert tab._expr_slider.isEnabled() is True
        assert tab._expr_slider.value() == 15
        tab._apply_expr_preset(ExpressionPreset.HIGH)
        assert tab._expr_slider.value() == 85

        # 3. 验证未检测到字幕时字幕筛选栏变灰不可点且默认按无字幕情形处理
        assert tab._sub_mode_combo.isEnabled() is False
        assert tab._burn_sub_cb.isEnabled() is False
        assert tab.build_task_spec().subtitle_mode is SubtitleMode.UNLIMITED

        # 探测到内嵌软字幕轨后字幕栏自动恢复可点
        tab._on_subtitles_probed(
            (
                [
                    EmbeddedSubtitleStreamInfo(
                        stream_index=0,
                        codec="ass",
                        is_text=True,
                        language="chi",
                        title="简体中文",
                    )
                ],
                None,
            )
        )
        assert tab._sub_mode_combo.isEnabled() is True
        assert tab._burn_sub_cb.isEnabled() is True

        # 4. 切换 GIF 模式：隐藏风景复选框，仅保留人物+动物，「全部」仅联动人物+动物
        assert tab._cb_scenery.isHidden() is False
        tab._mode_gif_rb.setChecked(True)
        assert tab._cb_scenery.isHidden() is True
        assert tab._cb_scenery.isChecked() is False
        assert tab._cb_human.isChecked() is True
        assert tab._cb_animal.isChecked() is True
        assert tab._cb_all.isChecked() is True
        spec = tab.build_task_spec()
        assert spec.mode is ExtractMode.ANIMATED_GIF
        assert spec.subjects == (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
        assert spec.expression_preference == pytest.approx(0.85)

        # 动图模式下取消动物后「全部」同步取消，再点「全部」也不会勾上风景
        tab._cb_animal.setChecked(False)
        assert tab._cb_all.isChecked() is False
        assert tab.build_task_spec().subjects == (SubjectCategory.HUMAN,)
        tab._cb_all.setChecked(True)
        assert tab._cb_animal.isChecked() is True
        assert tab._cb_scenery.isChecked() is False

        # 5. 验证「一键清空全部非必选项」：动图模式下仅保留人物+动物，切回静图后恢复风景选项
        tab._video_edit.setText("/tmp/demo.mkv")
        tab._out_dir_edit.setText("/tmp/demo_out")
        tab._start_edit.setText("10")
        tab._max_export_spin.setValue(30)
        tab._crop_subject_cb.setChecked(True)
        tab.reset_optional_fields()

        cleared_gif = tab.build_task_spec()
        assert cleared_gif.video_path == "/tmp/demo.mkv"
        assert cleared_gif.output_dir == "/tmp/demo_out"
        assert cleared_gif.start_sec is None
        assert cleared_gif.max_exports is None
        assert cleared_gif.subjects == (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
        assert cleared_gif.expression_preset is ExpressionPreset.UNLIMITED
        assert cleared_gif.subtitle_mode is SubtitleMode.UNLIMITED
        assert cleared_gif.crop_subject is False
        assert cleared_gif.auto_save_db is False

        # 切回静图模式：风景复选框恢复可见，且清空非必选项后主体验证为 ALL
        tab._mode_image_rb.setChecked(True)
        assert tab._cb_scenery.isHidden() is False
        tab.reset_optional_fields()
        assert tab._cb_scenery.isChecked() is True
        assert tab.build_task_spec().subjects == (SubjectCategory.ALL,)

        # 6. 模型管理页表格应完整列出所有 4 个内置 ONNX 模型
        assert window.models_tab._table.rowCount() == len(BUILTIN_MODELS)
    finally:
        window.close()
        app.processEvents()
