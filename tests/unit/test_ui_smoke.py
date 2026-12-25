"""Phase 5A PySide6 桌面主窗口无头冒烟测试（安装 PySide6 时自动运行，未装 gui 组时优雅跳过）。"""

from __future__ import annotations

import os

import pytest

# 无头测试环境强制使用 Qt offscreen 平台插件，避免依赖物理显示器
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from anime_meme.core.anime_ai import BUILTIN_MODELS  # noqa: E402
from anime_meme.core.config import ExpressionPreset, SubjectCategory  # noqa: E402
from anime_meme.ui.main_window import MainWindow  # noqa: E402
from anime_meme.ui.state import ExtractMode  # noqa: E402


def test_main_window_and_tabs_offscreen_smoke() -> None:
    """验证 MainWindow、视频提取工作台与模型管理页可正常构建并响应核心控件联动。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow()
    try:
        assert "Anime Meme Studio" in window.windowTitle()

        # 1. 验证表情夸张度三档按钮与连续滑杆联动
        window.extract_tab._apply_expr_preset(ExpressionPreset.LOW)
        assert window.extract_tab._expr_slider.value() == 15
        window.extract_tab._apply_expr_preset(ExpressionPreset.HIGH)
        assert window.extract_tab._expr_slider.value() == 85

        # 2. 切换 GIF 模式自动联动人物+动物统一主体，并生成匹配规格
        window.extract_tab._mode_gif_rb.setChecked(True)
        spec = window.extract_tab.build_task_spec()
        assert spec.mode is ExtractMode.ANIMATED_GIF
        assert SubjectCategory.HUMAN in spec.subjects
        assert SubjectCategory.ANIMAL in spec.subjects
        assert spec.expression_preference == pytest.approx(0.85)

        # 3. 模型管理页表格应完整列出所有 4 个内置 ONNX 模型
        assert window.models_tab._table.rowCount() == len(BUILTIN_MODELS)
    finally:
        window.close()
        app.processEvents()
