"""Phase 5A PySide6 桌面主窗口无头冒烟测试（安装 PySide6 时自动运行，未装 gui 组时优雅跳过）。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# 无头测试环境强制使用 Qt offscreen 平台插件，避免依赖物理显示器
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PySide6.QtCore")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from anime_meme.core.anime_ai import BUILTIN_MODELS  # noqa: E402
from anime_meme.core.config import (  # noqa: E402
    ExpressionPreset,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.ffmpeg_utils import set_configured_ffmpeg_path  # noqa: E402
from anime_meme.core.progress import ProgressEvent, TaskControl  # noqa: E402
from anime_meme.core.subtitle import EmbeddedSubtitleStreamInfo  # noqa: E402
from anime_meme.core.updater import UpdateCheckResult  # noqa: E402
from anime_meme.core.user_settings import SETTINGS_PATH_ENV, load_user_settings  # noqa: E402
from anime_meme.storage import AssetKind, LibraryStore  # noqa: E402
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

        # 3. 验证未检测到字幕时字幕筛选栏变灰不可点，且下拉框视觉上也默认显示「不限制字幕」
        assert tab._sub_mode_combo.isEnabled() is False
        assert SubtitleMode(tab._sub_mode_combo.currentData()) is SubtitleMode.UNLIMITED
        assert tab._burn_sub_cb.isEnabled() is False
        assert tab.build_task_spec().subtitle_mode is SubtitleMode.UNLIMITED

        # 探测到内嵌软字幕轨后字幕栏自动恢复可点并切回默认「特殊吐槽字幕优先」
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
        assert SubtitleMode(tab._sub_mode_combo.currentData()) is SubtitleMode.SPECIAL_PRIORITY
        assert tab._burn_sub_cb.isEnabled() is True

        # 4. 切换 GIF 模式：隐藏风景复选框，仅保留人物+动物，「全部」仅联动人物+动物，且支持设定动图高宽比与留白
        assert tab._cb_scenery.isHidden() is False
        tab._mode_gif_rb.setChecked(True)
        assert tab._cb_scenery.isHidden() is True
        assert tab._cb_scenery.isChecked() is False
        assert tab._cb_human.isChecked() is True
        assert tab._cb_animal.isChecked() is True
        assert tab._cb_all.isChecked() is True
        tab._gif_ratio_combo.setCurrentText("1:1")
        tab._gif_padding_spin.setValue(0.25)
        spec = tab.build_task_spec()
        assert spec.mode is ExtractMode.ANIMATED_GIF
        assert spec.subjects == (SubjectCategory.HUMAN, SubjectCategory.ANIMAL)
        assert spec.aspect_ratio == "1:1"
        assert spec.crop_padding == pytest.approx(0.25)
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
        assert cleared_gif.aspect_ratio == ""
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

        # 6. 模型管理页表格应完整列出所有 4 个内置 ONNX 模型，且提取工作台支持真实百分比进度条与 ETA
        assert window.models_tab._table.rowCount() == len(BUILTIN_MODELS)
        assert window.library_tab is not None
        tab._on_extract_progress(
            ProgressEvent(
                stage="ai_analyze",
                stage_label="AI 主体与表情微批分析",
                current=4,
                total=10,
                overall_percent=64.0,
                elapsed_sec=3.2,
                eta_sec=12.0,
                message="微批分析 4/10",
            )
        )
        assert tab._progress.value() == 64
        assert "约 12 秒" in tab._status_label.text()

        # 7. 验证提取工作台「暂停 / 继续」与「停止」按钮联动
        assert tab._pause_btn.isEnabled() is False
        assert tab._stop_btn.isEnabled() is False
        ctrl = TaskControl()
        tab._extract_control = ctrl
        tab._set_running(True, "运行中...")
        assert tab._pause_btn.isEnabled() is True
        assert tab._stop_btn.isEnabled() is True
        assert tab.toggle_pause_extract() is True
        assert tab._pause_btn.text() == "继续"
        assert ctrl.is_paused is True
        assert tab.toggle_pause_extract() is False
        assert tab._pause_btn.text() == "暂停"
        assert ctrl.is_paused is False
        assert tab.stop_extract() is True
        assert ctrl.is_cancelled is True
        assert tab._stop_btn.isEnabled() is False
        tab._set_running(False, "就绪")
    finally:
        window.close()
        app.processEvents()


def test_library_tab_and_custom_ffmpeg_ui_offscreen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 Phase 5B 素材库浏览、动静切换预览、角色筛选、秒级重裁规格与自定义 FFmpeg 设置栏。"""
    settings_file = tmp_path / "ui_settings.json"
    monkeypatch.setenv(SETTINGS_PATH_ENV, str(settings_file))
    set_configured_ffmpeg_path(None)

    # 准备 1 张静态 PNG、1 张双帧 GIF 与对应 SQLite 素材库
    img_path = tmp_path / "shot_01.png"
    Image.fromarray(np.full((80, 120, 3), (200, 220, 240), dtype=np.uint8)).save(img_path)
    gif_path = tmp_path / "clip_01.gif"
    f1 = Image.fromarray(np.full((80, 120, 3), (180, 210, 230), dtype=np.uint8))
    f2 = Image.fromarray(np.full((80, 120, 3), (230, 200, 190), dtype=np.uint8))
    f1.save(gif_path, save_all=True, append_images=[f2], duration=120, loop=0)

    db_path = tmp_path / "ui_lib.db"
    with LibraryStore(db_path) as store:
        store.import_manifest_dict(
            {
                "source_video": str(tmp_path / "demo.mkv"),
                "video": {"width": 120, "height": 80, "fps": 24.0, "duration_sec": 10.0},
                "items": [
                    {
                        "file_name": img_path.name,
                        "file_path": str(img_path),
                        "format": "png",
                        "width": 120,
                        "height": 80,
                        "file_size_bytes": img_path.stat().st_size,
                        "scene_index": 0,
                        "frame_index": 10,
                        "timestamp_sec": 1.0,
                        "subject": {
                            "primary_subject": "human",
                            "matched_subjects": ["human"],
                            "has_front_face": True,
                            "front_face_score": 0.9,
                        },
                        "expression": {"intensity": 0.2, "primary_emotion": "calm"},
                        "subtitle": {
                            "presence": {"has_subtitle": True},
                            "semantic": {"text": "好困啊"},
                            "combined_score": 0.8,
                        },
                    }
                ],
            }
        )
        store.import_manifest_dict(
            {
                "source_video": str(tmp_path / "demo.mkv"),
                "video": {"width": 120, "height": 80, "fps": 24.0, "duration_sec": 10.0},
                "items": [
                    {
                        "file_name": gif_path.name,
                        "file_path": str(gif_path),
                        "format": "gif",
                        "width": 120,
                        "height": 80,
                        "file_size_bytes": gif_path.stat().st_size,
                        "scene_index": 1,
                        "start_sec": 2.0,
                        "end_sec": 3.5,
                        "duration_sec": 1.5,
                        "fps": 12.0,
                        "frame_count": 2,
                        "subject": {
                            "primary_subject": "human",
                            "matched_subjects": ["human"],
                        },
                    }
                ],
            }
        )
        store.upsert_character("char_001", "坂本博士")
        for rec in store.query_assets():
            if rec.kind is AssetKind.IMAGE:
                store.assign_asset_character(rec.asset_id, "char_001")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow()
    try:
        lib = window.library_tab
        lib.set_db_path(str(db_path), auto_refresh=True)

        # 应加载全部 2 条素材与 1 位角色
        assert lib._grid.count() == 2
        assert lib._char_list.count() == 1
        assert "坂本博士" in lib._detail_box.toPlainText()

        # 选中第 2 条动图，应自动切换秒级重裁面板为动图模式并启动 QMovie 预览
        lib._grid.setCurrentRow(1)
        assert lib._reproc_gif_widget.isHidden() is False
        assert lib._reproc_static_widget.isHidden() is True
        reproc_spec = lib.build_reprocess_spec()
        assert reproc_spec.gif_fps == 12

        # 点击角色列表中「坂本博士」后，网格应自动过滤为 1 条静图，且角色列表仍保持选中高亮不丢失
        lib._on_character_item_clicked(lib._char_list.item(0))
        assert lib._grid.count() == 1
        assert lib._reproc_static_widget.isHidden() is False
        assert lib._selected_character_id() == "char_001"
        assert lib._char_list.currentItem() is not None
        assert lib._char_list.currentItem().data(QtCore.Qt.ItemDataRole.UserRole) == "char_001"

        # 删除不准确的角色分组后，自动恢复查看全部 2 条素材且原图文件仍在
        unassigned = lib.delete_character_by_id("char_001")
        assert unassigned == 1
        assert lib._char_list.count() == 0
        assert lib._grid.count() == 2
        assert img_path.exists()

        # 验证「合并聚类」选择模式：单击勾选第 1 位 + Shift 连选第 3 位自动全勾 3 位并一次确认合并
        with LibraryStore(db_path) as store:
            store.upsert_character("char_a", "聚类A")
            store.upsert_character("char_b", "聚类B")
            store.upsert_character("char_c", "聚类C")
            rows = store.query_assets()
            store.assign_asset_character(rows[0].asset_id, "char_a")
            store.assign_asset_character(rows[1].asset_id, "char_c")
        lib.refresh_library()
        assert lib._char_list.count() == 3

        assert lib.enter_merge_mode() is True
        assert lib._merge_bar.isHidden() is False
        assert lib._confirm_merge_btn.isEnabled() is False

        # 单击第 0 行（char_a）自动勾选并预览静图；Shift+单击第 1 行（char_c）自动预览其第一个 GIF；再 Shift+单击第 2 行（char_b）全勾 3 位
        lib.handle_merge_row_click(0, shift_held=False)
        assert len(lib._merge_checked_ids) == 1
        assert lib._confirm_merge_btn.isEnabled() is False
        assert lib._preview_source_path == img_path.resolve()

        lib.handle_merge_row_click(1, shift_held=True)
        assert len(lib._merge_checked_ids) == 2
        assert lib._confirm_merge_btn.isEnabled() is True
        # char_c 下有 clip_01.gif，右侧预览应立即切到该聚类的第一个 GIF
        assert lib._preview_source_path == gif_path.resolve()

        lib.handle_merge_row_click(2, shift_held=True)
        assert len(lib._merge_checked_ids) == 3

        # 确认合并后：仅剩 1 位目标角色、2 条素材均归于该角色、且自动退出选择模式
        merged_cnt, migrated_cnt = lib.confirm_merge_checked_characters("char_a")
        assert merged_cnt == 2
        assert migrated_cnt == 1
        assert lib._merge_mode is False
        assert lib._merge_bar.isHidden() is True
        assert lib._char_list.count() == 1
        assert lib._selected_character_id() == "char_a"

        # 重置筛选保持 2 条
        lib.reset_filters()
        assert lib._grid.count() == 2

        # 验证环境页自定义 FFmpeg 路径栏：无效路径拦截 + 模型目录跨标签同步
        ok_bad, msg_bad = window.models_tab.apply_ffmpeg_path(
            str(tmp_path / "missing_ffmpeg.exe"), persist=True
        )
        assert ok_bad is False
        assert "不存在" in msg_bad

        custom_models = tmp_path / "shared_models"
        window.models_tab._models_dir_edit.setText(str(custom_models))
        window.models_tab._on_models_dir_edited()
        assert window.extract_tab._models_dir == str(custom_models)
        assert window.library_tab._models_dir == str(custom_models)

        # 验证第 4 标签页「帮助与关于」：自动检查更新开关持久化与新版本结果展示
        help_tab = window.help_tab
        assert window._tabs.count() == 4
        assert help_tab._auto_update_cb.isChecked() is False
        help_tab._auto_update_cb.setChecked(True)
        assert load_user_settings().auto_check_updates is True
        help_tab.apply_update_result(
            UpdateCheckResult(
                status="update_available",
                current_version="0.1.0",
                latest_version="0.2.0",
                release_name="v0.2.0",
                release_url="https://github.com/RealRoller233/anime-meme-studio/releases/tag/v0.2.0",
                release_notes="修复并优化性能",
                published_at="2026-12-27",
                asset_names=("anime-meme-studio-0.2.0-windows-x64-portable.zip",),
                message="发现新版本 v0.2.0",
            ),
            silent=True,
        )
        assert help_tab._release_notes_box.isHidden() is False
        assert "v0.2.0" in help_tab._release_notes_box.toPlainText()
    finally:
        set_configured_ffmpeg_path(None)
        window.close()
        app.processEvents()
