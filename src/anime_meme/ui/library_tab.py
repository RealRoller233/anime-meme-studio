"""PySide6「素材库与角色工作台」标签页（Phase 5B）。

提供可视化缩略图网格浏览、静态图与动态 GIF 实时播放预览、多维组合筛选、
单图/动图秒级重裁预览、CCIP 全库角色聚类/参考图认人/改名合并，以及批量软删除/恢复/导出精选。
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QMovie, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from anime_meme.core.app_paths import (
    get_default_library_db_path,
    resolve_effective_models_dir,
)
from anime_meme.core.config import (
    AnimatedFormat,
    DevicePreference,
    GifCropMode,
    ImageFormat,
)
from anime_meme.core.cropping import CropTargetStrategy
from anime_meme.core.progress import ProgressEvent
from anime_meme.core.scoring import EmotionCategory
from anime_meme.core.user_settings import load_user_settings
from anime_meme.services import CharacterClusteringReport, ReferenceMatchReport
from anime_meme.storage import AssetKind, AssetRecord, CharacterRecord, LibraryStore
from anime_meme.ui.library_state import (
    LibraryFilterState,
    LibrarySnapshot,
    ReprocessAssetSpec,
    ReprocessResult,
    execute_reprocess_asset,
    format_asset_card_caption,
    format_asset_detail_text,
    load_library_snapshot,
    run_library_character_clustering,
    run_library_reference_match,
)
from anime_meme.ui.workers import FunctionWorker, ThumbnailLoaderWorker

_THUMB_W = 136
_THUMB_H = 102
_PREVIEW_W = 360
_PREVIEW_H = 240
_THUMB_CACHE_MAX = 800


class LibraryWorkbenchTab(QWidget):
    """可视化 SQLite 素材库浏览器、秒级重裁与 CCIP 角色工作台。"""

    def __init__(
        self,
        *,
        default_db_path: str | None = None,
        models_dir: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        settings = load_user_settings()
        resolved_db = (
            default_db_path
            if (default_db_path is not None and default_db_path.strip())
            else (settings.last_db_path or str(get_default_library_db_path()))
        )
        self._models_dir = str(
            resolve_effective_models_dir(
                models_dir if (models_dir is not None and models_dir.strip()) else settings.models_dir
            )
        )
        self._active_worker: FunctionWorker | None = None
        self._thumb_worker: ThumbnailLoaderWorker | None = None
        self._thumb_generation: int = 0
        self._preview_movie: QMovie | None = None
        self._preview_source_path: Path | None = None
        self._thumb_cache: OrderedDict[tuple[str, int], QIcon] = OrderedDict()
        self._grid_items_by_id: dict[int, QListWidgetItem] = {}
        self._assets_by_id: dict[int, AssetRecord] = {}
        self._characters: list[CharacterRecord] = []
        self._character_preview_assets: dict[str, AssetRecord] = {}
        self._selected_char_id: str | None = None
        self._merge_mode: bool = False
        self._merge_checked_ids: set[str] = set()
        self._merge_anchor_row: int | None = None
        self._syncing_filters = False

        self._build_ui(resolved_db)
        self._update_reprocess_controls_for_asset(None)
        if Path(resolved_db).is_file():
            self.refresh_library()

    def set_models_dir(self, models_dir: str) -> None:
        """同步来自「环境与模型管理」页的本地模型目录设置。"""
        self._models_dir = str(resolve_effective_models_dir(models_dir))

    # ------------------------------------------------------------------
    # UI 搭建
    # ------------------------------------------------------------------

    def _build_ui(self, default_db_path: str) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # 顶部 1：数据库连接与汇总统计栏
        db_row = QHBoxLayout()
        db_row.addWidget(QLabel("SQLite 素材库:"))
        self._db_edit = QLineEdit(default_db_path)
        self._db_edit.setPlaceholderText("选择已有或新建的 library.db 路径")
        db_row.addWidget(self._db_edit, stretch=2)

        browse_db_btn = QPushButton("选择数据库...")
        browse_db_btn.clicked.connect(self._choose_db_path)
        db_row.addWidget(browse_db_btn)

        self._refresh_btn = QPushButton("刷新素材库")
        self._refresh_btn.clicked.connect(self.refresh_library)
        db_row.addWidget(self._refresh_btn)

        self._stats_label = QLabel("尚未加载素材库（可先在提取工作台勾选入库，或选择已有 .db 文件）")
        db_row.addWidget(self._stats_label, stretch=3)
        root.addLayout(db_row)

        # 顶部 2：多维度组合筛选栏
        filter_group = QGroupBox("多维检索筛选")
        filter_layout = QVBoxLayout(filter_group)
        filter_layout.setSpacing(6)

        f_row1 = QHBoxLayout()
        f_row1.addWidget(QLabel("类型:"))
        self._kind_combo = QComboBox()
        self._kind_combo.addItem("全部类型", None)
        self._kind_combo.addItem("仅静态图", AssetKind.IMAGE)
        self._kind_combo.addItem("仅动图 GIF", AssetKind.GIF)
        f_row1.addWidget(self._kind_combo)

        f_row1.addWidget(QLabel("主体:"))
        self._subject_combo = QComboBox()
        self._subject_combo.addItem("全部主体", "")
        self._subject_combo.addItem("人物 (human)", "human")
        self._subject_combo.addItem("动物 (animal)", "animal")
        self._subject_combo.addItem("风景 (scenery)", "scenery")
        f_row1.addWidget(self._subject_combo)

        f_row1.addWidget(QLabel("情绪:"))
        self._emotion_combo = QComboBox()
        self._emotion_combo.addItem("全部情绪", "")
        for emo in EmotionCategory:
            self._emotion_combo.addItem(emo.value, emo.value)
        f_row1.addWidget(self._emotion_combo)

        self._expr_range_cb = QCheckBox("夸张度区间:")
        self._expr_range_cb.toggled.connect(self._on_expr_range_toggled)
        f_row1.addWidget(self._expr_range_cb)

        self._min_expr_spin = QDoubleSpinBox()
        self._min_expr_spin.setRange(0.0, 1.0)
        self._min_expr_spin.setSingleStep(0.05)
        self._min_expr_spin.setValue(0.0)
        self._min_expr_spin.setEnabled(False)
        f_row1.addWidget(self._min_expr_spin)

        f_row1.addWidget(QLabel("~"))
        self._max_expr_spin = QDoubleSpinBox()
        self._max_expr_spin.setRange(0.0, 1.0)
        self._max_expr_spin.setSingleStep(0.05)
        self._max_expr_spin.setValue(1.0)
        self._max_expr_spin.setEnabled(False)
        f_row1.addWidget(self._max_expr_spin)

        f_row1.addWidget(QLabel("角色:"))
        self._char_filter_combo = QComboBox()
        self._char_filter_combo.addItem("全部角色", "")
        f_row1.addWidget(self._char_filter_combo, stretch=1)
        filter_layout.addLayout(f_row1)

        f_row2 = QHBoxLayout()
        f_row2.addWidget(QLabel("番剧/视频名:"))
        self._video_kw_edit = QLineEdit()
        self._video_kw_edit.setPlaceholderText("按视频文件名关键字筛选")
        f_row2.addWidget(self._video_kw_edit, stretch=1)

        f_row2.addWidget(QLabel("台词字幕:"))
        self._sub_kw_edit = QLineEdit()
        self._sub_kw_edit.setPlaceholderText("按字幕台词关键字搜索")
        f_row2.addWidget(self._sub_kw_edit, stretch=1)

        self._show_deleted_cb = QCheckBox("显示回收站")
        f_row2.addWidget(self._show_deleted_cb)

        self._apply_filter_btn = QPushButton("应用筛选")
        self._apply_filter_btn.clicked.connect(self.refresh_library)
        f_row2.addWidget(self._apply_filter_btn)

        self._reset_filter_btn = QPushButton("重置筛选")
        self._reset_filter_btn.clicked.connect(self.reset_filters)
        f_row2.addWidget(self._reset_filter_btn)
        filter_layout.addLayout(f_row2)
        root.addWidget(filter_group)

        # 中央主区：左缩略图网格 + 右实时预览与操作区
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- 左侧：缩略图网格 ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self._grid = QListWidget()
        self._grid.setViewMode(QListView.ViewMode.IconMode)
        self._grid.setResizeMode(QListView.ResizeMode.Adjust)
        self._grid.setMovement(QListView.Movement.Static)
        self._grid.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self._grid.setIconSize(QSize(_THUMB_W, _THUMB_H))
        self._grid.setGridSize(QSize(_THUMB_W + 24, _THUMB_H + 54))
        self._grid.setWordWrap(True)
        self._grid.setSpacing(6)
        self._grid.currentItemChanged.connect(self._on_grid_selection_changed)
        left_layout.addWidget(self._grid, stretch=1)

        batch_row = QHBoxLayout()
        self._select_all_btn = QPushButton("全选当前")
        self._select_all_btn.clicked.connect(self._grid.selectAll)
        batch_row.addWidget(self._select_all_btn)

        self._export_btn = QPushButton("批量导出精选...")
        self._export_btn.clicked.connect(self._on_export_selected)
        batch_row.addWidget(self._export_btn)

        self._delete_btn = QPushButton("软删除选中")
        self._delete_btn.clicked.connect(self._on_soft_delete_selected)
        batch_row.addWidget(self._delete_btn)

        self._restore_btn = QPushButton("恢复选中")
        self._restore_btn.clicked.connect(self._on_restore_selected)
        batch_row.addWidget(self._restore_btn)
        left_layout.addLayout(batch_row)
        splitter.addWidget(left_panel)

        # --- 右侧：预览 + 详情 + 秒级重裁/角色工作台 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        preview_group = QGroupBox("实时预览（静态高清 / 动态 GIF 循环播放）")
        preview_layout = QVBoxLayout(preview_group)
        self._preview_label = QLabel("在左侧点击任意表情包即可预览")
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_label.setMinimumSize(320, 210)
        self._preview_label.setStyleSheet(
            "QLabel { background-color: #1f232a; color: #cfd6e0; border-radius: 6px; padding: 6px; }"
        )
        preview_layout.addWidget(self._preview_label)

        preview_btn_row = QHBoxLayout()
        self._open_file_dir_btn = QPushButton("打开所在目录")
        self._open_file_dir_btn.setEnabled(False)
        self._open_file_dir_btn.clicked.connect(self._open_current_asset_dir)
        preview_btn_row.addWidget(self._open_file_dir_btn)

        self._restore_orig_preview_btn = QPushButton("看原图/原动图")
        self._restore_orig_preview_btn.setEnabled(False)
        self._restore_orig_preview_btn.clicked.connect(self._restore_original_preview)
        preview_btn_row.addWidget(self._restore_orig_preview_btn)
        preview_btn_row.addStretch()
        preview_layout.addLayout(preview_btn_row)

        self._detail_box = QPlainTextEdit()
        self._detail_box.setReadOnly(True)
        self._detail_box.setMaximumHeight(112)
        self._detail_box.setPlaceholderText("选中素材的来源、分辨率、主体、表情与字幕元数据将显示在此...")
        preview_layout.addWidget(self._detail_box)
        right_layout.addWidget(preview_group)

        # 右侧下方双标签：秒级重裁 / CCIP 角色管理
        self._right_tabs = QTabWidget()
        self._right_tabs.addTab(self._build_reprocess_panel(), "秒级重裁 / 重编")
        self._right_tabs.addTab(self._build_character_panel(), "CCIP 角色聚类与管理")
        right_layout.addWidget(self._right_tabs, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setSizes([580, 440])
        root.addWidget(splitter, stretch=1)

        # 底部任务状态栏
        status_row = QHBoxLayout()
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("%p%")
        self._progress.setTextVisible(True)
        self._progress.setVisible(False)
        self._progress.setMaximumWidth(200)
        status_row.addWidget(self._progress)

        self._status_label = QLabel("就绪。")
        status_row.addWidget(self._status_label, stretch=1)
        root.addLayout(status_row)

    def _build_reprocess_panel(self) -> QWidget:
        panel = QWidget()
        form = QFormLayout(panel)
        form.setSpacing(6)

        self._reproc_mode_label = QLabel("请先选中一条静态图或动图素材")
        form.addRow("当前对象:", self._reproc_mode_label)

        ratio_row = QHBoxLayout()
        self._reproc_ratio_combo = QComboBox()
        self._reproc_ratio_combo.setEditable(True)
        self._reproc_ratio_combo.addItems(["", "1:1", "4:3", "3:4", "16:9"])
        self._reproc_ratio_combo.setPlaceholderText("留空=原比例")
        ratio_row.addWidget(self._reproc_ratio_combo)

        ratio_row.addWidget(QLabel("留白:"))
        self._reproc_padding_spin = QDoubleSpinBox()
        self._reproc_padding_spin.setRange(0.0, 2.0)
        self._reproc_padding_spin.setSingleStep(0.05)
        self._reproc_padding_spin.setValue(0.35)
        ratio_row.addWidget(self._reproc_padding_spin)
        form.addRow("高宽比 / 留白:", ratio_row)

        # 静图专属参数行
        self._reproc_static_widget = QWidget()
        s_row = QHBoxLayout(self._reproc_static_widget)
        s_row.setContentsMargins(0, 0, 0, 0)
        self._reproc_crop_cb = QCheckBox("主体居中裁")
        self._reproc_crop_cb.setChecked(True)
        s_row.addWidget(self._reproc_crop_cb)

        self._reproc_strategy_combo = QComboBox()
        self._reproc_strategy_combo.addItem("主角 (primary)", CropTargetStrategy.PRIMARY)
        self._reproc_strategy_combo.addItem("合框 (union)", CropTargetStrategy.UNION)
        self._reproc_strategy_combo.addItem("第 N 人 (index)", CropTargetStrategy.INDEX)
        s_row.addWidget(self._reproc_strategy_combo)

        self._reproc_img_fmt_combo = QComboBox()
        self._reproc_img_fmt_combo.addItem("原格式", None)
        for fmt in ImageFormat:
            self._reproc_img_fmt_combo.addItem(fmt.value.upper(), fmt)
        s_row.addWidget(self._reproc_img_fmt_combo)
        form.addRow("静图选项:", self._reproc_static_widget)

        # 动图专属参数行
        self._reproc_gif_widget = QWidget()
        g_row = QHBoxLayout(self._reproc_gif_widget)
        g_row.setContentsMargins(0, 0, 0, 0)
        self._reproc_gif_mode_combo = QComboBox()
        self._reproc_gif_mode_combo.addItem(
            "运动完整优先", GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO
        )
        self._reproc_gif_mode_combo.addItem(
            "严格比例+补边", GifCropMode.STRICT_RATIO_WITH_PADDING
        )
        g_row.addWidget(self._reproc_gif_mode_combo)

        g_row.addWidget(QLabel("FPS:"))
        self._reproc_fps_spin = QSpinBox()
        self._reproc_fps_spin.setRange(1, 60)
        self._reproc_fps_spin.setValue(15)
        g_row.addWidget(self._reproc_fps_spin)

        self._reproc_anim_fmt_combo = QComboBox()
        self._reproc_anim_fmt_combo.addItem("原格式", None)
        for afmt in AnimatedFormat:
            self._reproc_anim_fmt_combo.addItem(afmt.value.upper(), afmt)
        g_row.addWidget(self._reproc_anim_fmt_combo)
        form.addRow("动图选项:", self._reproc_gif_widget)

        sub_row = QHBoxLayout()
        self._reproc_burn_cb = QCheckBox("烧录字幕")
        sub_row.addWidget(self._reproc_burn_cb)
        self._reproc_sub_text_edit = QLineEdit()
        self._reproc_sub_text_edit.setPlaceholderText("留空使用库内原台词，或输入自定义配字")
        sub_row.addWidget(self._reproc_sub_text_edit, stretch=1)
        form.addRow("字幕配字:", sub_row)

        act_row = QHBoxLayout()
        self._reproc_update_db_cb = QCheckBox("同步更新库内记录")
        act_row.addWidget(self._reproc_update_db_cb)

        self._reproc_run_btn = QPushButton("秒级重裁并预览")
        self._reproc_run_btn.setEnabled(False)
        self._reproc_run_btn.clicked.connect(self._on_run_reprocess)
        act_row.addWidget(self._reproc_run_btn, stretch=1)
        form.addRow(act_row)
        return panel

    def _build_character_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(6)

        self._char_list = QListWidget()
        self._char_list.setIconSize(QSize(44, 44))
        self._char_list.currentItemChanged.connect(self._on_character_current_changed)
        self._char_list.itemClicked.connect(self._on_character_item_clicked)
        layout.addWidget(self._char_list, stretch=1)

        # 合并聚类多选模式专属确认条（平时隐藏，点击「合并聚类」后自动展开）
        self._merge_bar = QWidget()
        merge_bar_layout = QHBoxLayout(self._merge_bar)
        merge_bar_layout.setContentsMargins(4, 2, 4, 2)
        self._merge_hint_label = QLabel("合并选择模式：已勾选 0 位（单击勾选，Shift+单击连选）")
        merge_bar_layout.addWidget(self._merge_hint_label, stretch=1)

        self._confirm_merge_btn = QPushButton("确认合并")
        self._confirm_merge_btn.setEnabled(False)
        self._confirm_merge_btn.clicked.connect(self._on_confirm_merge_characters)
        merge_bar_layout.addWidget(self._confirm_merge_btn)

        self._cancel_merge_btn = QPushButton("取消合并")
        self._cancel_merge_btn.clicked.connect(self.exit_merge_mode)
        merge_bar_layout.addWidget(self._cancel_merge_btn)
        self._merge_bar.setVisible(False)
        layout.addWidget(self._merge_bar)

        btn_row1 = QHBoxLayout()
        self._cluster_btn = QPushButton("全库自动聚类 (CCIP)")
        self._cluster_btn.clicked.connect(self._on_cluster_characters)
        btn_row1.addWidget(self._cluster_btn)

        self._match_ref_btn = QPushButton("参考图定向认人...")
        self._match_ref_btn.clicked.connect(self._on_match_character_by_ref)
        btn_row1.addWidget(self._match_ref_btn)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self._rename_char_btn = QPushButton("重命名角色...")
        self._rename_char_btn.clicked.connect(self._on_rename_character)
        btn_row2.addWidget(self._rename_char_btn)

        self._merge_char_btn = QPushButton("合并聚类")
        self._merge_char_btn.setToolTip("进入多选合并模式：单击勾选人物，Shift+单击可连选两人之间的全部聚类")
        self._merge_char_btn.clicked.connect(self._on_toggle_merge_mode)
        btn_row2.addWidget(self._merge_char_btn)

        self._show_all_chars_btn = QPushButton("查看全部")
        self._show_all_chars_btn.clicked.connect(self._clear_character_filter)
        btn_row2.addWidget(self._show_all_chars_btn)
        layout.addLayout(btn_row2)

        btn_row3 = QHBoxLayout()
        self._delete_char_btn = QPushButton("删除选中角色")
        self._delete_char_btn.setToolTip("仅删除该角色分组并解除归属，不会删除任何表情包原图/动图")
        self._delete_char_btn.clicked.connect(self._on_delete_character)
        btn_row3.addWidget(self._delete_char_btn)

        self._unassign_assets_btn = QPushButton("移出选中素材")
        self._unassign_assets_btn.setToolTip("将左侧网格中选中的误分素材从当前角色移出（变回未归类）")
        self._unassign_assets_btn.clicked.connect(self._on_unassign_selected_assets)
        btn_row3.addWidget(self._unassign_assets_btn)

        self._clear_chars_btn = QPushButton("清空全部分组")
        self._clear_chars_btn.setToolTip("清空所有自动聚类角色分组，便于改用参考图重新定向认人（不删原图）")
        self._clear_chars_btn.clicked.connect(self._on_clear_all_characters)
        btn_row3.addWidget(self._clear_chars_btn)
        layout.addLayout(btn_row3)
        return panel

    # ------------------------------------------------------------------
    # 公共接口与安全清理
    # ------------------------------------------------------------------

    def set_db_path(self, db_path: str, *, auto_refresh: bool = True) -> None:
        """设置当前打开的 SQLite 数据库路径并可选自动刷新。"""
        cleaned = db_path.strip()
        if not cleaned:
            return
        if self._merge_mode:
            self.exit_merge_mode()
        self._db_edit.setText(cleaned)
        if auto_refresh and Path(cleaned).exists():
            self.refresh_library()

    def cleanup(self) -> None:
        """关闭前停止异步缩略图线程并释放 QMovie 句柄，避免 Windows 文件锁。"""
        self._cancel_thumb_worker()
        self._stop_preview_movie()

    def _cancel_thumb_worker(self) -> None:
        if self._thumb_worker is not None and self._thumb_worker.isRunning():
            self._thumb_worker.requestInterruption()
            self._thumb_worker.wait(500)
        self._thumb_worker = None

    def _stop_preview_movie(self) -> None:
        if self._preview_movie is not None:
            self._preview_movie.stop()
            self._preview_label.setMovie(None)
            self._preview_movie.deleteLater()
            self._preview_movie = None

    def _choose_db_path(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 SQLite 素材库文件",
            "",
            "SQLite 数据库 (*.db *.sqlite *.sqlite3);;所有文件 (*)",
        )
        if path:
            self.set_db_path(path, auto_refresh=True)

    def _on_expr_range_toggled(self, checked: bool) -> None:
        self._min_expr_spin.setEnabled(checked)
        self._max_expr_spin.setEnabled(checked)

    # ------------------------------------------------------------------
    # 筛选与刷新
    # ------------------------------------------------------------------

    def build_filter_state(self) -> LibraryFilterState:
        """收集顶部筛选栏当前状态构造 ``LibraryFilterState``。"""
        raw_kind = self._kind_combo.currentData()
        kind = AssetKind(raw_kind) if raw_kind is not None else None
        use_expr_range = self._expr_range_cb.isChecked()
        return LibraryFilterState(
            kind=kind,
            video_name_contains=self._video_kw_edit.text().strip(),
            subject=str(self._subject_combo.currentData() or ""),
            emotion=str(self._emotion_combo.currentData() or ""),
            min_expression=float(self._min_expr_spin.value()) if use_expr_range else None,
            max_expression=float(self._max_expr_spin.value()) if use_expr_range else None,
            subtitle_contains=self._sub_kw_edit.text().strip(),
            character_query=str(self._char_filter_combo.currentData() or ""),
            include_deleted=self._show_deleted_cb.isChecked(),
            limit=200,
        )

    def reset_filters(self) -> None:
        """一键重置全部多维筛选条件并刷新列表。"""
        self._syncing_filters = True
        try:
            self._kind_combo.setCurrentIndex(0)
            self._subject_combo.setCurrentIndex(0)
            self._emotion_combo.setCurrentIndex(0)
            self._expr_range_cb.setChecked(False)
            self._min_expr_spin.setValue(0.0)
            self._max_expr_spin.setValue(1.0)
            self._char_filter_combo.setCurrentIndex(0)
            self._video_kw_edit.clear()
            self._sub_kw_edit.clear()
            self._show_deleted_cb.setChecked(False)
        finally:
            self._syncing_filters = False
        self.refresh_library()

    def _put_thumb_cache(self, key: tuple[str, int], icon: QIcon) -> None:
        self._thumb_cache[key] = icon
        self._thumb_cache.move_to_end(key)
        while len(self._thumb_cache) > _THUMB_CACHE_MAX:
            self._thumb_cache.popitem(last=False)

    def _get_cached_thumbnail_icon(self, file_path: Path, size: QSize) -> QIcon | None:
        if not file_path.exists():
            return None
        try:
            mtime_ns = file_path.stat().st_mtime_ns
        except OSError:
            return None
        cache_key = (f"{file_path}:{size.width()}x{size.height()}", mtime_ns)
        cached = self._thumb_cache.get(cache_key)
        if cached is not None:
            self._thumb_cache.move_to_end(cache_key)
        return cached

    def _make_thumbnail_icon(self, file_path: Path, size: QSize) -> QIcon:
        cached = self._get_cached_thumbnail_icon(file_path, size)
        if cached is not None:
            return cached
        if not file_path.exists():
            return QIcon()
        try:
            mtime_ns = file_path.stat().st_mtime_ns
        except OSError:
            return QIcon()
        pixmap = QPixmap(str(file_path))
        if pixmap.isNull():
            return QIcon()
        scaled = pixmap.scaled(
            size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        icon = QIcon(scaled)
        self._put_thumb_cache((f"{file_path}:{size.width()}x{size.height()}", mtime_ns), icon)
        return icon

    def _on_thumbnail_batch_ready(
        self,
        generation: int,
        batch: list[tuple[int, str, int, QImage]],
    ) -> None:
        """在主线程接收后台线程缩放好的 QImage，转成 QIcon 回填网格并写入 LRU 缓存。"""
        if generation != self._thumb_generation:
            return
        for asset_id, cache_key_str, mtime_ns, qimage in batch:
            pixmap = QPixmap.fromImage(qimage)
            if pixmap.isNull():
                continue
            icon = QIcon(pixmap)
            self._put_thumb_cache((cache_key_str, mtime_ns), icon)
            item = self._grid_items_by_id.get(asset_id)
            if item is not None:
                item.setIcon(icon)

    def refresh_library(self) -> None:
        """读取 SQLite 数据库并刷新缩略图网格、角色列表与统计信息。"""
        db_text = self._db_edit.text().strip()
        if not db_text:
            self._status_label.setText("请先填写或选择一个 SQLite 素材库文件路径。")
            return
        db_path = Path(db_text)
        if not db_path.exists():
            self._stop_preview_movie()
            self._grid.clear()
            self._char_list.clear()
            self._assets_by_id.clear()
            self._stats_label.setText(f"素材库尚未创建：{db_path.name}")
            self._status_label.setText("提示：请先在「视频提取工作台」勾选自动入库，或选择已有 .db。")
            return

        try:
            filter_state = self.build_filter_state()
            snapshot = load_library_snapshot(db_path, filter_state)
        except Exception as exc:
            QMessageBox.warning(self, "筛选或读取失败", str(exc))
            return

        self._apply_snapshot(snapshot)

    def _apply_snapshot(self, snapshot: LibrarySnapshot) -> None:
        self._stop_preview_movie()
        st = snapshot.stats
        self._stats_label.setText(
            f"视频 {st.video_count} 部 | 静图 {st.active_image_count} 张 | "
            f"动图 {st.active_gif_count} 个 | 角色 {st.character_count} 位 | 回收站 {st.deleted_count} 条"
        )

        # 同步角色下拉与角色面板（保持当前筛选与列表选中高亮，避免单击后被 refresh 清掉选中态）
        prev_filter_char_id = str(self._char_filter_combo.currentData() or "")
        prev_selected_char_id = self._selected_character_id()
        self._char_filter_combo.blockSignals(True)
        self._char_list.blockSignals(True)
        self._char_filter_combo.clear()
        self._char_filter_combo.addItem("全部角色", "")
        self._characters = list(snapshot.characters)
        self._character_preview_assets = dict(snapshot.character_preview_assets)
        valid_cids = {ch.character_id for ch in self._characters}
        self._merge_checked_ids.intersection_update(valid_cids)
        self._char_list.clear()

        restored_char_row = -1
        for row_idx, ch in enumerate(snapshot.characters):
            label = f"{ch.display_name} ({ch.character_id}) [{ch.asset_count}]"
            self._char_filter_combo.addItem(label, ch.character_id)

            c_item = QListWidgetItem(label)
            c_item.setData(Qt.ItemDataRole.UserRole, ch.character_id)
            if self._merge_mode:
                state = (
                    Qt.CheckState.Checked
                    if ch.character_id in self._merge_checked_ids
                    else Qt.CheckState.Unchecked
                )
                c_item.setData(Qt.ItemDataRole.CheckStateRole, state)
            sample = snapshot.character_sample_files.get(ch.character_id)
            if sample is not None:
                c_item.setIcon(self._make_thumbnail_icon(sample, QSize(44, 44)))
            self._char_list.addItem(c_item)
            if prev_selected_char_id and ch.character_id == prev_selected_char_id:
                restored_char_row = row_idx

        restored_idx = self._char_filter_combo.findData(prev_filter_char_id)
        self._char_filter_combo.setCurrentIndex(restored_idx if restored_idx >= 0 else 0)
        if restored_char_row >= 0:
            self._char_list.setCurrentRow(restored_char_row)
            self._selected_char_id = prev_selected_char_id
        else:
            self._selected_char_id = None
        self._char_list.blockSignals(False)
        self._char_filter_combo.blockSignals(False)
        if self._merge_mode:
            self._update_merge_bar_state()

        # 填充左侧缩略图网格：命中 LRU 缓存立即渲染，未命中交由后台异步缩略图池流式回填
        self._cancel_thumb_worker()
        self._thumb_generation += 1
        current_gen = self._thumb_generation
        self._grid.clear()
        self._assets_by_id.clear()
        self._grid_items_by_id.clear()
        thumb_size = QSize(_THUMB_W, _THUMB_H)
        pending_thumb_reqs: list[tuple[int, Path, int, int]] = []
        for asset in snapshot.assets:
            self._assets_by_id[asset.asset_id] = asset
            item = QListWidgetItem(format_asset_card_caption(asset))
            item.setData(Qt.ItemDataRole.UserRole, asset.asset_id)
            item.setToolTip(str(asset.file_path))
            cached_icon = self._get_cached_thumbnail_icon(asset.file_path, thumb_size)
            if cached_icon is not None:
                item.setIcon(cached_icon)
            elif asset.file_path.exists():
                pending_thumb_reqs.append((asset.asset_id, asset.file_path, _THUMB_W, _THUMB_H))
            self._grid.addItem(item)
            self._grid_items_by_id[asset.asset_id] = item

        if pending_thumb_reqs:
            loader = ThumbnailLoaderWorker(
                current_gen,
                pending_thumb_reqs,
                batch_size=12,
                parent=self,
            )
            loader.batch_ready.connect(self._on_thumbnail_batch_ready)
            self._thumb_worker = loader
            loader.start()

        self._status_label.setText(
            f"已加载 {len(snapshot.assets)} 条匹配素材（数据库：{snapshot.db_path.name}）。"
        )
        if self._grid.count() > 0:
            self._grid.setCurrentRow(0)
        else:
            self._render_preview_for_asset(None)

    # ------------------------------------------------------------------
    # 选中预览（静态高清 / 动态 QMovie 循环播放）
    # ------------------------------------------------------------------

    def _current_asset(self) -> AssetRecord | None:
        item = self._grid.currentItem()
        if item is None:
            return None
        aid = item.data(Qt.ItemDataRole.UserRole)
        return self._assets_by_id.get(int(aid)) if aid is not None else None

    def _selected_asset_ids(self) -> list[int]:
        ids: list[int] = []
        for item in self._grid.selectedItems():
            aid = item.data(Qt.ItemDataRole.UserRole)
            if aid is not None:
                ids.append(int(aid))
        return ids

    def _on_grid_selection_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if current is None:
            self._render_preview_for_asset(None)
            return
        aid = current.data(Qt.ItemDataRole.UserRole)
        asset = self._assets_by_id.get(int(aid)) if aid is not None else None
        self._render_preview_for_asset(asset)

    def _display_media_file(self, file_path: Path, *, is_animated: bool) -> None:
        """在右侧预览框渲染单张静态图或使用 QMovie 循环播放动图。"""
        self._stop_preview_movie()
        self._preview_source_path = file_path
        if not file_path.exists():
            self._preview_label.setPixmap(QPixmap())
            self._preview_label.setText(f"文件不存在或已移动：\n{file_path.name}")
            return

        if is_animated:
            movie = QMovie(str(file_path), parent=self)
            if movie.isValid():
                # 先探测首帧尺寸按比例缩放，防止大 GIF 撑破窗口
                probe = QPixmap(str(file_path))
                if not probe.isNull():
                    scaled_sz = probe.size().scaled(
                        QSize(_PREVIEW_W, _PREVIEW_H),
                        Qt.AspectRatioMode.KeepAspectRatio,
                    )
                    movie.setScaledSize(scaled_sz)
                self._preview_movie = movie
                self._preview_label.setMovie(movie)
                movie.start()
                return
            movie.deleteLater()

        pix = QPixmap(str(file_path))
        if pix.isNull():
            self._preview_label.setText(f"无法解码图像预览：\n{file_path.name}")
            return
        scaled = pix.scaled(
            QSize(_PREVIEW_W, _PREVIEW_H),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview_label.setPixmap(scaled)

    def _render_preview_for_asset(self, asset: AssetRecord | None) -> None:
        self._update_reprocess_controls_for_asset(asset)
        if asset is None:
            self._stop_preview_movie()
            self._preview_source_path = None
            self._preview_label.setPixmap(QPixmap())
            self._preview_label.setText("在左侧点击任意表情包即可预览")
            self._detail_box.clear()
            self._open_file_dir_btn.setEnabled(False)
            self._restore_orig_preview_btn.setEnabled(False)
            return

        self._display_media_file(
            asset.file_path,
            is_animated=(asset.kind is AssetKind.GIF),
        )
        self._detail_box.setPlainText(format_asset_detail_text(asset))
        self._open_file_dir_btn.setEnabled(asset.file_path.parent.exists())
        self._restore_orig_preview_btn.setEnabled(False)

    def _restore_original_preview(self) -> None:
        asset = self._current_asset()
        if asset is not None:
            self._render_preview_for_asset(asset)

    def _open_current_asset_dir(self) -> None:
        target = self._preview_source_path
        if target is None:
            asset = self._current_asset()
            target = asset.file_path if asset is not None else None
        if target is not None and target.parent.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.parent.resolve())))

    # ------------------------------------------------------------------
    # 秒级重裁 / 重编预览
    # ------------------------------------------------------------------

    def _update_reprocess_controls_for_asset(self, asset: AssetRecord | None) -> None:
        if asset is None:
            self._reproc_mode_label.setText("请先选中一条静态图或动图素材")
            self._reproc_static_widget.setVisible(True)
            self._reproc_gif_widget.setVisible(False)
            self._reproc_run_btn.setEnabled(False)
            return

        is_gif = asset.kind is AssetKind.GIF
        self._reproc_static_widget.setVisible(not is_gif)
        self._reproc_gif_widget.setVisible(is_gif)
        self._reproc_run_btn.setEnabled(True)
        if is_gif:
            self._reproc_mode_label.setText(f"动图 #{asset.asset_id}（{asset.file_name}）")
            if asset.fps is not None:
                self._reproc_fps_spin.setValue(max(1, min(60, int(round(asset.fps)))))
        else:
            self._reproc_mode_label.setText(f"静图 #{asset.asset_id}（{asset.file_name}）")

    def build_reprocess_spec(self) -> ReprocessAssetSpec:
        """从秒级重裁面板组装 ``ReprocessAssetSpec``。"""
        asset = self._current_asset()
        if asset is None:
            raise ValueError("请先在左侧选中一条素材后再执行秒级重裁。")
        raw_img_fmt = self._reproc_img_fmt_combo.currentData()
        raw_anim_fmt = self._reproc_anim_fmt_combo.currentData()
        return ReprocessAssetSpec(
            db_path=self._db_edit.text().strip(),
            asset_id=asset.asset_id,
            update_record=self._reproc_update_db_cb.isChecked(),
            crop_subject=self._reproc_crop_cb.isChecked(),
            aspect_ratio=self._reproc_ratio_combo.currentText().strip(),
            crop_padding=float(self._reproc_padding_spin.value()),
            target_strategy=CropTargetStrategy(self._reproc_strategy_combo.currentData()),
            image_format=ImageFormat(raw_img_fmt) if raw_img_fmt is not None else None,
            gif_crop_mode=GifCropMode(self._reproc_gif_mode_combo.currentData()),
            gif_fps=int(self._reproc_fps_spin.value()),
            animated_format=AnimatedFormat(raw_anim_fmt) if raw_anim_fmt is not None else None,
            burn_subtitle=self._reproc_burn_cb.isChecked(),
            subtitle_text=self._reproc_sub_text_edit.text().strip() or None,
        )

    def _on_run_reprocess(self) -> None:
        if self._is_worker_busy():
            return
        try:
            spec = self.build_reprocess_spec()
            spec.validate()
        except Exception as exc:
            QMessageBox.warning(self, "参数错误", str(exc))
            return

        # 释放当前 QMovie 文件锁（以防原地更新或重裁）
        self._stop_preview_movie()
        self._set_busy(True, f"正在秒级重裁素材 #{spec.asset_id} ...")
        worker = FunctionWorker(execute_reprocess_asset, spec, parent=self)
        worker.succeeded.connect(self._on_reprocess_succeeded)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_reprocess_succeeded(self, result: ReprocessResult) -> None:
        self._set_busy(False, result.detail_text)
        if self._reproc_update_db_cb.isChecked():
            self.refresh_library()
        self._display_media_file(
            result.output_path,
            is_animated=(result.kind is AssetKind.GIF),
        )
        self._restore_orig_preview_btn.setEnabled(True)
        self._open_file_dir_btn.setEnabled(result.output_path.parent.exists())
        QMessageBox.information(
            self,
            "秒级重裁完成",
            f"{result.detail_text}\n保存路径：{result.output_path}",
        )

    # ------------------------------------------------------------------
    # 批量导出 / 软删除 / 恢复
    # ------------------------------------------------------------------

    def _on_export_selected(self) -> None:
        ids = self._selected_asset_ids()
        if not ids:
            QMessageBox.information(self, "提示", "请先在左侧选中至少一条素材。")
            return
        dest = QFileDialog.getExistingDirectory(self, "选择精选导出目录")
        if not dest:
            return
        try:
            with LibraryStore(self._db_edit.text().strip()) as store:
                exported = store.export_assets(ids, dest)
        except Exception as exc:
            QMessageBox.critical(self, "批量导出失败", str(exc))
            return
        self._status_label.setText(f"已批量导出 {len(exported)} 条精选素材 -> {dest}")
        QMessageBox.information(
            self,
            "导出完成",
            f"已导出 {len(exported)} 条精选素材到：\n{dest}",
        )

    def _on_soft_delete_selected(self) -> None:
        ids = self._selected_asset_ids()
        if not ids:
            QMessageBox.information(self, "提示", "请先在左侧选中需要移入回收站的素材。")
            return
        self._stop_preview_movie()
        try:
            with LibraryStore(self._db_edit.text().strip()) as store:
                count = store.soft_delete_assets(ids)
        except Exception as exc:
            QMessageBox.critical(self, "软删除失败", str(exc))
            return
        self._status_label.setText(f"已将 {count} 条素材移入回收站（未删除磁盘原文件）。")
        self.refresh_library()

    def _on_restore_selected(self) -> None:
        ids = self._selected_asset_ids()
        if not ids:
            QMessageBox.information(self, "提示", "请先勾选「显示回收站」并选中需要恢复的素材。")
            return
        try:
            with LibraryStore(self._db_edit.text().strip()) as store:
                count = store.restore_assets(ids)
        except Exception as exc:
            QMessageBox.critical(self, "恢复失败", str(exc))
            return
        self._status_label.setText(f"已从回收站恢复 {count} 条素材。")
        self.refresh_library()

    # ------------------------------------------------------------------
    # CCIP 角色聚类、参考图认人、改名与合并
    # ------------------------------------------------------------------

    def _selected_character_id(self) -> str | None:
        item = self._char_list.currentItem()
        if item is not None:
            val = item.data(Qt.ItemDataRole.UserRole)
            if val:
                return str(val)
        return self._selected_char_id

    def _on_character_current_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if current is None:
            self._selected_char_id = None
            return
        val = current.data(Qt.ItemDataRole.UserRole)
        self._selected_char_id = str(val) if val else None

    def _on_character_item_clicked(self, item: QListWidgetItem) -> None:
        if self._merge_mode:
            row = self._char_list.row(item)
            modifiers = QApplication.keyboardModifiers()
            shift_held = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            self.handle_merge_row_click(row, shift_held=shift_held)
            return

        cid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        self._selected_char_id = cid or None
        self._char_list.setCurrentItem(item)
        idx = self._char_filter_combo.findData(cid)
        if idx >= 0:
            self._char_filter_combo.setCurrentIndex(idx)
            self.refresh_library()

    def _clear_character_filter(self) -> None:
        if self._merge_mode:
            self.exit_merge_mode()
        self._selected_char_id = None
        self._char_list.clearSelection()
        self._char_list.setCurrentRow(-1)
        self._char_filter_combo.setCurrentIndex(0)
        self.refresh_library()

    def _on_cluster_characters(self) -> None:
        if self._is_worker_busy():
            return
        db_path = self._db_edit.text().strip()
        if not db_path or not Path(db_path).exists():
            QMessageBox.warning(self, "提示", "请先加载一个有效的 SQLite 素材库文件。")
            return
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._set_busy(True, "正在后台运行 CCIP 全库人物聚类（自动跳过动物与风景）...")
        worker = FunctionWorker(
            run_library_character_clustering,
            db_path,
            models_dir=self._models_dir,
            device_preference=DevicePreference.AUTO,
            inject_progress_callback=True,
            parent=self,
        )
        worker.progress_updated.connect(self._on_worker_progress)
        worker.succeeded.connect(self._on_cluster_succeeded)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_cluster_succeeded(self, report: CharacterClusteringReport) -> None:
        self._set_busy(
            False,
            f"CCIP 聚类完成：评估 {report.evaluated_assets} 条人物素材，聚出 {len(report.clusters)} 位角色。",
        )
        self.refresh_library()
        QMessageBox.information(
            self,
            "角色聚类完成",
            f"评估人物素材：{report.evaluated_assets} 条（自动跳过非人物 {report.skipped_non_human} 条）\n"
            f"识别角色数：{len(report.clusters)} 位\n未归类孤立素材：{report.unassigned_assets} 条",
        )

    def _on_match_character_by_ref(self) -> None:
        if self._is_worker_busy():
            return
        db_path = self._db_edit.text().strip()
        if not db_path or not Path(db_path).exists():
            QMessageBox.warning(self, "提示", "请先加载一个有效的 SQLite 素材库文件。")
            return

        ref_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择角色参考图（单人清晰图效果最佳）",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.webp);;所有文件 (*)",
        )
        if not ref_path:
            return
        char_name, ok = QInputDialog.getText(
            self,
            "参考图定向认人",
            "请输入该角色的显示名称（如：东云名乃；输入已有角色名将按参考图重新精准匹配）：",
        )
        if not ok or not char_name.strip():
            return

        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._set_busy(True, f"正在按参考图检索同角色素材：{char_name.strip()} ...")
        worker = FunctionWorker(
            run_library_reference_match,
            db_path,
            ref_path,
            char_name.strip(),
            models_dir=self._models_dir,
            device_preference=DevicePreference.AUTO,
            replace_existing=True,
            inject_progress_callback=True,
            parent=self,
        )
        worker.progress_updated.connect(self._on_worker_progress)
        worker.succeeded.connect(self._on_match_ref_succeeded)
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _on_match_ref_succeeded(self, report: ReferenceMatchReport) -> None:
        self._set_busy(
            False,
            f"参考图认人完成：「{report.display_name}」命中 {len(report.matched_asset_ids)} 条素材。",
        )
        self.refresh_library()
        QMessageBox.information(
            self,
            "参考图认人完成",
            f"角色：{report.display_name} ({report.character_id})\n"
            f"评估人数：{report.evaluated_assets} 条，命中归类：{len(report.matched_asset_ids)} 条",
        )

    def _on_rename_character(self) -> None:
        cid = self._selected_character_id()
        if not cid:
            QMessageBox.information(self, "提示", "请先在角色列表中选中一位角色。")
            return
        current = next((c for c in self._characters if c.character_id == cid), None)
        old_name = current.display_name if current is not None else cid
        new_name, ok = QInputDialog.getText(
            self,
            "重命名角色",
            f"将角色 {cid} 重命名为：",
            text=old_name,
        )
        if not ok or not new_name.strip():
            return
        try:
            with LibraryStore(self._db_edit.text().strip()) as store:
                store.rename_character(cid, new_name.strip())
        except Exception as exc:
            QMessageBox.critical(self, "重命名失败", str(exc))
            return
        self._status_label.setText(f"已将角色 {cid} 重命名为「{new_name.strip()}」。")
        self.refresh_library()

    def _set_char_list_check_boxes(self, visible: bool) -> None:
        """切换角色列表项的勾选框显示状态（不开启 ItemIsUserCheckable，防止与 itemClicked 双重翻转）。"""
        for idx in range(self._char_list.count()):
            item = self._char_list.item(idx)
            if item is None:
                continue
            if visible:
                cid = str(item.data(Qt.ItemDataRole.UserRole) or "")
                state = (
                    Qt.CheckState.Checked
                    if cid in self._merge_checked_ids
                    else Qt.CheckState.Unchecked
                )
                item.setData(Qt.ItemDataRole.CheckStateRole, state)
            else:
                item.setData(Qt.ItemDataRole.CheckStateRole, None)

    def _update_merge_bar_state(self) -> None:
        count = len(self._merge_checked_ids)
        self._merge_hint_label.setText(
            f"合并选择模式：已勾选 {count} 位（单击勾选/取消，Shift+单击连选区间）"
        )
        self._confirm_merge_btn.setEnabled(count >= 2)

    def enter_merge_mode(self) -> bool:
        """进入合并聚类多选模式（单击人物自动勾选，Shift+单击连选区间）。"""
        if len(self._characters) < 2:
            QMessageBox.information(self, "提示", "当前不足 2 位角色，无需合并聚类。")
            return False
        self._merge_mode = True
        self._merge_checked_ids.clear()
        self._merge_anchor_row = None
        self._set_char_list_check_boxes(True)
        self._merge_bar.setVisible(True)
        self._merge_char_btn.setText("退出合并选择")
        self._cluster_btn.setEnabled(False)
        self._match_ref_btn.setEnabled(False)
        self._rename_char_btn.setEnabled(False)
        self._delete_char_btn.setEnabled(False)
        self._clear_chars_btn.setEnabled(False)
        self._update_merge_bar_state()
        self._status_label.setText(
            "已进入合并聚类选择模式：单击人物自动勾选，按住 Shift 单击另一位可共同勾选两者之间全部聚类，完成后点「确认合并」。"
        )
        return True

    def exit_merge_mode(self) -> None:
        """退出合并聚类选择模式并恢复正常角色浏览。"""
        self._merge_mode = False
        self._merge_checked_ids.clear()
        self._merge_anchor_row = None
        self._set_char_list_check_boxes(False)
        self._merge_bar.setVisible(False)
        self._merge_char_btn.setText("合并聚类")
        busy = self._active_worker is not None and self._active_worker.isRunning()
        self._cluster_btn.setEnabled(not busy)
        self._match_ref_btn.setEnabled(not busy)
        self._rename_char_btn.setEnabled(not busy)
        self._delete_char_btn.setEnabled(not busy)
        self._clear_chars_btn.setEnabled(not busy)

    def _on_toggle_merge_mode(self) -> None:
        if self._merge_mode:
            self.exit_merge_mode()
            self._status_label.setText("已退出合并聚类选择模式。")
        else:
            self.enter_merge_mode()

    def handle_merge_row_click(self, row: int, *, shift_held: bool = False) -> None:
        """在合并选择模式下处理单击勾选与 Shift 区间连选。"""
        if not self._merge_mode or row < 0 or row >= self._char_list.count():
            return

        if (
            shift_held
            and self._merge_anchor_row is not None
            and 0 <= self._merge_anchor_row < self._char_list.count()
        ):
            lo = min(self._merge_anchor_row, row)
            hi = max(self._merge_anchor_row, row)
            for idx in range(lo, hi + 1):
                item = self._char_list.item(idx)
                if item is None:
                    continue
                cid = str(item.data(Qt.ItemDataRole.UserRole) or "")
                if cid:
                    self._merge_checked_ids.add(cid)
                    item.setData(Qt.ItemDataRole.CheckStateRole, Qt.CheckState.Checked)
        else:
            item = self._char_list.item(row)
            if item is None:
                return
            cid = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if not cid:
                return
            if cid in self._merge_checked_ids:
                self._merge_checked_ids.remove(cid)
                item.setData(Qt.ItemDataRole.CheckStateRole, Qt.CheckState.Unchecked)
            else:
                self._merge_checked_ids.add(cid)
                item.setData(Qt.ItemDataRole.CheckStateRole, Qt.CheckState.Checked)
            self._merge_anchor_row = row

        self._update_merge_bar_state()

        # 合并模式下点击角色时，同步在右侧预览该聚类的第一个 GIF（无 GIF 则回退首张静图）
        clicked_item = self._char_list.item(row)
        clicked_cid = (
            str(clicked_item.data(Qt.ItemDataRole.UserRole) or "")
            if clicked_item is not None
            else ""
        )
        if clicked_cid:
            self._preview_character_cluster(clicked_cid)

    def _preview_character_cluster(self, character_id: str) -> None:
        """在右侧预览区展示指定聚类的第一个 GIF（若该聚类仅含静态图则回退第一张静态图）。"""
        preview_asset = self._character_preview_assets.get(character_id)
        if preview_asset is not None:
            self._render_preview_for_asset(preview_asset)
            return
        self._stop_preview_movie()
        self._preview_source_path = None
        self._preview_label.setPixmap(QPixmap())
        self._preview_label.setText(f"聚类 {character_id} 暂无可预览的本地素材文件")
        self._detail_box.setPlainText(f"角色分组 {character_id} 下当前没有找到本地素材文件。")
        self._open_file_dir_btn.setEnabled(False)
        self._restore_orig_preview_btn.setEnabled(False)

    def confirm_merge_checked_characters(
        self, target_character_id: str | None = None
    ) -> tuple[int, int]:
        """将当前已勾选的多个角色一次性原子合并到目标角色并退出选择模式。"""
        selected_chars = [
            c for c in self._characters if c.character_id in self._merge_checked_ids
        ]
        if len(selected_chars) < 2:
            raise ValueError("请至少勾选 2 位角色再点击确认合并。")

        if target_character_id is None:
            # 默认保留素材数量最多的一位作为目标角色
            target_obj = max(selected_chars, key=lambda c: (c.asset_count, c.character_id))
            resolved_target = target_obj.character_id
        else:
            resolved_target = target_character_id

        source_ids = [
            c.character_id for c in selected_chars if c.character_id != resolved_target
        ]
        with LibraryStore(self._db_edit.text().strip()) as store:
            merged_count, migrated_assets = store.merge_characters_batch(
                source_ids, resolved_target
            )

        target_name = next(
            (c.display_name for c in selected_chars if c.character_id == resolved_target),
            resolved_target,
        )
        self.exit_merge_mode()
        self._selected_char_id = resolved_target
        if str(self._char_filter_combo.currentData() or "") in source_ids:
            idx = self._char_filter_combo.findData(resolved_target)
            self._char_filter_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._status_label.setText(
            f"合并聚类完成：已将 {merged_count} 个分组并入「{target_name} ({resolved_target})」（迁移 {migrated_assets} 条素材）。"
        )
        self.refresh_library()
        return (merged_count, migrated_assets)

    def _on_confirm_merge_characters(self) -> None:
        selected_chars = [
            c for c in self._characters if c.character_id in self._merge_checked_ids
        ]
        if len(selected_chars) < 2:
            QMessageBox.information(self, "提示", "请至少勾选 2 位角色再点击确认合并。")
            return

        # 按素材数从多到少排序，默认选中素材最多的一位作为保留目标，按回车即可直接确认
        ordered = sorted(selected_chars, key=lambda c: (-c.asset_count, c.character_id))
        labels = [f"{c.display_name} ({c.character_id}) [{c.asset_count}]" for c in ordered]
        chosen, ok = QInputDialog.getItem(
            self,
            "确认合并聚类",
            f"即将合并已勾选的 {len(ordered)} 位角色，请选择合并后保留的目标角色名称：",
            labels,
            0,
            False,
        )
        if not ok or not chosen:
            return
        target_cid = ordered[labels.index(chosen)].character_id
        try:
            self.confirm_merge_checked_characters(target_cid)
        except Exception as exc:
            QMessageBox.critical(self, "合并聚类失败", str(exc))

    def delete_character_by_id(self, character_id: str) -> int:
        """删除指定角色分组并刷新界面（供按钮与测试共用，绝不删除表情包文件）。"""
        with LibraryStore(self._db_edit.text().strip()) as store:
            unassigned = store.delete_character(character_id)
        if self._selected_char_id == character_id:
            self._selected_char_id = None
        if str(self._char_filter_combo.currentData() or "") == character_id:
            self._char_filter_combo.setCurrentIndex(0)
        self._status_label.setText(
            f"已删除角色分组 {character_id}（{unassigned} 条素材已恢复为未归类，原图未删除）。"
        )
        self.refresh_library()
        return unassigned

    def _on_delete_character(self) -> None:
        cid = self._selected_character_id()
        if not cid:
            QMessageBox.information(self, "提示", "请先在角色列表中单击选中需要删除的角色。")
            return
        current = next((c for c in self._characters if c.character_id == cid), None)
        label = f"{current.display_name} ({cid})" if current is not None else cid
        reply = QMessageBox.question(
            self,
            "删除角色分组",
            f"确定删除角色分组「{label}」吗？\n\n"
            "说明：仅删除角色分组标签，该角色下的所有表情包图片与动图会恢复为「未归类」，绝不会删除磁盘文件；"
            "删除后可直接使用「参考图定向认人...」重新精准识别。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self.delete_character_by_id(cid)
        except Exception as exc:
            QMessageBox.critical(self, "删除角色失败", str(exc))

    def clear_all_characters(self) -> tuple[int, int]:
        """清空全部角色分组并刷新界面（供按钮与测试共用，绝不删除表情包文件）。"""
        with LibraryStore(self._db_edit.text().strip()) as store:
            deleted_chars, unassigned = store.clear_characters()
        self._selected_char_id = None
        self._char_filter_combo.setCurrentIndex(0)
        self._status_label.setText(
            f"已清空 {deleted_chars} 个角色分组（{unassigned} 条素材已恢复未归类，原图未删除）。"
        )
        self.refresh_library()
        return (deleted_chars, unassigned)

    def _on_clear_all_characters(self) -> None:
        if not self._characters:
            QMessageBox.information(self, "提示", "当前素材库中暂无角色分组。")
            return
        reply = QMessageBox.question(
            self,
            "清空全部角色分组",
            f"确定清空当前全部 {len(self._characters)} 个角色分组吗？\n\n"
            "说明：仅清空角色分组，不会删除任何表情包图片或动图文件；"
            "清空后你可以完全使用「参考图定向认人...」按指定人物逐个建立精准分组。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self.clear_all_characters()
        except Exception as exc:
            QMessageBox.critical(self, "清空分组失败", str(exc))

    def _on_unassign_selected_assets(self) -> None:
        ids = self._selected_asset_ids()
        if not ids:
            QMessageBox.information(self, "提示", "请先在左侧素材网格中选中误分的图片或动图。")
            return
        try:
            with LibraryStore(self._db_edit.text().strip()) as store:
                count = store.unassign_assets_character(ids)
        except Exception as exc:
            QMessageBox.critical(self, "移出素材失败", str(exc))
            return
        self._status_label.setText(f"已将 {count} 条素材移出当前角色分组（恢复为未归类）。")
        self.refresh_library()

    # ------------------------------------------------------------------
    # 后台状态控制
    # ------------------------------------------------------------------

    def _is_worker_busy(self) -> bool:
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.warning(self, "任务运行中", "当前已有后台任务正在执行，请稍候完成。")
            return True
        return False

    def _set_busy(self, busy: bool, text: str) -> None:
        self._progress.setVisible(busy)
        self._status_label.setText(text)
        self._refresh_btn.setEnabled(not busy)
        self._reproc_run_btn.setEnabled((not busy) and (self._current_asset() is not None))
        can_edit_chars = (not busy) and (not self._merge_mode)
        self._cluster_btn.setEnabled(can_edit_chars)
        self._match_ref_btn.setEnabled(can_edit_chars)
        self._rename_char_btn.setEnabled(can_edit_chars)
        self._merge_char_btn.setEnabled(not busy)
        self._delete_char_btn.setEnabled(can_edit_chars)
        self._unassign_assets_btn.setEnabled(not busy)
        self._clear_chars_btn.setEnabled(can_edit_chars)

    def _on_worker_progress(self, event: object) -> None:
        if isinstance(event, ProgressEvent):
            self._progress.setRange(0, 100)
            self._progress.setValue(max(0, min(100, int(round(event.overall_percent)))))
            self._status_label.setText(event.format_status_text())

    def _on_worker_failed(self, err_msg: str, _tb: str) -> None:
        self._set_busy(False, f"操作失败：{err_msg}")
        QMessageBox.critical(self, "操作失败", err_msg)
