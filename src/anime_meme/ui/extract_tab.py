"""PySide6「视频提取工作台」标签页（支持静态表情包与动图 GIF 端到端可视化提取）。

完整映射项目四项不可违背核心产品约束：
1. 表情夸张程度三档按钮 + 0.0~1.0 连续滑杆（绝不修改原图，保护平静三无表情）；
2. 字幕双维度三模式 + MKV 内嵌多轨自动扫描下拉选择 + 可选外挂字幕与烧录开关；
3. 素材主体类别多选（人物 / 动物 / 风景 / 全部）；
4. 静态智能留白裁剪与 GIF 三层动态裁剪模式选择。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from anime_meme.core.app_paths import (
    get_default_library_db_path,
    get_default_output_dir,
    resolve_effective_models_dir,
)
from anime_meme.core.config import (
    EXPRESSION_PRESET_VALUES,
    AnalysisPreset,
    AnimatedFormat,
    DevicePreference,
    ExpressionPreset,
    GifCropMode,
    ImageFormat,
    SubjectCategory,
    SubtitleMode,
)
from anime_meme.core.cropping import CropTargetStrategy
from anime_meme.core.progress import ProgressEvent, TaskControl
from anime_meme.core.subtitle import (
    EmbeddedSubtitleStreamInfo,
    discover_external_subtitle,
    list_embedded_subtitles,
    select_best_embedded_subtitle,
)
from anime_meme.core.user_settings import load_user_settings
from anime_meme.ui.state import (
    ExtractMode,
    ExtractTaskSpec,
    ExtractTaskSummary,
    execute_extract_task,
    format_embedded_track_label,
)
from anime_meme.ui.workers import FunctionWorker


class ExtractWorkbenchTab(QWidget):
    """视频表情包提取主工作台（支持拖放本地视频文件）。"""

    library_updated = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._extract_worker: FunctionWorker | None = None
        self._extract_control: TaskControl | None = None
        self._probe_worker: FunctionWorker | None = None
        self._last_output_dir: Path | None = None
        self._syncing_expr = False
        self._syncing_subjects = False
        self._expr_unlimited = False
        self._has_detected_soft_sub = False
        self._sub_controls_were_enabled = False
        self._saved_active_sub_mode: SubtitleMode = SubtitleMode.SPECIAL_PRIORITY
        self._models_dir = str(resolve_effective_models_dir(load_user_settings().models_dir))
        self._build_ui()
        self._update_mode_visibility()
        self._update_subtitle_controls_enabled()

    def set_models_dir(self, models_dir: str) -> None:
        """同步来自「环境与模型管理」页的本地模型目录设置。"""
        self._models_dir = str(resolve_effective_models_dir(models_dir))

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setSpacing(10)

        # 顶部可滚动参数配置区，兼顾笔记本高分屏小窗口高度
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        form_root = QVBoxLayout(scroll_content)
        form_root.setSpacing(10)

        # --- 区域 1：视频输入、输出目录与提取模式 ---
        io_group = QGroupBox("1. 视频与输出设置（支持直接拖放 .mkv / .mp4 到窗口）")
        io_grid = QGridLayout(io_group)

        io_grid.addWidget(QLabel("输入视频:"), 0, 0)
        self._video_edit = QLineEdit()
        self._video_edit.setPlaceholderText("选择或拖放本地动漫视频（.mkv / .mp4 / .mov）")
        io_grid.addWidget(self._video_edit, 0, 1)
        browse_video_btn = QPushButton("选择视频...")
        browse_video_btn.clicked.connect(self._choose_video)
        io_grid.addWidget(browse_video_btn, 0, 2)

        io_grid.addWidget(QLabel("输出目录:"), 1, 0)
        self._out_dir_edit = QLineEdit(str(get_default_output_dir()))
        io_grid.addWidget(self._out_dir_edit, 1, 1)
        browse_out_btn = QPushButton("选择目录...")
        browse_out_btn.clicked.connect(self._choose_output_dir)
        io_grid.addWidget(browse_out_btn, 1, 2)

        mode_row = QHBoxLayout()
        self._mode_image_rb = QRadioButton("静态表情包（PNG / WebP / JPEG）")
        self._mode_gif_rb = QRadioButton("动态表情包（GIF / WebP / APNG）")
        self._mode_image_rb.setChecked(True)
        self._mode_image_rb.toggled.connect(self._update_mode_visibility)
        mode_row.addWidget(self._mode_image_rb)
        mode_row.addWidget(self._mode_gif_rb)
        mode_row.addStretch()

        self._use_ai_cb = QCheckBox("启用本地 ONNX AI 识别")
        self._use_ai_cb.setChecked(True)
        mode_row.addWidget(self._use_ai_cb)
        io_grid.addLayout(mode_row, 2, 0, 1, 3)

        range_row = QHBoxLayout()
        range_row.addWidget(QLabel("起始秒(可选):"))
        self._start_edit = QLineEdit()
        self._start_edit.setPlaceholderText("留空=从头")
        self._start_edit.setMaximumWidth(95)
        range_row.addWidget(self._start_edit)

        range_row.addWidget(QLabel("结束秒(可选):"))
        self._end_edit = QLineEdit()
        self._end_edit.setPlaceholderText("留空=到结尾")
        self._end_edit.setMaximumWidth(95)
        range_row.addWidget(self._end_edit)

        range_row.addWidget(QLabel("最多导出:"))
        self._max_export_spin = QSpinBox()
        self._max_export_spin.setRange(0, 5000)
        self._max_export_spin.setSpecialValueText("不限")
        self._max_export_spin.setValue(20)
        range_row.addWidget(self._max_export_spin)

        range_row.addWidget(QLabel("推理设备:"))
        self._device_combo = QComboBox()
        for dev in DevicePreference:
            self._device_combo.addItem(dev.value, dev)
        range_row.addWidget(self._device_combo)

        range_row.addWidget(QLabel("分析档位:"))
        self._preset_combo = QComboBox()
        self._preset_combo.addItem("快速 (fast)", AnalysisPreset.FAST)
        self._preset_combo.addItem("均衡 (balanced)", AnalysisPreset.BALANCED)
        self._preset_combo.addItem("精细 (accurate)", AnalysisPreset.ACCURATE)
        self._preset_combo.setCurrentIndex(1)
        range_row.addWidget(self._preset_combo)
        range_row.addStretch()
        io_grid.addLayout(range_row, 3, 0, 1, 3)
        form_root.addWidget(io_group)

        # --- 区域 2：主体多选 + 表情夸张度滑杆（约束 1 & 3） ---
        ai_group = QGroupBox("2. 主体类别与表情夸张度偏好（绝不修改原图，保护平静三无表情）")
        ai_layout = QVBoxLayout(ai_group)

        subj_row = QHBoxLayout()
        subj_row.addWidget(QLabel("主体多选:"))
        self._cb_human = QCheckBox("人物 (human)")
        self._cb_animal = QCheckBox("动物 (animal)")
        self._cb_scenery = QCheckBox("风景 (scenery)")
        self._cb_all = QCheckBox("全部 (all)")
        self._cb_human.setChecked(True)
        self._cb_all.toggled.connect(self._on_subject_all_toggled)
        self._cb_human.toggled.connect(self._on_concrete_subject_toggled)
        self._cb_animal.toggled.connect(self._on_concrete_subject_toggled)
        self._cb_scenery.toggled.connect(self._on_concrete_subject_toggled)
        subj_row.addWidget(self._cb_human)
        subj_row.addWidget(self._cb_animal)
        subj_row.addWidget(self._cb_scenery)
        subj_row.addWidget(self._cb_all)
        subj_row.addStretch()
        ai_layout.addLayout(subj_row)

        expr_row = QHBoxLayout()
        expr_row.addWidget(QLabel("表情夸张度:"))
        self._btn_expr_unlimited = QPushButton("不区分")
        self._btn_expr_low = QPushButton("低 (平静/三无)")
        self._btn_expr_med = QPushButton("中 (均衡)")
        self._btn_expr_high = QPushButton("高 (夸张颜艺)")
        self._btn_expr_unlimited.clicked.connect(
            lambda: self._apply_expr_preset(ExpressionPreset.UNLIMITED)
        )
        self._btn_expr_low.clicked.connect(lambda: self._apply_expr_preset(ExpressionPreset.LOW))
        self._btn_expr_med.clicked.connect(lambda: self._apply_expr_preset(ExpressionPreset.MEDIUM))
        self._btn_expr_high.clicked.connect(lambda: self._apply_expr_preset(ExpressionPreset.HIGH))
        expr_row.addWidget(self._btn_expr_unlimited)
        expr_row.addWidget(self._btn_expr_low)
        expr_row.addWidget(self._btn_expr_med)
        expr_row.addWidget(self._btn_expr_high)

        self._expr_slider = QSlider(Qt.Orientation.Horizontal)
        self._expr_slider.setRange(0, 100)
        self._expr_slider.setValue(50)
        self._expr_slider.valueChanged.connect(self._on_expr_slider_changed)
        expr_row.addWidget(self._expr_slider, stretch=1)

        self._expr_value_label = QLabel("0.50 (medium)")
        self._expr_value_label.setMinimumWidth(120)
        expr_row.addWidget(self._expr_value_label)
        ai_layout.addLayout(expr_row)

        emo_row = QHBoxLayout()
        emo_row.addWidget(QLabel("可选情绪过滤:"))
        self._emotions_edit = QLineEdit()
        self._emotions_edit.setPlaceholderText(
            "留空=不限；可填逗号分隔如 calm,happy,surprised,angry,sad,shy,sleepy,confused,smug"
        )
        emo_row.addWidget(self._emotions_edit)
        ai_layout.addLayout(emo_row)
        form_root.addWidget(ai_group)

        # --- 区域 3：字幕双维度与多轨选择（约束 2） ---
        sub_group = QGroupBox("3. 字幕双维度筛选与软字幕烧录（支持 MKV 多轨内嵌字幕）")
        sub_layout = QVBoxLayout(sub_group)

        sub_row1 = QHBoxLayout()
        sub_row1.addWidget(QLabel("筛选模式:"))
        self._sub_mode_combo = QComboBox()
        self._sub_mode_combo.addItem("特殊吐槽字幕优先 (special_priority)", SubtitleMode.SPECIAL_PRIORITY)
        self._sub_mode_combo.addItem("无字幕优先 (no_subtitle_priority)", SubtitleMode.NO_SUBTITLE_PRIORITY)
        self._sub_mode_combo.addItem("不限制字幕 (unlimited)", SubtitleMode.UNLIMITED)
        sub_row1.addWidget(self._sub_mode_combo)

        self._sub_strict_cb = QCheckBox("严格剔除（关闭=软排序防0输出）")
        sub_row1.addWidget(self._sub_strict_cb)

        self._hard_sub_cb = QCheckBox("传统 CV 硬字幕估算")
        self._hard_sub_cb.toggled.connect(self._update_subtitle_controls_enabled)
        sub_row1.addWidget(self._hard_sub_cb)

        self._burn_sub_cb = QCheckBox("烧录软字幕到成图底部")
        sub_row1.addWidget(self._burn_sub_cb)
        sub_row1.addStretch()
        sub_layout.addLayout(sub_row1)

        sub_row2 = QHBoxLayout()
        sub_row2.addWidget(QLabel("内嵌字幕轨:"))
        self._sub_track_combo = QComboBox()
        self._sub_track_combo.addItem("自动优选（简中 > 繁中 > 日文，避让注释轨）", None)
        sub_row2.addWidget(self._sub_track_combo, stretch=2)

        probe_sub_btn = QPushButton("扫描内嵌轨")
        probe_sub_btn.clicked.connect(self._probe_embedded_subtitles)
        sub_row2.addWidget(probe_sub_btn)

        sub_row2.addWidget(QLabel("或外挂字幕:"))
        self._ext_sub_edit = QLineEdit()
        self._ext_sub_edit.setPlaceholderText("可选 .ass / .srt 路径")
        self._ext_sub_edit.textChanged.connect(self._update_subtitle_controls_enabled)
        sub_row2.addWidget(self._ext_sub_edit, stretch=1)
        browse_sub_btn = QPushButton("浏览...")
        browse_sub_btn.clicked.connect(self._choose_external_subtitle)
        sub_row2.addWidget(browse_sub_btn)
        sub_layout.addLayout(sub_row2)

        self._sub_hint_label = QLabel("未检测到软字幕时将自动置灰并按无字幕情形处理。")
        sub_layout.addWidget(self._sub_hint_label)
        form_root.addWidget(sub_group)

        # --- 区域 4：裁剪与导出格式（静态图 / GIF 动态切换，约束 4） ---
        self._static_group = QGroupBox("4. 静态图智能居中留白裁剪与格式")
        static_form = QFormLayout(self._static_group)
        s_row1 = QHBoxLayout()
        self._crop_subject_cb = QCheckBox("以人物/动物为中心留白裁剪")
        self._crop_subject_cb.setChecked(True)
        s_row1.addWidget(self._crop_subject_cb)

        s_row1.addWidget(QLabel("高宽比:"))
        self._static_ratio_combo = QComboBox()
        self._static_ratio_combo.setEditable(True)
        self._static_ratio_combo.addItems(["", "1:1", "4:3", "3:4", "16:9"])
        self._static_ratio_combo.setPlaceholderText("留空=原比例")
        s_row1.addWidget(self._static_ratio_combo)

        s_row1.addWidget(QLabel("留白比例:"))
        self._padding_spin = QDoubleSpinBox()
        self._padding_spin.setRange(0.0, 2.0)
        self._padding_spin.setSingleStep(0.05)
        self._padding_spin.setValue(0.35)
        s_row1.addWidget(self._padding_spin)

        s_row1.addWidget(QLabel("格式:"))
        self._img_fmt_combo = QComboBox()
        for fmt in ImageFormat:
            self._img_fmt_combo.addItem(fmt.value.upper(), fmt)
        s_row1.addWidget(self._img_fmt_combo)
        s_row1.addStretch()
        static_form.addRow(s_row1)

        s_row2 = QHBoxLayout()
        s_row2.addWidget(QLabel("多人策略:"))
        self._crop_strategy_combo = QComboBox()
        self._crop_strategy_combo.addItem("单人视觉主角 (primary)", CropTargetStrategy.PRIMARY)
        self._crop_strategy_combo.addItem("全体合框 (union)", CropTargetStrategy.UNION)
        self._crop_strategy_combo.addItem("指定第 N 人 (index)", CropTargetStrategy.INDEX)
        self._crop_strategy_combo.addItem("每人单独裁一张 (each)", CropTargetStrategy.EACH)
        s_row2.addWidget(self._crop_strategy_combo)

        s_row2.addWidget(QLabel("第 N 人:"))
        self._target_index_spin = QSpinBox()
        self._target_index_spin.setRange(1, 16)
        self._target_index_spin.setValue(1)
        s_row2.addWidget(self._target_index_spin)
        s_row2.addStretch()
        static_form.addRow(s_row2)
        form_root.addWidget(self._static_group)

        self._gif_group = QGroupBox("4. 动图 GIF 三层动态裁剪与画质参数")
        gif_layout = QVBoxLayout(self._gif_group)
        g_row1 = QHBoxLayout()
        g_row1.addWidget(QLabel("裁剪模式:"))
        self._gif_mode_combo = QComboBox()
        self._gif_mode_combo.addItem(
            "运动完整优先-柔性比例 (默认)", GifCropMode.MOTION_PRIORITY_FLEXIBLE_RATIO
        )
        self._gif_mode_combo.addItem(
            "严格高宽比 + 补边", GifCropMode.STRICT_RATIO_WITH_PADDING
        )
        g_row1.addWidget(self._gif_mode_combo)

        g_row1.addWidget(QLabel("高宽比:"))
        self._gif_ratio_combo = QComboBox()
        self._gif_ratio_combo.setEditable(True)
        self._gif_ratio_combo.addItems(["", "1:1", "4:3", "3:4", "16:9"])
        self._gif_ratio_combo.setPlaceholderText("留空=柔性自动")
        self._gif_ratio_combo.setToolTip(
            "运动完整优先模式下优先用真实原图凑近该比例且不裁肢体；严格高宽比+补边模式下精确输出该比例"
        )
        g_row1.addWidget(self._gif_ratio_combo)

        g_row1.addWidget(QLabel("留白比例:"))
        self._gif_padding_spin = QDoubleSpinBox()
        self._gif_padding_spin.setRange(0.0, 2.0)
        self._gif_padding_spin.setSingleStep(0.05)
        self._gif_padding_spin.setValue(0.35)
        g_row1.addWidget(self._gif_padding_spin)

        g_row1.addWidget(QLabel("动图格式:"))
        self._anim_fmt_combo = QComboBox()
        for afmt in AnimatedFormat:
            self._anim_fmt_combo.addItem(afmt.value.upper(), afmt)
        g_row1.addWidget(self._anim_fmt_combo)

        self._single_clip_cb = QCheckBox("仅按起止时间精准截取 1 段")
        g_row1.addWidget(self._single_clip_cb)
        g_row1.addStretch()
        gif_layout.addLayout(g_row1)

        g_row2 = QHBoxLayout()
        g_row2.addWidget(QLabel("FPS:"))
        self._gif_fps_spin = QSpinBox()
        self._gif_fps_spin.setRange(1, 60)
        self._gif_fps_spin.setValue(15)
        g_row2.addWidget(self._gif_fps_spin)

        g_row2.addWidget(QLabel("最长边(px):"))
        self._gif_size_spin = QSpinBox()
        self._gif_size_spin.setRange(64, 1920)
        self._gif_size_spin.setValue(640)
        g_row2.addWidget(self._gif_size_spin)

        g_row2.addWidget(QLabel("单段最长(秒):"))
        self._gif_dur_spin = QDoubleSpinBox()
        self._gif_dur_spin.setRange(0.5, 30.0)
        self._gif_dur_spin.setValue(4.0)
        g_row2.addWidget(self._gif_dur_spin)

        g_row2.addWidget(QLabel("体积上限(MB):"))
        self._gif_mb_spin = QDoubleSpinBox()
        self._gif_mb_spin.setRange(0.0, 200.0)
        self._gif_mb_spin.setSpecialValueText("不限(画质优先)")
        self._gif_mb_spin.setValue(0.0)
        g_row2.addWidget(self._gif_mb_spin)
        g_row2.addStretch()
        gif_layout.addLayout(g_row2)
        form_root.addWidget(self._gif_group)

        # --- 区域 5：SQLite 自动入库 ---
        db_row = QHBoxLayout()
        self._auto_db_cb = QCheckBox("提取完成后自动入库 SQLite 素材库:")
        self._auto_db_cb.setChecked(True)
        db_row.addWidget(self._auto_db_cb)
        self._db_path_edit = QLineEdit(str(get_default_library_db_path()))
        db_row.addWidget(self._db_path_edit, stretch=1)
        form_root.addLayout(db_row)

        form_root.addStretch()
        scroll.setWidget(scroll_content)
        outer.addWidget(scroll, stretch=3)

        # --- 底部操作栏与实时日志框 ---
        action_row = QHBoxLayout()
        self._run_btn = QPushButton("开始提取表情包")
        self._run_btn.setMinimumHeight(36)
        self._run_btn.clicked.connect(self._on_start_extract)
        action_row.addWidget(self._run_btn, stretch=2)

        self._pause_btn = QPushButton("暂停")
        self._pause_btn.setMinimumHeight(36)
        self._pause_btn.setEnabled(False)
        self._pause_btn.setToolTip("在当前步骤安全点暂停后台提取（不计入 ETA 耗时），再次点击继续")
        self._pause_btn.clicked.connect(self.toggle_pause_extract)
        action_row.addWidget(self._pause_btn, stretch=1)

        self._stop_btn = QPushButton("停止")
        self._stop_btn.setMinimumHeight(36)
        self._stop_btn.setEnabled(False)
        self._stop_btn.setToolTip("安全停止当前提取任务，已导出的文件将保留在输出目录")
        self._stop_btn.clicked.connect(self.stop_extract)
        action_row.addWidget(self._stop_btn, stretch=1)

        self._clear_optional_btn = QPushButton("清空全部非必选项")
        self._clear_optional_btn.setToolTip(
            "一键将全部非必选项重置为不限制/不勾选，仅保留已填的输入视频与输出目录"
        )
        self._clear_optional_btn.clicked.connect(self.reset_optional_fields)
        action_row.addWidget(self._clear_optional_btn, stretch=1)

        self._open_out_btn = QPushButton("打开输出目录")
        self._open_out_btn.setEnabled(False)
        self._open_out_btn.clicked.connect(self._open_output_folder)
        action_row.addWidget(self._open_out_btn, stretch=1)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("%p%")
        self._progress.setTextVisible(True)
        self._progress.setVisible(False)
        action_row.addWidget(self._progress, stretch=2)
        outer.addLayout(action_row)

        self._status_label = QLabel("就绪：请选择视频并点击「开始提取表情包」。")
        outer.addWidget(self._status_label)

        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumHeight(160)
        self._log_box.setPlaceholderText("后台分析与导出日志将实时显示在这里...")
        outer.addWidget(self._log_box, stretch=1)

    # ------------------------------------------------------------------
    # 拖放与文件选择
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            local_file = urls[0].toLocalFile()
            if local_file:
                self._set_video_path(local_file)
                event.acceptProposedAction()
                return
        super().dropEvent(event)

    def _set_video_path(self, path: str) -> None:
        self._video_edit.setText(path)
        self._probe_embedded_subtitles()

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择本地动漫视频",
            "",
            "视频文件 (*.mkv *.mp4 *.mov *.avi *.webm);;所有文件 (*)",
        )
        if path:
            self._set_video_path(path)

    def _choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if folder:
            self._out_dir_edit.setText(folder)

    def _choose_external_subtitle(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择外挂字幕文件",
            "",
            "字幕文件 (*.ass *.ssa *.srt *.vtt);;所有文件 (*)",
        )
        if path:
            self._ext_sub_edit.setText(path)

    # ------------------------------------------------------------------
    # 界面联动逻辑
    # ------------------------------------------------------------------

    def _update_mode_visibility(self) -> None:
        is_gif = self._mode_gif_rb.isChecked()
        self._static_group.setVisible(not is_gif)
        self._gif_group.setVisible(is_gif)
        # 动态表情包模式不提供风景选项，隐藏风景复选框并按人物+动物重新同步「全部」
        self._cb_scenery.setVisible(not is_gif)
        self._syncing_subjects = True
        try:
            if is_gif:
                self._cb_scenery.setChecked(False)
                if not self._cb_human.isChecked() and not self._cb_animal.isChecked():
                    self._cb_human.setChecked(True)
                    self._cb_animal.setChecked(True)
                elif self._cb_human.isChecked() and not self._cb_animal.isChecked():
                    # 切换动图模式时自动勾上人物+动物统一主体（延续方案 A 体验）
                    self._cb_animal.setChecked(True)
                self._cb_all.setChecked(
                    self._cb_human.isChecked() and self._cb_animal.isChecked()
                )
            else:
                self._cb_all.setChecked(
                    self._cb_human.isChecked()
                    and self._cb_animal.isChecked()
                    and self._cb_scenery.isChecked()
                )
        finally:
            self._syncing_subjects = False

    def _on_subject_all_toggled(self, checked: bool) -> None:
        """勾选「全部」时自动联动全选当前模式支持的全部主体（静图三项 / 动图人物+动物）。"""
        if self._syncing_subjects:
            return
        self._syncing_subjects = True
        try:
            if checked:
                self._cb_human.setChecked(True)
                self._cb_animal.setChecked(True)
                if not self._mode_gif_rb.isChecked():
                    self._cb_scenery.setChecked(True)
                else:
                    self._cb_scenery.setChecked(False)
        finally:
            self._syncing_subjects = False

    def _on_concrete_subject_toggled(self, _checked: bool) -> None:
        """当前模式可用主体全勾时自动勾上「全部」，取消任意一项时自动取消「全部」。"""
        if self._syncing_subjects:
            return
        self._syncing_subjects = True
        try:
            if self._mode_gif_rb.isChecked():
                all_selected = self._cb_human.isChecked() and self._cb_animal.isChecked()
            else:
                all_selected = (
                    self._cb_human.isChecked()
                    and self._cb_animal.isChecked()
                    and self._cb_scenery.isChecked()
                )
            self._cb_all.setChecked(all_selected)
        finally:
            self._syncing_subjects = False

    def _apply_expr_preset(self, preset: ExpressionPreset) -> None:
        self._syncing_expr = True
        try:
            if preset is ExpressionPreset.UNLIMITED:
                self._expr_unlimited = True
                self._expr_slider.setEnabled(False)
                self._expr_value_label.setText("不区分 (unlimited)")
            else:
                self._expr_unlimited = False
                self._expr_slider.setEnabled(True)
                val = EXPRESSION_PRESET_VALUES[preset]
                self._expr_slider.setValue(int(round(val * 100)))
                self._expr_value_label.setText(f"{val:.2f} ({preset.value})")
        finally:
            self._syncing_expr = False

    def _on_expr_slider_changed(self, value: int) -> None:
        if self._syncing_expr:
            return
        self._expr_unlimited = False
        pref = value / 100.0
        tag = "low" if pref <= 0.32 else ("high" if pref >= 0.68 else "medium")
        self._expr_value_label.setText(f"{pref:.2f} ({tag})")

    def _has_subtitle_source(self) -> bool:
        """判断当前是否检测到软字幕，或用户显式提供了外挂字幕/硬字幕估算。"""
        return bool(
            self._has_detected_soft_sub
            or self._ext_sub_edit.text().strip()
            or self._hard_sub_cb.isChecked()
        )

    def _update_subtitle_controls_enabled(self) -> None:
        """未检测到字幕时将字幕筛选栏置灰并显示「不限制字幕」，检测到字幕后恢复可用模式。"""
        enabled = self._has_subtitle_source()
        if not enabled:
            if self._sub_controls_were_enabled:
                cur_data = self._sub_mode_combo.currentData()
                if cur_data is not None:
                    self._saved_active_sub_mode = SubtitleMode(cur_data)
            unlimited_idx = self._sub_mode_combo.findData(SubtitleMode.UNLIMITED)
            if unlimited_idx >= 0:
                self._sub_mode_combo.setCurrentIndex(unlimited_idx)
        elif not self._sub_controls_were_enabled:
            restore_idx = self._sub_mode_combo.findData(self._saved_active_sub_mode)
            if restore_idx >= 0:
                self._sub_mode_combo.setCurrentIndex(restore_idx)

        self._sub_controls_were_enabled = enabled
        self._sub_mode_combo.setEnabled(enabled)
        self._sub_strict_cb.setEnabled(enabled)
        self._burn_sub_cb.setEnabled(enabled)
        if not enabled:
            self._sub_hint_label.setText(
                "未检测到软字幕：字幕筛选已自动置灰并默认设为「不限制字幕」（如需启用可手动选外挂字幕或勾选硬字幕估算）。"
            )
        elif self._has_detected_soft_sub:
            self._sub_hint_label.setText("已检测到可用软字幕，可自由选择筛选模式与烧录选项。")
        elif self._ext_sub_edit.text().strip():
            self._sub_hint_label.setText("已指定外挂字幕文件，字幕筛选与烧录已启用。")
        else:
            self._sub_hint_label.setText("已开启传统 CV 硬字幕估算，字幕筛选模式已启用。")

    def reset_optional_fields(self) -> None:
        """一键清空全部非必选项（仅保留输入视频与输出目录），所有可选过滤重置为不限制。"""
        self._start_edit.clear()
        self._end_edit.clear()
        self._max_export_spin.setValue(0)
        self._emotions_edit.clear()
        self._ext_sub_edit.clear()
        self._sub_track_combo.setCurrentIndex(0)
        self._sub_strict_cb.setChecked(False)
        self._hard_sub_cb.setChecked(False)
        self._burn_sub_cb.setChecked(False)
        self._saved_active_sub_mode = SubtitleMode.UNLIMITED
        unlimited_sub_idx = self._sub_mode_combo.findData(SubtitleMode.UNLIMITED)
        if unlimited_sub_idx >= 0:
            self._sub_mode_combo.setCurrentIndex(unlimited_sub_idx)

        is_gif = self._mode_gif_rb.isChecked()
        self._syncing_subjects = True
        try:
            self._cb_human.setChecked(True)
            self._cb_animal.setChecked(True)
            self._cb_scenery.setChecked(not is_gif)
            self._cb_all.setChecked(True)
        finally:
            self._syncing_subjects = False
        self._apply_expr_preset(ExpressionPreset.UNLIMITED)

        self._crop_subject_cb.setChecked(False)
        self._static_ratio_combo.setCurrentText("")
        self._gif_ratio_combo.setCurrentText("")
        self._gif_mb_spin.setValue(0.0)
        self._single_clip_cb.setChecked(False)
        self._auto_db_cb.setChecked(False)
        self._update_subtitle_controls_enabled()
        self._status_label.setText(
            "已清空全部非必选项（仅保留输入视频与输出目录，全部按不限制/不区分处理）。"
        )

    def append_log(self, line: str) -> None:
        """向底部实时日志框追加一行日志。"""
        self._log_box.appendPlainText(line)

    # ------------------------------------------------------------------
    # 内嵌多轨字幕 + 同目录外挂字幕扫描
    # ------------------------------------------------------------------

    def _probe_embedded_subtitles(self) -> None:
        video_text = self._video_edit.text().strip()
        if not video_text or not Path(video_text).is_file():
            self._has_detected_soft_sub = False
            self._update_subtitle_controls_enabled()
            return
        if self._probe_worker is not None and self._probe_worker.isRunning():
            return

        def _probe_all(vpath: str) -> tuple[list[EmbeddedSubtitleStreamInfo], Path | None]:
            return (list_embedded_subtitles(vpath), discover_external_subtitle(vpath))

        self._status_label.setText("正在扫描视频内嵌字幕轨道与同目录外挂字幕...")
        worker = FunctionWorker(_probe_all, video_text, parent=self)
        worker.succeeded.connect(self._on_subtitles_probed)
        worker.failed.connect(
            lambda msg, _tb: self._status_label.setText(f"字幕轨扫描提示: {msg}")
        )
        self._probe_worker = worker
        worker.start()

    def _on_subtitles_probed(
        self,
        probe_result: tuple[list[EmbeddedSubtitleStreamInfo], Path | None],
    ) -> None:
        streams, sidecar = probe_result
        self._sub_track_combo.clear()
        self._sub_track_combo.addItem("自动优选（简中 > 繁中 > 日文，避让注释轨）", None)
        best = select_best_embedded_subtitle(streams)
        for st in streams:
            label = format_embedded_track_label(st)
            if best is not None and st.stream_index == best.stream_index:
                label += " [推荐]"
            self._sub_track_combo.addItem(label, st.stream_index)

        self._has_detected_soft_sub = (best is not None) or (sidecar is not None)
        self._update_subtitle_controls_enabled()

        if best is not None:
            self._status_label.setText(
                f"已探测到 {len(streams)} 条内嵌字幕轨（默认推荐轨 #{best.stream_index}，可在下拉框手动切轨）。"
            )
        elif sidecar is not None:
            self._status_label.setText(f"已自动发现同目录外挂字幕：{sidecar.name}。")
        elif streams:
            self._status_label.setText(
                f"检测到 {len(streams)} 条位图字幕轨（如蓝光 PGS），无文本软字幕，默认按无字幕处理。"
            )
        else:
            self._status_label.setText("未检测到软字幕：字幕筛选栏已自动置灰，默认按无字幕情形处理。")

    # ------------------------------------------------------------------
    # 组装任务规格并启动后台提取
    # ------------------------------------------------------------------

    def _parse_optional_float(self, text: str, field_label: str) -> float | None:
        cleaned = text.strip()
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError as exc:
            raise ValueError(f"{field_label}必须为数字，当前输入: {cleaned!r}") from exc

    def build_task_spec(self) -> ExtractTaskSpec:
        """收集当前界面所有控件状态构造 ``ExtractTaskSpec``。"""
        is_gif = self._mode_gif_rb.isChecked()
        subjects: list[SubjectCategory] = []
        if is_gif:
            if self._cb_all.isChecked():
                subjects.extend([SubjectCategory.HUMAN, SubjectCategory.ANIMAL])
            else:
                if self._cb_human.isChecked():
                    subjects.append(SubjectCategory.HUMAN)
                if self._cb_animal.isChecked():
                    subjects.append(SubjectCategory.ANIMAL)
        else:
            if self._cb_all.isChecked():
                subjects.append(SubjectCategory.ALL)
            else:
                if self._cb_human.isChecked():
                    subjects.append(SubjectCategory.HUMAN)
                if self._cb_animal.isChecked():
                    subjects.append(SubjectCategory.ANIMAL)
                if self._cb_scenery.isChecked():
                    subjects.append(SubjectCategory.SCENERY)

        pref = self._expr_slider.value() / 100.0
        if self._expr_unlimited:
            preset = ExpressionPreset.UNLIMITED
            pref = EXPRESSION_PRESET_VALUES[ExpressionPreset.UNLIMITED]
        else:
            preset = (
                ExpressionPreset.LOW
                if pref <= 0.32
                else (ExpressionPreset.HIGH if pref >= 0.68 else ExpressionPreset.MEDIUM)
            )
        max_exp = self._max_export_spin.value()
        max_mb = self._gif_mb_spin.value()

        sub_enabled = self._has_subtitle_source()
        effective_sub_mode = (
            SubtitleMode(self._sub_mode_combo.currentData())
            if sub_enabled
            else SubtitleMode.UNLIMITED
        )
        effective_sub_strict = self._sub_strict_cb.isChecked() if sub_enabled else False
        effective_burn_sub = self._burn_sub_cb.isChecked() if sub_enabled else False

        return ExtractTaskSpec(
            mode=(
                ExtractMode.ANIMATED_GIF
                if self._mode_gif_rb.isChecked()
                else ExtractMode.STATIC_IMAGE
            ),
            video_path=self._video_edit.text().strip(),
            output_dir=self._out_dir_edit.text().strip(),
            use_ai=self._use_ai_cb.isChecked(),
            subjects=tuple(subjects),
            expression_preset=preset,
            expression_preference=pref,
            emotions_text=self._emotions_edit.text().strip(),
            subtitle_mode=effective_sub_mode,
            subtitle_strict=effective_sub_strict,
            external_subtitle_path=self._ext_sub_edit.text().strip(),
            embedded_subtitle_track=self._sub_track_combo.currentData(),
            detect_hard_subtitle=self._hard_sub_cb.isChecked(),
            burn_subtitle=effective_burn_sub,
            start_sec=self._parse_optional_float(self._start_edit.text(), "起始秒"),
            end_sec=self._parse_optional_float(self._end_edit.text(), "结束秒"),
            analysis_preset=AnalysisPreset(self._preset_combo.currentData()),
            device_preference=DevicePreference(self._device_combo.currentData()),
            models_dir=self._models_dir,
            max_exports=max_exp if max_exp > 0 else None,
            image_format=ImageFormat(self._img_fmt_combo.currentData()),
            crop_subject=self._crop_subject_cb.isChecked(),
            aspect_ratio=(
                self._gif_ratio_combo.currentText().strip()
                if is_gif
                else self._static_ratio_combo.currentText().strip()
            ),
            crop_padding=(
                float(self._gif_padding_spin.value())
                if is_gif
                else float(self._padding_spin.value())
            ),
            crop_strategy=CropTargetStrategy(self._crop_strategy_combo.currentData()),
            crop_target_index=int(self._target_index_spin.value()),
            animated_format=AnimatedFormat(self._anim_fmt_combo.currentData()),
            gif_crop_mode=GifCropMode(self._gif_mode_combo.currentData()),
            gif_fps=int(self._gif_fps_spin.value()),
            gif_max_duration_sec=float(self._gif_dur_spin.value()),
            gif_max_width=int(self._gif_size_spin.value()),
            gif_max_height=int(self._gif_size_spin.value()),
            gif_max_size_mb=max_mb if max_mb > 0.0 else None,
            single_clip=self._single_clip_cb.isChecked(),
            auto_save_db=self._auto_db_cb.isChecked(),
            db_path=self._db_path_edit.text().strip(),
        )

    def _on_start_extract(self) -> None:
        if self._extract_worker is not None and self._extract_worker.isRunning():
            QMessageBox.warning(self, "任务运行中", "当前已有提取任务正在后台执行，请稍候。")
            return

        try:
            spec = self.build_task_spec()
            spec.validate()
        except Exception as exc:
            QMessageBox.warning(self, "参数检查未通过", str(exc))
            return

        self._log_box.clear()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._last_output_dir = Path(spec.output_dir)
        control = TaskControl()
        self._extract_control = control
        self._set_running(True, f"正在后台提取：{Path(spec.video_path).name} ...")
        worker = FunctionWorker(
            execute_extract_task,
            spec,
            inject_progress_callback=True,
            task_control=control,
            parent=self,
        )
        worker.progress_updated.connect(self._on_extract_progress)
        worker.succeeded.connect(self._on_extract_succeeded)
        worker.cancelled.connect(self._on_extract_cancelled)
        worker.failed.connect(self._on_extract_failed)
        self._extract_worker = worker
        worker.start()

    def toggle_pause_extract(self) -> bool:
        """在提取运行中切换暂停与继续，返回切换后的暂停状态。"""
        control = self._extract_control
        if control is None or control.is_cancelled:
            return False
        if control.is_paused:
            control.resume()
            self._pause_btn.setText("暂停")
            self._status_label.setText(
                f"已恢复提取（当前进度 {self._progress.value()}%）..."
            )
            return False
        control.pause()
        self._pause_btn.setText("继续")
        self._status_label.setText(
            f"已暂停（当前进度 {self._progress.value()}%），点击「继续」恢复提取或点「停止」结束任务。"
        )
        return True

    def stop_extract(self) -> bool:
        """向正在运行或暂停中的提取任务发送安全停止指令。"""
        control = self._extract_control
        if control is None:
            return False
        control.cancel()
        self._pause_btn.setEnabled(False)
        self._stop_btn.setEnabled(False)
        self._status_label.setText("正在安全停止当前提取任务，请稍候...")
        return True

    def cleanup(self) -> None:
        """窗口关闭时安全停止后台提取任务，避免残留子进程。"""
        if self._extract_control is not None:
            self._extract_control.cancel()
        if self._extract_worker is not None and self._extract_worker.isRunning():
            self._extract_worker.wait(1500)

    def _on_extract_progress(self, event: object) -> None:
        if isinstance(event, ProgressEvent):
            self._progress.setValue(max(0, min(100, int(round(event.overall_percent)))))
            if self._extract_control is not None and self._extract_control.is_paused:
                self._status_label.setText(
                    f"已暂停（当前进度 {self._progress.value()}%），点击「继续」恢复提取。"
                )
            elif self._extract_control is not None and self._extract_control.is_cancelled:
                self._status_label.setText("正在安全停止当前提取任务，请稍候...")
            else:
                self._status_label.setText(event.format_status_text())

    def _set_running(self, running: bool, status_text: str) -> None:
        self._run_btn.setEnabled(not running)
        self._clear_optional_btn.setEnabled(not running)
        self._pause_btn.setEnabled(running)
        self._stop_btn.setEnabled(running)
        if not running:
            self._pause_btn.setText("暂停")
            self._extract_control = None
        self._progress.setVisible(running)
        self._status_label.setText(status_text)

    def _on_extract_cancelled(self, reason: str) -> None:
        if self._last_output_dir is not None and self._last_output_dir.exists():
            self._open_out_btn.setEnabled(True)
        self._set_running(False, f"提取已停止：{reason}（已导出的文件保留在输出目录）")
        self.append_log(f"[已停止] {reason}")
        QMessageBox.information(
            self,
            "任务已停止",
            f"{reason}\n\n在停止前已导出的图片/动图文件均已完好保留在输出目录中。",
        )

    def _on_extract_succeeded(self, summary: ExtractTaskSummary) -> None:
        self._last_output_dir = summary.output_dir
        self._open_out_btn.setEnabled(True)
        extra_lines = [summary.detail_text]
        if summary.subtitle_summary:
            extra_lines.append(f"字幕来源：{summary.subtitle_summary}")
        if summary.db_path is not None:
            extra_lines.append(
                f"已自动入库 SQLite：{summary.imported_db_count} 条 -> {summary.db_path}"
            )
            self.library_updated.emit(str(summary.db_path))
        extra_lines.append(f"输出目录：{summary.output_dir}")
        self._set_running(False, summary.detail_text)
        QMessageBox.information(self, "提取完成", "\n".join(extra_lines))

    def _on_extract_failed(self, err_msg: str, tb_text: str) -> None:
        self._set_running(False, f"提取失败：{err_msg}")
        self.append_log(f"[错误] {err_msg}\n{tb_text}")
        QMessageBox.critical(self, "提取失败", err_msg)

    def _open_output_folder(self) -> None:
        if self._last_output_dir is not None and self._last_output_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_output_dir.resolve())))
