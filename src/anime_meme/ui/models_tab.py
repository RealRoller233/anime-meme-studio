"""PySide6「环境与模型管理」标签页。

展示本机 Python / FFmpeg / ONNX Runtime（CPU / CUDA / DirectML / CoreML）状态，
提供跨平台 FFmpeg 自动探测与自定义路径（支持选文件或解压目录），
以及 4 个内置开源动漫 ONNX 模型的纯标准库直连流式下载（带真实进度条与镜像站切换）。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from anime_meme.core.anime_ai import ModelManager
from anime_meme.core.anime_ai.registry import CN_MIRROR_HF_ENDPOINT
from anime_meme.core.app_paths import resolve_effective_models_dir
from anime_meme.core.env_check import check_environment
from anime_meme.core.ffmpeg_utils import (
    get_configured_ffmpeg_path,
    set_configured_ffmpeg_path,
    verify_ffmpeg_binary,
)
from anime_meme.core.progress import ProgressCallback, ProgressEvent, ProgressTracker
from anime_meme.core.user_settings import load_user_settings, save_user_settings
from anime_meme.ui.workers import FunctionWorker


class ModelsAndEnvTab(QWidget):
    """环境体检、FFmpeg 路径设置与本地 ONNX 模型流式下载管理页。"""

    models_dir_changed = Signal(str)

    def __init__(self, *, models_dir: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        settings = load_user_settings()
        if models_dir is not None and models_dir.strip():
            resolved_dir = resolve_effective_models_dir(models_dir)
        else:
            resolved_dir = resolve_effective_models_dir(settings.models_dir)
        self._models_dir = str(resolved_dir)
        self._initial_endpoint = settings.hf_endpoint
        self._active_worker: FunctionWorker | None = None
        self._build_ui()
        self.refresh_all()

    @property
    def current_models_dir(self) -> str:
        """返回当前生效的本地模型目录路径。"""
        text = self._models_dir_edit.text().strip()
        return str(resolve_effective_models_dir(text))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)

        # 1. 运行环境概览卡片
        env_group = QGroupBox("运行环境状态")
        env_layout = QVBoxLayout(env_group)
        self._env_label = QLabel("正在检测运行环境...")
        self._env_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        env_layout.addWidget(self._env_label)
        root.addWidget(env_group)

        # 2. FFmpeg 路径设置栏（自动探测 Windows 注册表/WinGet/Scoop/Choco 与 macOS Homebrew，亦支持选文件或解压目录）
        ffmpeg_group = QGroupBox(
            "FFmpeg 路径设置（自动检测系统 FFmpeg；Windows / macOS 可选 ffmpeg.exe 或解压后的文件夹）"
        )
        ffmpeg_layout = QVBoxLayout(ffmpeg_group)

        ff_row = QHBoxLayout()
        ff_row.addWidget(QLabel("FFmpeg 路径:"))
        self._ffmpeg_path_edit = QLineEdit(get_configured_ffmpeg_path())
        self._ffmpeg_path_edit.setPlaceholderText(
            "留空 = 自动检测系统 FFmpeg（支持粘贴或选择 ffmpeg.exe / 解压目录）"
        )
        ff_row.addWidget(self._ffmpeg_path_edit, stretch=3)

        browse_ff_btn = QPushButton("选文件...")
        browse_ff_btn.setToolTip("直接选择 ffmpeg.exe（Windows）或 ffmpeg 可执行文件")
        browse_ff_btn.clicked.connect(self._choose_ffmpeg_path)
        ff_row.addWidget(browse_ff_btn)

        browse_ff_dir_btn = QPushButton("选文件夹...")
        browse_ff_dir_btn.setToolTip("选择从 ffmpeg 官网解压后的整个文件夹，程序自动定位 bin/ffmpeg.exe")
        browse_ff_dir_btn.clicked.connect(self._choose_ffmpeg_dir)
        ff_row.addWidget(browse_ff_dir_btn)

        self._save_ffmpeg_btn = QPushButton("测试并保存")
        self._save_ffmpeg_btn.clicked.connect(self._on_save_ffmpeg_path)
        ff_row.addWidget(self._save_ffmpeg_btn)

        self._reset_ffmpeg_btn = QPushButton("恢复自动检测")
        self._reset_ffmpeg_btn.clicked.connect(self._on_reset_ffmpeg_path)
        ff_row.addWidget(self._reset_ffmpeg_btn)
        ffmpeg_layout.addLayout(ff_row)

        self._ffmpeg_detail_label = QLabel("正在检测 FFmpeg...")
        self._ffmpeg_detail_label.setWordWrap(True)
        self._ffmpeg_detail_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        ffmpeg_layout.addWidget(self._ffmpeg_detail_label)
        root.addWidget(ffmpeg_group)

        # 3. 模型目录与镜像站设置栏
        cfg_row = QHBoxLayout()
        cfg_row.addWidget(QLabel("模型目录:"))
        self._models_dir_edit = QLineEdit(self._models_dir)
        self._models_dir_edit.editingFinished.connect(self._on_models_dir_edited)
        cfg_row.addWidget(self._models_dir_edit, stretch=3)

        browse_models_btn = QPushButton("浏览...")
        browse_models_btn.clicked.connect(self._choose_models_dir)
        cfg_row.addWidget(browse_models_btn)

        open_models_btn = QPushButton("打开目录")
        open_models_btn.clicked.connect(self._open_models_dir)
        cfg_row.addWidget(open_models_btn)

        cfg_row.addWidget(QLabel("下载源:"))
        self._endpoint_combo = QComboBox()
        self._endpoint_combo.setEditable(True)
        self._endpoint_combo.addItem("官方源 (huggingface.co)", "")
        self._endpoint_combo.addItem(f"国内镜像 ({CN_MIRROR_HF_ENDPOINT})", CN_MIRROR_HF_ENDPOINT)
        if self._initial_endpoint:
            idx = self._endpoint_combo.findData(self._initial_endpoint)
            if idx >= 0:
                self._endpoint_combo.setCurrentIndex(idx)
            else:
                self._endpoint_combo.setCurrentText(self._initial_endpoint)
        cfg_row.addWidget(self._endpoint_combo, stretch=2)

        self._refresh_btn = QPushButton("刷新状态")
        self._refresh_btn.clicked.connect(self.refresh_all)
        cfg_row.addWidget(self._refresh_btn)
        root.addLayout(cfg_row)

        # 4. 模型清单表格
        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["标识", "模型名称", "开源协议", "体积(MB)", "本地状态", "操作"]
        )
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self._table, stretch=1)

        # 5. 底部批量下载与真实进度条
        bottom_row = QHBoxLayout()
        self._download_all_btn = QPushButton("一键下载全部缺失模型")
        self._download_all_btn.clicked.connect(self._on_download_all)
        bottom_row.addWidget(self._download_all_btn)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("%p%")
        self._progress.setTextVisible(True)
        bottom_row.addWidget(self._progress, stretch=1)

        self._status_label = QLabel("就绪（直连 HTTPS 流式下载，无需 uv 或额外命令行工具）")
        bottom_row.addWidget(self._status_label, stretch=2)
        root.addLayout(bottom_row)

    # ------------------------------------------------------------------
    # FFmpeg 路径选择、验证与持久化
    # ------------------------------------------------------------------

    def _choose_ffmpeg_path(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 FFmpeg 可执行文件",
            "",
            "FFmpeg 可执行文件 (ffmpeg.exe ffmpeg);;所有文件 (*)",
        )
        if path:
            self._ffmpeg_path_edit.setText(path)

    def _choose_ffmpeg_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "选择 FFmpeg 解压文件夹（自动查找其中的 bin/ffmpeg.exe）",
        )
        if folder:
            self._ffmpeg_path_edit.setText(folder)

    def apply_ffmpeg_path(self, raw_path: str, *, persist: bool = True) -> tuple[bool, str]:
        """校验并应用 FFmpeg 路径（自动解析解压目录至具体 ffmpeg.exe 并返回校验文案）。"""
        cleaned = raw_path.strip()
        ok, resolved, detail = verify_ffmpeg_binary(cleaned if cleaned else None)
        if not ok:
            self._ffmpeg_detail_label.setText(f"校验未通过：{detail}")
            return (False, detail)

        # 若用户传入的是文件夹或带引号路径，保存解析后的准确可执行文件路径
        value_to_save = resolved if (cleaned and resolved) else ""
        set_configured_ffmpeg_path(value_to_save, persist=persist)
        self._ffmpeg_path_edit.setText(value_to_save)
        self.refresh_all()
        mode_hint = "自定义路径" if value_to_save else "系统自动检测"
        return (True, f"已保存（{mode_hint}）：{resolved}\n{detail}")

    def _on_save_ffmpeg_path(self) -> None:
        ok, msg = self.apply_ffmpeg_path(self._ffmpeg_path_edit.text(), persist=True)
        if ok:
            QMessageBox.information(self, "FFmpeg 设置已保存", msg)
        else:
            QMessageBox.warning(self, "FFmpeg 路径不可用", msg)

    def _on_reset_ffmpeg_path(self) -> None:
        set_configured_ffmpeg_path("", persist=True)
        self._ffmpeg_path_edit.clear()
        self.refresh_all()
        self._status_label.setText("已恢复自动检测系统 FFmpeg。")

    # ------------------------------------------------------------------
    # 模型目录与镜像站管理
    # ------------------------------------------------------------------

    def _resolved_endpoint(self) -> str | None:
        idx = self._endpoint_combo.currentIndex()
        text = self._endpoint_combo.currentText().strip()
        if idx >= 0 and text == self._endpoint_combo.itemText(idx):
            data = str(self._endpoint_combo.itemData(idx) or "").strip()
            return data or None
        return text or None

    def _persist_model_prefs(self) -> None:
        models_dir = self.current_models_dir
        endpoint = self._resolved_endpoint() or ""
        current = load_user_settings()
        updated = replace(current, models_dir=models_dir, hf_endpoint=endpoint)
        save_user_settings(updated)
        self.models_dir_changed.emit(models_dir)

    def _on_models_dir_edited(self) -> None:
        self._persist_model_prefs()
        self.refresh_all()

    def _choose_models_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "选择本地 AI 模型存放目录",
            self.current_models_dir,
        )
        if folder:
            self._models_dir_edit.setText(folder)
            self._persist_model_prefs()
            self.refresh_all()

    def _open_models_dir(self) -> None:
        target = Path(self.current_models_dir)
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    # ------------------------------------------------------------------
    # 环境与模型清单刷新
    # ------------------------------------------------------------------

    def refresh_all(self) -> None:
        """刷新系统环境信息、FFmpeg 解析结果与本地模型目录就绪状态。"""
        info = check_environment()
        providers = ", ".join(info["onnxruntime_providers"]) or "未安装"
        ff_ok, ff_resolved, ff_detail = verify_ffmpeg_binary()
        ffmpeg_text = "可用" if info["ffmpeg_available"] else "未检测到（请在下方指定路径或安装 ffmpeg）"
        self._env_label.setText(
            f"Python: {info['python_version']}   |   系统: {info['platform_system']}   |   "
            f"FFmpeg: {ffmpeg_text}   |   ONNX 推理后端: {providers}"
        )
        if ff_ok and ff_resolved:
            self._ffmpeg_detail_label.setText(f"当前生效：{ff_resolved}  （{ff_detail}）")
        else:
            self._ffmpeg_detail_label.setText(f"当前状态：{ff_detail}")

        manager = ModelManager(models_dir=self.current_models_dir)
        statuses = manager.list_statuses()
        self._table.setRowCount(len(statuses))

        for row_idx, st in enumerate(statuses):
            self._table.setItem(row_idx, 0, QTableWidgetItem(st.spec.key))
            name_item = QTableWidgetItem(st.spec.display_name)
            name_item.setToolTip(f"{st.spec.description}\n仓库: {st.spec.repo_id}")
            self._table.setItem(row_idx, 1, name_item)
            self._table.setItem(row_idx, 2, QTableWidgetItem(st.spec.license_name))
            self._table.setItem(row_idx, 3, QTableWidgetItem(str(st.spec.approx_size_mb)))
            state_text = "已就绪" if st.installed else "未下载"
            self._table.setItem(row_idx, 4, QTableWidgetItem(state_text))

            btn = QPushButton("重新校验" if st.installed else "下载")
            btn.clicked.connect(lambda _checked=False, k=st.spec.key: self._start_download([k]))
            self._table.setCellWidget(row_idx, 5, btn)

    def _on_download_all(self) -> None:
        manager = ModelManager(models_dir=self.current_models_dir)
        missing_keys = [st.spec.key for st in manager.list_statuses() if not st.installed]
        if not missing_keys:
            QMessageBox.information(self, "模型已齐全", "所有内置 ONNX 模型均已在本地就绪！")
            return
        self._start_download(missing_keys)

    def _start_download(self, keys: list[str]) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.warning(self, "正在下载", "已有模型下载任务正在进行，请等待当前任务完成。")
            return

        self._persist_model_prefs()
        models_dir = self.current_models_dir
        endpoint = self._resolved_endpoint()

        def _do_download(progress_callback: ProgressCallback | None = None) -> list[str]:
            manager = ModelManager(models_dir=models_dir)
            weights = [(k, f"下载模型 {k}", float(manager.check_status(k).spec.approx_size_mb)) for k in keys]
            outer_tracker = ProgressTracker(progress_callback, stage_weights=weights)
            done: list[str] = []
            for key in keys:
                def _sub_cb(ev: ProgressEvent, _k: str = key) -> None:
                    outer_tracker.update(
                        _k,
                        int(round(ev.overall_percent * 10)),
                        1000,
                        message=ev.message,
                    )

                manager.download_model(key, endpoint=endpoint, progress_callback=_sub_cb)
                outer_tracker.update(key, 1000, 1000, message=f"{key} 就绪", force=True)
                done.append(key)
            outer_tracker.finish("全部模型下载完成")
            return done

        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._set_busy(True, f"正在后台直连下载模型: {', '.join(keys)} ...")
        worker = FunctionWorker(
            _do_download,
            inject_progress_callback=True,
            parent=self,
        )
        worker.progress_updated.connect(self._on_download_progress)
        worker.succeeded.connect(self._on_download_succeeded)
        worker.failed.connect(self._on_download_failed)
        self._active_worker = worker
        worker.start()

    def _on_download_progress(self, event: object) -> None:
        if isinstance(event, ProgressEvent):
            self._progress.setValue(max(0, min(100, int(round(event.overall_percent)))))
            self._status_label.setText(event.format_status_text())

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self._refresh_btn.setEnabled(not busy)
        self._download_all_btn.setEnabled(not busy)
        self._save_ffmpeg_btn.setEnabled(not busy)
        self._reset_ffmpeg_btn.setEnabled(not busy)
        self._progress.setVisible(busy)
        self._status_label.setText(status_text)

    def _on_download_succeeded(self, keys: list[str]) -> None:
        self._set_busy(False, f"下载完成: {', '.join(keys)}")
        self.refresh_all()
        QMessageBox.information(self, "下载完成", f"以下模型已就绪：\n{', '.join(keys)}")

    def _on_download_failed(self, err_msg: str, _tb: str) -> None:
        self._set_busy(False, f"下载失败: {err_msg}")
        QMessageBox.critical(self, "模型下载失败", err_msg)
