"""PySide6「环境与模型管理」标签页。

展示本机 Python / FFmpeg / ONNX Runtime（CPU / CUDA / DirectML / CoreML）状态，
以及 4 个内置开源动漫 ONNX 模型（``anime_face`` / ``anime_head`` / ``wd_vit_tagger_v3`` / ``ccip``）
的就绪状态，支持一键后台下载与可选 HuggingFace 镜像站配置。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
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
from anime_meme.core.env_check import check_environment
from anime_meme.ui.workers import FunctionWorker


class ModelsAndEnvTab(QWidget):
    """环境体检与本地 ONNX 模型按需下载管理页。"""

    def __init__(self, *, models_dir: str = "models", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._models_dir = models_dir
        self._active_worker: FunctionWorker | None = None
        self._build_ui()
        self.refresh_all()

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

        # 2. 模型目录与镜像设置栏
        cfg_row = QHBoxLayout()
        cfg_row.addWidget(QLabel("模型目录:"))
        self._models_dir_edit = QLineEdit(self._models_dir)
        cfg_row.addWidget(self._models_dir_edit, stretch=2)

        cfg_row.addWidget(QLabel("可选镜像站:"))
        self._endpoint_edit = QLineEdit()
        self._endpoint_edit.setPlaceholderText("留空走默认 HuggingFace，或填 https://hf-mirror.com")
        cfg_row.addWidget(self._endpoint_edit, stretch=3)

        self._refresh_btn = QPushButton("刷新状态")
        self._refresh_btn.clicked.connect(self.refresh_all)
        cfg_row.addWidget(self._refresh_btn)
        root.addLayout(cfg_row)

        # 3. 模型清单表格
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

        # 4. 底部批量下载与状态条
        bottom_row = QHBoxLayout()
        self._download_all_btn = QPushButton("一键下载全部缺失模型")
        self._download_all_btn.clicked.connect(self._on_download_all)
        bottom_row.addWidget(self._download_all_btn)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._progress.setRange(0, 0)
        bottom_row.addWidget(self._progress, stretch=1)

        self._status_label = QLabel("就绪（仅在点击下载时才会联网获取模型）")
        bottom_row.addWidget(self._status_label, stretch=2)
        root.addLayout(bottom_row)

    def refresh_all(self) -> None:
        """刷新系统环境信息与本地 models/ 目录模型状态。"""
        info = check_environment()
        providers = ", ".join(info["onnxruntime_providers"]) or "未安装"
        ffmpeg_text = "可用" if info["ffmpeg_available"] else "未检测到（请安装 ffmpeg）"
        self._env_label.setText(
            f"Python: {info['python_version']}   |   系统: {info['platform_system']}   |   "
            f"FFmpeg: {ffmpeg_text}   |   ONNX 推理后端: {providers}"
        )

        manager = ModelManager(models_dir=self._models_dir_edit.text().strip() or "models")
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
        manager = ModelManager(models_dir=self._models_dir_edit.text().strip() or "models")
        missing_keys = [st.spec.key for st in manager.list_statuses() if not st.installed]
        if not missing_keys:
            QMessageBox.information(self, "模型已齐全", "所有内置 ONNX 模型均已在本地就绪！")
            return
        self._start_download(missing_keys)

    def _start_download(self, keys: list[str]) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.warning(self, "正在下载", "已有模型下载任务正在进行，请等待当前任务完成。")
            return

        models_dir = self._models_dir_edit.text().strip() or "models"
        endpoint = self._endpoint_edit.text().strip() or None

        def _do_download() -> list[str]:
            manager = ModelManager(models_dir=models_dir)
            done: list[str] = []
            for key in keys:
                manager.download_model(key, endpoint=endpoint)
                done.append(key)
            return done

        self._set_busy(True, f"正在后台下载模型: {', '.join(keys)} ...")
        worker = FunctionWorker(_do_download, parent=self)
        worker.succeeded.connect(self._on_download_succeeded)
        worker.failed.connect(self._on_download_failed)
        self._active_worker = worker
        worker.start()

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self._refresh_btn.setEnabled(not busy)
        self._download_all_btn.setEnabled(not busy)
        self._progress.setVisible(busy)
        self._status_label.setText(status_text)

    def _on_download_succeeded(self, keys: list[str]) -> None:
        self._set_busy(False, f"下载完成: {', '.join(keys)}")
        self.refresh_all()
        QMessageBox.information(self, "下载完成", f"以下模型已就绪：\n{', '.join(keys)}")

    def _on_download_failed(self, err_msg: str, _tb: str) -> None:
        self._set_busy(False, f"下载失败: {err_msg}")
        QMessageBox.critical(self, "模型下载失败", err_msg)
