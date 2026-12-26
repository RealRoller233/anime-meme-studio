"""PySide6 后台工作线程、进度信号桥接、异步缩略图加载池与实时日志转发器。

所有耗时操作（视频解码、ONNX 推理、FFmpeg 编码、字幕轨扫描、模型下载、缩略图缩放）均通过
``QThread`` 在后台线程运行，并通过 Qt 信号槽安全回传结果、进度与日志，
确保桌面主窗口始终丝滑响应不卡死。
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal
from PySide6.QtGui import QImage

from anime_meme.core.exceptions import TaskCancelledError
from anime_meme.core.progress import TaskControl


class FunctionWorker(QThread):
    """通用后台函数执行线程，支持实时进度回调与协作式暂停/停止信号。"""

    succeeded = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal(str)
    progress_updated = Signal(object)

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        inject_progress_callback: bool = False,
        task_control: TaskControl | None = None,
        parent: QObject | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._args = args
        self._inject_progress = inject_progress_callback
        self._task_control = task_control
        self._kwargs = dict(kwargs)

    @property
    def task_control(self) -> TaskControl | None:
        """返回当前线程绑定的协作式任务控制器。"""
        return self._task_control

    def _emit_progress(self, event: object) -> None:
        """由核心流水线调用的线程安全进度转发回调。"""
        self.progress_updated.emit(event)

    def run(self) -> None:
        """在独立后台线程中执行目标函数，捕获取消与异常避免崩溃主进程。"""
        call_kwargs = dict(self._kwargs)
        if self._inject_progress:
            call_kwargs["progress_callback"] = self._emit_progress
        if self._task_control is not None:
            call_kwargs["task_control"] = self._task_control
        try:
            result = self._fn(*self._args, **call_kwargs)
        except TaskCancelledError as exc:
            self.cancelled.emit(str(exc) or "用户已停止任务。")
            return
        except Exception as exc:
            self.failed.emit(str(exc), traceback.format_exc())
            return
        self.succeeded.emit(result)


class ThumbnailLoaderWorker(QThread):
    """素材库后台异步缩略图加载线程（仅在后台生成线程安全的 ``QImage``，分批回传主线程）。"""

    # (generation_id, [(asset_id, cache_key_str, mtime_ns, QImage), ...])
    batch_ready = Signal(int, list)

    def __init__(
        self,
        generation: int,
        requests: Sequence[tuple[int, Path, int, int]],
        *,
        batch_size: int = 12,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._generation = int(generation)
        self._requests = list(requests)
        self._batch_size = max(1, int(batch_size))

    def run(self) -> None:
        batch: list[tuple[int, str, int, QImage]] = []
        for asset_id, file_path, width, height in self._requests:
            if self.isInterruptionRequested():
                return
            if not file_path.exists():
                continue
            try:
                mtime_ns = file_path.stat().st_mtime_ns
            except OSError:
                continue

            img = QImage(str(file_path))
            if img.isNull():
                continue
            scaled = img.scaled(
                QSize(width, height),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            cache_key = f"{file_path}:{width}x{height}"
            batch.append((asset_id, cache_key, mtime_ns, scaled))
            if len(batch) >= self._batch_size:
                self.batch_ready.emit(self._generation, batch)
                batch = []

        if batch and not self.isInterruptionRequested():
            self.batch_ready.emit(self._generation, batch)


class _LogBridge(QObject):
    """线程安全的日志信号桥接对象。"""

    log_emitted = Signal(str)


class QtLogHandler(logging.Handler):
    """将 ``anime_meme`` 日志系统记录安全转发至 Qt 界面日志文本框。"""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(level=logging.INFO)
        self.bridge = _LogBridge(parent)
        self.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.bridge.log_emitted.emit(msg)
        except RuntimeError:
            # 窗口关闭释放后忽略尾部日志，避免析构竞态报错
            return
