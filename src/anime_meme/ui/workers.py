"""PySide6 后台工作线程与实时日志转发器。

所有耗时操作（视频解码、ONNX 推理、FFmpeg 编码、字幕轨扫描、模型下载）均通过
``FunctionWorker(QThread)`` 在后台线程运行，并通过 Qt 信号槽安全回传结果与日志，
确保桌面主窗口始终丝滑响应不卡死。
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal


class FunctionWorker(QThread):
    """通用后台函数执行线程，完成后通过 Qt 信号回调主线程。"""

    succeeded = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        parent: QObject | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        """在独立后台线程中执行目标函数，捕获所有异常避免崩溃主进程。"""
        try:
            result = self._fn(*self._args, **self._kwargs)
        except Exception as exc:
            self.failed.emit(str(exc), traceback.format_exc())
            return
        self.succeeded.emit(result)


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
