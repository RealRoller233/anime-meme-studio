"""跨平台统一进度汇报与 EWMA 平滑 ETA 剩余时间估算模块（纯 Python，严禁导入 PySide6）。

通过按阶段权重映射 ``0% ~ 100%`` 整体进度，结合指数滑动平均（EWMA）速率估算，
既避免瞬时波动导致 ETA 剧烈跳动，又能快速响应后半段提速或减速，供 CLI、GUI 与基准脚本共用。
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from anime_meme.core.exceptions import TaskCancelledError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ProgressEvent:
    """单次进度回报快照。"""

    stage: str
    stage_label: str
    current: int
    total: int
    overall_percent: float
    elapsed_sec: float
    eta_sec: float | None
    message: str = ""

    def format_status_text(self) -> str:
        """格式化为适合桌面状态栏或终端单行展示的中文文案。"""
        pct = max(0.0, min(100.0, self.overall_percent))
        count_part = f" ({self.current}/{self.total})" if self.total > 0 else ""
        eta_part = f" | 预计剩余：{format_eta(self.eta_sec)}" if pct < 100.0 else " | 已完成"
        tail = f" — {self.message}" if self.message else ""
        return f"[{pct:5.1f}%] {self.stage_label}{count_part}{eta_part}{tail}"


ProgressCallback = Callable[[ProgressEvent], None]


class TaskControl:
    """跨线程协作式任务控制原语（支持暂停 / 继续 / 停止，并精确累计暂停耗时以保准 ETA）。"""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._cancel_event = threading.Event()
        self._paused_total_sec = 0.0
        self._pause_started_at: float | None = None

    @property
    def is_paused(self) -> bool:
        """当前是否处于暂停状态（已取消时恒为 False）。"""
        return (not self._cancel_event.is_set()) and (not self._resume_event.is_set())

    @property
    def is_cancelled(self) -> bool:
        """当前是否已收到停止（取消）指令。"""
        return self._cancel_event.is_set()

    @property
    def paused_duration_sec(self) -> float:
        """累计已暂停时长（秒），用于从进度计时器中扣除暂停等待时间。"""
        with self._lock:
            extra = (
                max(0.0, self._clock() - self._pause_started_at)
                if self._pause_started_at is not None
                else 0.0
            )
            return self._paused_total_sec + extra

    def pause(self) -> None:
        """请求任务在下一个安全检查点挂起暂停。"""
        with self._lock:
            if self._cancel_event.is_set():
                return
            if self._pause_started_at is None:
                self._pause_started_at = self._clock()
            self._resume_event.clear()

    def resume(self) -> None:
        """恢复已暂停的任务继续运行。"""
        with self._lock:
            if self._pause_started_at is not None:
                self._paused_total_sec += max(0.0, self._clock() - self._pause_started_at)
                self._pause_started_at = None
            self._resume_event.set()

    def cancel(self) -> None:
        """请求任务在下一个安全检查点终止（同时自动唤醒暂停等待，杜绝死锁）。"""
        with self._lock:
            self._cancel_event.set()
            if self._pause_started_at is not None:
                self._paused_total_sec += max(0.0, self._clock() - self._pause_started_at)
                self._pause_started_at = None
            self._resume_event.set()

    def checkpoint(self) -> None:
        """在循环安全点检查暂停与停止状态：暂停则低耗阻塞等待，停止则抛出 ``TaskCancelledError``。"""
        if self._cancel_event.is_set():
            raise TaskCancelledError("用户已停止任务。")
        while not self._resume_event.is_set():
            if self._cancel_event.is_set():
                raise TaskCancelledError("用户已停止任务。")
            self._resume_event.wait(timeout=0.05)
        if self._cancel_event.is_set():
            raise TaskCancelledError("用户已停止任务。")


def format_eta(eta_sec: float | None) -> str:
    """将剩余秒数格式化为通俗易懂的中文时长文本。"""
    if eta_sec is None or not math.isfinite(eta_sec) or eta_sec < 0.0:
        return "估算中..."
    if eta_sec <= 0.5:
        return "即将完成"
    total_sec = int(round(eta_sec))
    if total_sec < 60:
        return f"约 {total_sec} 秒"
    mins, secs = divmod(total_sec, 60)
    if mins < 60:
        return f"约 {mins} 分 {secs:02d} 秒"
    hours, rem_mins = divmod(mins, 60)
    return f"约 {hours} 小时 {rem_mins:02d} 分"


class ProgressTracker:
    """多阶段加权进度追踪器（内置 EWMA 平滑 ETA 与回调节流）。"""

    def __init__(
        self,
        callback: ProgressCallback | None,
        stage_weights: Sequence[tuple[str, str, float]],
        *,
        min_emit_interval_sec: float = 0.08,
        ewma_alpha: float = 0.35,
        clock: Callable[[], float] | None = None,
        task_control: TaskControl | None = None,
    ) -> None:
        self._callback = callback
        self._min_emit_interval = max(0.0, float(min_emit_interval_sec))
        self._alpha = max(0.05, min(0.95, float(ewma_alpha)))
        self._clock = clock if clock is not None else time.monotonic
        self._task_control = task_control

        # 归一化各阶段权重，计算累计偏移 [start, end]
        total_w = sum(max(0.0, float(w)) for _, _, w in stage_weights) or 1.0
        self._stages: dict[str, tuple[str, float, float]] = {}
        cursor = 0.0
        for key, label, weight in stage_weights:
            norm_w = max(0.0, float(weight)) / total_w
            self._stages[key] = (label, cursor, cursor + norm_w)
            cursor += norm_w

        now = self._active_now()
        self._start_time = now
        self._last_emit_time = now - self._min_emit_interval - 1.0
        self._last_sample_time = now
        self._last_sample_frac = 0.0
        self._ewma_rate: float | None = None
        self._max_frac = 0.0
        self._last_stage: str | None = None

    def _active_now(self) -> float:
        """返回扣除暂停时长后的有效运行时间轴，避免用户暂停导致 ETA 失真。"""
        paused = (
            self._task_control.paused_duration_sec
            if self._task_control is not None
            else 0.0
        )
        return self._clock() - paused

    def _compute_eta(self, frac: float, now: float) -> float | None:
        if frac >= 0.999:
            return 0.0
        elapsed = max(0.0, now - self._start_time)
        if frac < 0.015 or elapsed < 0.15:
            return None

        dt = now - self._last_sample_time
        df = frac - self._last_sample_frac
        if dt >= 0.05 and df > 1e-6:
            inst_rate = df / dt
            if self._ewma_rate is None:
                self._ewma_rate = inst_rate
            else:
                self._ewma_rate = self._alpha * inst_rate + (1.0 - self._alpha) * self._ewma_rate
            self._last_sample_time = now
            self._last_sample_frac = frac

        avg_rate = frac / elapsed if elapsed > 0.0 else 0.0
        # 将平滑瞬时速率与全局平均速率融合，兼顾抗抖动与后半段自适应
        if self._ewma_rate is not None and self._ewma_rate > 1e-9:
            effective_rate = 0.65 * self._ewma_rate + 0.35 * avg_rate
        else:
            effective_rate = avg_rate

        if effective_rate <= 1e-9:
            return None
        return max(0.0, (1.0 - frac) / effective_rate)

    def update(
        self,
        stage: str,
        current: int,
        total: int,
        *,
        message: str = "",
        force: bool = False,
    ) -> ProgressEvent | None:
        """上报当前阶段进度并按节流策略触发回调。"""
        now = self._active_now()
        label, start_f, end_f = self._stages.get(stage, (stage, 0.0, 1.0))
        safe_total = max(0, int(total))
        safe_cur = max(0, min(int(current), safe_total)) if safe_total > 0 else max(0, int(current))
        stage_ratio = (safe_cur / safe_total) if safe_total > 0 else (1.0 if force else 0.0)
        raw_frac = start_f + (end_f - start_f) * max(0.0, min(1.0, stage_ratio))
        # 单调不倒退，防止用户看到进度条往回跳
        frac = max(self._max_frac, min(1.0, raw_frac))
        self._max_frac = frac

        stage_changed = stage != self._last_stage
        is_stage_done = safe_total > 0 and safe_cur >= safe_total
        if (
            not force
            and not stage_changed
            and not is_stage_done
            and (now - self._last_emit_time) < self._min_emit_interval
        ):
            return None

        eta = self._compute_eta(frac, now)
        event = ProgressEvent(
            stage=stage,
            stage_label=label,
            current=safe_cur,
            total=safe_total,
            overall_percent=round(frac * 100.0, 2),
            elapsed_sec=max(0.0, now - self._start_time),
            eta_sec=eta,
            message=message,
        )
        self._last_emit_time = now
        self._last_stage = stage

        if self._callback is not None:
            try:
                self._callback(event)
            except Exception as exc:
                logger.warning("进度回调函数执行异常（已忽略以免中断主流程）: %s", exc)
        return event

    def finish(self, message: str = "全部完成") -> ProgressEvent | None:
        """强制发送 100% 完成事件。"""
        self._max_frac = 1.0
        now = self._active_now()
        event = ProgressEvent(
            stage="done",
            stage_label="处理完成",
            current=1,
            total=1,
            overall_percent=100.0,
            elapsed_sec=max(0.0, now - self._start_time),
            eta_sec=0.0,
            message=message,
        )
        self._last_emit_time = now
        self._last_stage = "done"
        if self._callback is not None:
            try:
                self._callback(event)
            except Exception as exc:
                logger.warning("进度完成回调异常: %s", exc)
        return event
