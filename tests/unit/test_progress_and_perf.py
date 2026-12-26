"""Phase 6 进度回调、EWMA 平滑 ETA、ONNX 微批推理与有界并发 GIF 编码单元测试。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import threading
import time

import av
import cv2
import numpy as np
import pytest

from anime_meme.core.anime_ai.ccip import CcipOnnxExtractor
from anime_meme.core.anime_ai.detectors import WdTaggerOnnx, YoloOnnxDetector
from anime_meme.core.anime_ai.runtime import session_supports_dynamic_batch
from anime_meme.core.config import (
    AnimatedFormat,
    AppConfig,
    MediaExportProfile,
)
from anime_meme.core.exceptions import TaskCancelledError
from anime_meme.core.pipeline import run_gif_pipeline, run_mvp_pipeline
from anime_meme.core.progress import (
    ProgressEvent,
    ProgressTracker,
    TaskControl,
    format_eta,
)
from anime_meme.core.subject import OnnxSubjectAnalyzer
from anime_meme.core.video.reader import iter_video_clip_segments


def test_progress_tracker_monotonic_percent_and_ewma_eta() -> None:
    """验证多阶段进度单调递增、EWMA 平滑 ETA 计算、文案格式化与回调异常隔离。"""
    assert format_eta(None) == "估算中..."
    assert format_eta(0.2) == "即将完成"
    assert format_eta(18.0) == "约 18 秒"
    assert format_eta(95.0) == "约 1 分 35 秒"
    assert format_eta(3720.0) == "约 1 小时 02 分"

    now = [100.0]
    events: list[ProgressEvent] = []
    tracker = ProgressTracker(
        events.append,
        stage_weights=(
            ("s1", "阶段一", 0.4),
            ("s2", "阶段二", 0.6),
        ),
        min_emit_interval_sec=0.0,
        clock=lambda: now[0],
    )

    tracker.update("s1", 0, 10, force=True)
    now[0] += 1.0
    tracker.update("s1", 5, 10)
    now[0] += 1.0
    tracker.update("s1", 10, 10)
    now[0] += 1.5
    tracker.update("s2", 5, 10)
    now[0] += 1.5
    tracker.finish("处理完毕")

    percents = [e.overall_percent for e in events]
    assert percents[0] == 0.0
    assert percents[-1] == 100.0
    assert percents == sorted(percents)
    # 中段应产出有限且为正数的平滑 ETA
    mid_event = events[-2]
    assert mid_event.eta_sec is not None and mid_event.eta_sec > 0.0
    assert "预计剩余" in mid_event.format_status_text()
    assert events[-1].eta_sec == 0.0

    # 回调函数抛异常不应中断主流程
    def _broken_cb(_ev: ProgressEvent) -> None:
        raise RuntimeError("boom")

    safe_tracker = ProgressTracker(_broken_cb, (("a", "A", 1.0),), min_emit_interval_sec=0.0)
    safe_tracker.update("a", 1, 2, force=True)
    safe_tracker.finish()


def test_onnx_dynamic_batch_inference_and_fixed_batch_fallback(tmp_path: Path) -> None:
    """验证 YOLO / WD-Tagger / CCIP 微批推理减少调用次数，以及固定 Batch=1 平滑退回。"""

    class _DynamicYoloSession:
        def __init__(self, *, reject_batch: bool = False) -> None:
            self.calls: list[tuple[int, ...]] = []
            self._reject_batch = reject_batch

        @property
        def input_names(self) -> list[str]:
            return ["images"]

        @property
        def input_shapes(self) -> list[list[object]]:
            return [["batch", 3, 640, 640]]

        def run(self, inputs: Mapping[str, np.ndarray]) -> list[np.ndarray]:
            arr = inputs["images"]
            self.calls.append(tuple(arr.shape))
            b = arr.shape[0]
            if self._reject_batch and b > 1:
                raise RuntimeError("fixed batch=1 only")
            out = np.zeros((b, 5, 4), dtype=np.float32)
            for i in range(b):
                out[i, :, 0] = [320.0, 320.0, 120.0, 120.0, 0.92]
            return [out]

    class _DynamicTaggerSession:
        def __init__(self) -> None:
            self.calls: list[tuple[int, ...]] = []

        @property
        def input_names(self) -> list[str]:
            return ["input"]

        @property
        def input_shapes(self) -> list[list[object]]:
            return [[None, 448, 448, 3]]

        def run(self, inputs: Mapping[str, np.ndarray]) -> list[np.ndarray]:
            arr = inputs["input"]
            self.calls.append(tuple(arr.shape))
            b = arr.shape[0]
            probs = np.zeros((b, 4), dtype=np.float32)
            probs[:, 0] = 0.95  # 1girl (cat 0)
            probs[:, 1] = 0.88  # smile (cat 0)
            probs[:, 2] = 0.99  # general_rating (cat 9 -> ignored)
            return [probs]

    class _DynamicCcipSession:
        def __init__(self) -> None:
            self.calls: list[tuple[int, ...]] = []

        @property
        def input_names(self) -> list[str]:
            return ["input"]

        @property
        def input_shapes(self) -> list[list[object]]:
            return [["batch", 3, 384, 384]]

        def run(self, inputs: Mapping[str, np.ndarray]) -> list[np.ndarray]:
            arr = inputs["input"]
            self.calls.append(tuple(arr.shape))
            b = arr.shape[0]
            feats = np.arange(b * 8, dtype=np.float32).reshape(b, 8)
            return [feats]

    csv_path = tmp_path / "selected_tags.csv"
    csv_path.write_text(
        "tag_id,name,category,count\n"
        "1,1girl,0,1000\n"
        "2,smile,0,900\n"
        "3,general,9,9999\n"
        "4,cat,0,500\n",
        encoding="utf-8",
    )

    yolo_sess = _DynamicYoloSession()
    tagger_sess = _DynamicTaggerSession()
    ccip_sess = _DynamicCcipSession()
    assert session_supports_dynamic_batch(yolo_sess) is True
    assert session_supports_dynamic_batch(tagger_sess) is True

    frames = [np.full((120, 160, 3), 200, dtype=np.uint8) for _ in range(4)]

    # 1. OnnxSubjectAnalyzer.analyze_batch 应对 4 帧仅各调 1 次 YOLO 和 1 次 Tagger
    analyzer = OnnxSubjectAnalyzer(
        face_detector=YoloOnnxDetector(yolo_sess, label_kind="face"),
        tagger=WdTaggerOnnx(tagger_sess, csv_path),
    )
    analyses = analyzer.analyze_batch(frames, batch_size=8)
    assert len(analyses) == 4
    assert yolo_sess.calls == [(4, 3, 640, 640)]
    assert tagger_sess.calls == [(4, 448, 448, 3)]
    assert all(a.has_front_face for a in analyses)
    assert all("1girl" in dict(a.top_tags) and "general" not in dict(a.top_tags) for a in analyses)

    # 2. 若动态声明模型实际拒收 B > 1，自动平滑退回单帧推理不报错
    fallback_sess = _DynamicYoloSession(reject_batch=True)
    fallback_det = YoloOnnxDetector(fallback_sess, label_kind="face")
    fb_res = fallback_det.detect_batch(frames[:3], batch_size=8)
    assert len(fb_res) == 3
    assert all(len(dets) == 1 for dets in fb_res)
    assert fallback_sess.calls[0] == (3, 3, 640, 640)
    assert fallback_sess.calls[1:] == [(1, 3, 640, 640)] * 3

    # 3. CCIP 特征提取支持微批
    ccip = CcipOnnxExtractor(ccip_sess)
    embs = ccip.extract_embeddings_batch(frames, batch_size=8)
    assert len(embs) == 4
    assert ccip_sess.calls == [(4, 3, 384, 384)]
    assert embs[0].shape == (8,)


def _make_two_shot_video(path: Path) -> Path:
    fps = 10
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        cctx = getattr(stream, "cctx", stream.codec_context)
        cctx.width = 320
        cctx.height = 180
        cctx.pix_fmt = "yuv420p"
        for idx in range(fps * 4):
            img = np.full((180, 320, 3), (225, 232, 240), dtype=np.uint8)
            if idx < fps * 2:
                cv2.rectangle(img, (20, 90), (120, 180), (35, 65, 150), thickness=-1)
                cv2.circle(img, (70, 65), 32, (248, 220, 200), thickness=-1)
                shift = int(round(np.sin(idx * 0.7) * 18))
                cv2.line(img, (110, 120), (150 + shift, 95), (248, 220, 200), thickness=8)
            else:
                cv2.rectangle(img, (8, 15), (168, 130), (35, 88, 62), thickness=-1)
                cv2.rectangle(img, (195, 88), (305, 180), (185, 55, 70), thickness=-1)
                cv2.circle(img, (250, 62), 34, (250, 225, 208), thickness=-1)
                shift = int(round(np.sin(idx * 0.7) * 18))
                cv2.line(img, (210, 120), (175 + shift, 100), (250, 225, 208), thickness=8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_iter_video_clip_segments_and_concurrent_gif_pipeline_order(tmp_path: Path) -> None:
    """验证单容器重叠滑窗解码、静图/动图进度回调以及并发 GIF 编码严格保持时间线顺序。"""
    vid = _make_two_shot_video(tmp_path / "perf_two_shots.mp4")

    # 1. 单容器重叠窗口解码
    windows = [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)]
    seg_map = dict(iter_video_clip_segments(vid, windows, sample_fps=10.0))
    assert set(seg_map.keys()) == {0, 1, 2}
    assert len(seg_map[0]) >= 15
    assert len(seg_map[1]) >= 15
    assert len(seg_map[2]) >= 15
    assert seg_map[1][0].timestamp_sec >= 0.95
    assert seg_map[2][0].timestamp_sec >= 1.95

    # 2. 静态图进度回调
    mvp_events: list[ProgressEvent] = []
    mvp_rep = run_mvp_pipeline(
        vid,
        output_dir=tmp_path / "mvp_out",
        max_exports=4,
        progress_callback=mvp_events.append,
    )
    assert mvp_rep.exported_count >= 1
    assert len(mvp_events) >= 2
    assert mvp_events[-1].overall_percent == 100.0
    assert mvp_events[-1].eta_sec == 0.0

    # 3. 动图单线程 vs 并发编码结果数量一致且时间线保序
    cfg = AppConfig(
        export=MediaExportProfile(
            animated_format=AnimatedFormat.GIF,
            gif_fps=10,
            gif_max_duration_sec=4.0,
        )
    )
    rep_w1 = run_gif_pipeline(
        vid,
        config=cfg,
        output_dir=tmp_path / "gif_w1",
        encode_workers=1,
    )
    gif_events: list[ProgressEvent] = []
    rep_w2 = run_gif_pipeline(
        vid,
        config=cfg,
        output_dir=tmp_path / "gif_w2",
        encode_workers=2,
        progress_callback=gif_events.append,
    )
    assert rep_w2.exported_count == rep_w1.exported_count == 2
    assert rep_w2.items[0].start_sec < rep_w2.items[1].start_sec
    assert len(gif_events) >= 2
    assert gif_events[-1].overall_percent == 100.0
    assert gif_events[-1].eta_sec == 0.0


def test_task_control_pause_resume_cancel_and_eta_exclusion(tmp_path: Path) -> None:
    """验证暂停/继续、暂停中点停止不死锁、ETA 扣除暂停时长以及静图/动图协作停止。"""
    # 1. 验证暂停 300 秒后恢复，ProgressTracker 有效计时与 ETA 不被暂停拉爆
    now = [10.0]
    ctrl_clock = TaskControl(clock=lambda: now[0])
    events: list[ProgressEvent] = []
    tracker = ProgressTracker(
        events.append,
        (("work", "处理", 1.0),),
        min_emit_interval_sec=0.0,
        clock=lambda: now[0],
        task_control=ctrl_clock,
    )
    tracker.update("work", 0, 10, force=True)
    now[0] += 2.0
    tracker.update("work", 2, 10)  # 20% in 2s -> ~8s remaining

    ctrl_clock.pause()
    now[0] += 300.0  # 暂停整整 5 分钟
    ctrl_clock.resume()
    now[0] += 2.0
    ev_after = tracker.update("work", 4, 10)  # 再跑 2s 到 40%
    assert ev_after is not None
    assert ev_after.elapsed_sec == pytest.approx(4.0, abs=0.01)
    assert ev_after.eta_sec is not None and ev_after.eta_sec < 10.0

    # 2. 验证后台线程挂起在 pause 状态时，cancel() 能立刻唤醒并抛出 TaskCancelledError（无死锁）
    ctrl = TaskControl()
    ctrl.pause()
    caught: list[BaseException] = []
    entered = threading.Event()

    def _worker() -> None:
        entered.set()
        try:
            ctrl.checkpoint()
        except BaseException as exc:
            caught.append(exc)

    th = threading.Thread(target=_worker)
    th.start()
    entered.wait(timeout=1.0)
    time.sleep(0.05)
    assert th.is_alive()
    ctrl.cancel()
    th.join(timeout=1.0)
    assert not th.is_alive()
    assert len(caught) == 1 and isinstance(caught[0], TaskCancelledError)

    # 3. 静图与动图流水线收到已取消的 TaskControl 均应立即抛出 TaskCancelledError
    vid = _make_two_shot_video(tmp_path / "cancel_vid.mp4")
    with pytest.raises(TaskCancelledError):
        run_mvp_pipeline(vid, output_dir=tmp_path / "c_mvp", task_control=ctrl)
    with pytest.raises(TaskCancelledError):
        run_gif_pipeline(vid, output_dir=tmp_path / "c_gif", task_control=ctrl)
