"""跨平台 ONNX 运行时、模型注册表、Letterbox/NMS 与检测器离线单元测试。

本测试完全离线运行，不下载任何外部权重，保证三端 CI 纯 CPU 稳定秒过。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from anime_meme.core.anime_ai.detectors import (
    WdTaggerOnnx,
    YoloOnnxDetector,
    decode_yolo_output,
    letterbox_image,
    nms_boxes,
    preprocess_wd_tagger,
    unletterbox_boxes,
)
from anime_meme.core.anime_ai.registry import (
    BUILTIN_MODELS,
    ModelManager,
    build_model_file_url,
    get_model_spec,
)
from anime_meme.core.progress import ProgressEvent
from anime_meme.core.anime_ai.runtime import CPU_PROVIDER, resolve_providers
from anime_meme.core.config import DevicePreference
from anime_meme.core.exceptions import ConfigError, DependencyError


def test_resolve_providers_priority_and_cpu_fallback() -> None:
    """验证多平台 Provider 优先级解析与无独显自动回退 CPU。"""
    assert resolve_providers(
        DevicePreference.AUTO,
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    assert resolve_providers(
        DevicePreference.AUTO,
        available_providers=["CPUExecutionProvider", "CoreMLExecutionProvider"],
    ) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    # 请求 CUDA 但当前仅 CPU 可用时，应平稳回退 CPU 而不崩溃
    assert resolve_providers(
        DevicePreference.CUDA,
        available_providers=["CPUExecutionProvider"],
    ) == [CPU_PROVIDER]

    assert resolve_providers(
        DevicePreference.CPU,
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == [CPU_PROVIDER]

    with pytest.raises(ConfigError):
        resolve_providers("tpu", available_providers=[CPU_PROVIDER])
    with pytest.raises(DependencyError):
        resolve_providers(DevicePreference.AUTO, available_providers=[])


def test_model_manager_status_and_missing_guidance(tmp_path: Path) -> None:
    """验证模型注册表状态检测、缺失提示及模拟就绪状态。"""
    manager = ModelManager(models_dir=tmp_path / "models")
    statuses = manager.list_statuses()
    assert len(statuses) == len(BUILTIN_MODELS)
    assert all(not st.installed for st in statuses)

    with pytest.raises(DependencyError, match="anime-meme models download"):
        manager.get_model_file("anime_face", "model.onnx")

    # 模拟本地放入模型文件
    face_dir = manager.model_dir("anime_face")
    face_dir.mkdir(parents=True)
    dummy_onnx = face_dir / "model.onnx"
    dummy_onnx.write_bytes(b"dummy")

    assert manager.check_status("anime_face").installed is True
    assert manager.get_model_file("anime_face", "model.onnx") == dummy_onnx

    with pytest.raises(ConfigError):
        get_model_spec("non_existent_model")


def test_model_manager_stdlib_streaming_download_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证纯标准库 HTTPS 流式下载模型（零 huggingface_hub/uv 依赖）、镜像 URL 与真实进度回调。"""
    import io
    import urllib.request

    url = build_model_file_url(
        "deepghs/anime_face_detection",
        "face_detect_v1.4_s/model.onnx",
        endpoint="https://hf-mirror.com/",
    )
    assert url == "https://hf-mirror.com/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/model.onnx"

    payload = b"ONNX-BINARY-DATA" * 1024
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self) -> None:
            self._buf = io.BytesIO(payload)
            self.headers = {"Content-Length": str(len(payload))}

        def read(self, size: int = -1) -> bytes:
            return self._buf.read(size)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 30.0, context: object = None) -> _FakeResp:
        seen_urls.append(getattr(req, "full_url", str(req)))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    events: list[ProgressEvent] = []
    mgr = ModelManager(models_dir=tmp_path / "user_models")
    paths = mgr.download_model(
        "anime_face",
        endpoint="https://hf-mirror.com",
        progress_callback=events.append,
    )
    assert len(paths) == 1
    assert paths[0].exists()
    assert paths[0].read_bytes() == payload
    # 原子落盘后不应残留 .part 临时文件
    assert not paths[0].with_name(paths[0].name + ".part").exists()
    assert seen_urls == [url]
    assert events and events[-1].overall_percent == 100.0
    assert mgr.check_status("anime_face").installed is True


def test_letterbox_and_unletterbox_exact_coordinate_roundtrip() -> None:
    """验证 1920x1080 -> 640x640 Letterbox 灰边偏移与原图坐标精确逆还原。"""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    lb = letterbox_image(img, target_size=640, pad_value=114)

    assert lb.image.shape == (640, 640, 3)
    assert lb.scale == pytest.approx(640.0 / 1920.0)
    assert lb.pad_x == pytest.approx(0.0)
    assert lb.pad_y == pytest.approx(140.0)
    # 顶部灰边区域应为中性灰 114
    assert tuple(lb.image[0, 0]) == (114, 114, 114)

    # 在草稿纸坐标系给出一个位于有效画面内的框，还原回 1920x1080 原图坐标
    draft_box = np.array([[100.0, 200.0, 220.0, 320.0]], dtype=np.float32)
    restored = unletterbox_boxes(draft_box, lb)

    assert restored[0, 0] == pytest.approx(300.0, abs=1.0)
    assert restored[0, 1] == pytest.approx(180.0, abs=1.0)
    assert restored[0, 2] == pytest.approx(660.0, abs=1.0)
    assert restored[0, 3] == pytest.approx(540.0, abs=1.0)


def test_nms_and_yolo_detector_with_mock_session() -> None:
    """验证 NMS 抑制重叠框，以及 YOLOv8 (1, 5, N) 输出解码。"""
    boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],
            [104.0, 102.0, 198.0, 202.0],  # 与第 0 框高度重叠
            [400.0, 200.0, 500.0, 300.0],  # 独立目标
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.80, 0.75], dtype=np.float32)
    keep = nms_boxes(boxes, scores, iou_threshold=0.45)
    assert keep == [0, 2]

    class _FakeYoloSession:
        input_names = ["images"]
        input_shapes = [[1, 3, 640, 640]]

        def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            blob = inputs["images"]
            assert blob.shape == (1, 3, 640, 640)
            # 模拟 YOLOv8 (1, 5, 3) 输出：2 个重叠高分框 + 1 个低分框
            raw = np.array(
                [
                    [
                        [320.0, 322.0, 100.0],  # cx
                        [320.0, 319.0, 100.0],  # cy
                        [120.0, 118.0, 40.0],   # w
                        [120.0, 120.0, 40.0],   # h
                        [0.91, 0.72, 0.10],     # score
                    ]
                ],
                dtype=np.float32,
            )
            return [raw]

    detector = YoloOnnxDetector(_FakeYoloSession(), label_kind="face", conf_threshold=0.35)
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    dets = detector.detect(rgb)

    assert len(dets) == 1
    assert dets[0].kind == "face"
    assert dets[0].confidence == pytest.approx(0.91, abs=1e-3)
    assert dets[0].bbox.width == pytest.approx(120.0, abs=1.0)
    assert dets[0].bbox.height == pytest.approx(120.0, abs=1.0)


def test_wd_tagger_preprocess_and_csv_decoding(tmp_path: Path) -> None:
    """验证 WD-Tagger CSV 解析、NHWC 输入构造与通用标签置信度过滤。"""
    csv_path = tmp_path / "selected_tags.csv"
    csv_path.write_text(
        "tag_id,name,category,count\n"
        "0,general_rating,9,100\n"
        "1,1girl,0,500\n"
        "2,cat,0,300\n"
        "3,scenery,0,200\n"
        "4,some_character,4,150\n",
        encoding="utf-8",
    )

    rgb = np.full((180, 320, 3), (10, 20, 200), dtype=np.uint8)
    nhwc = preprocess_wd_tagger(rgb, target_size=448, channels_first=False)
    assert nhwc.shape == (1, 448, 448, 3)
    assert nhwc.dtype == np.float32
    # 白底填充验证
    assert tuple(nhwc[0, 0, 0]) == (255.0, 255.0, 255.0)

    class _FakeTaggerSession:
        input_names = ["input"]
        input_shapes = [[1, 448, 448, 3]]

        def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert inputs["input"].shape == (1, 448, 448, 3)
            return [np.array([[0.99, 0.88, 0.64, 0.12, 0.95]], dtype=np.float32)]

    tagger = WdTaggerOnnx(_FakeTaggerSession(), csv_path, general_threshold=0.35)
    tags = tagger.predict_tags(rgb)

    # 仅保留 category==0 且 >=0.35 的通用标签，跳过 rating(9) 与 character(4)
    assert list(tags.keys()) == ["1girl", "cat"]
    assert tags["1girl"] == pytest.approx(0.88, abs=1e-3)
    assert tags["cat"] == pytest.approx(0.64, abs=1e-3)
