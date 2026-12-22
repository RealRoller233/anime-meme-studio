"""场景感知混合自适应抽帧模块（sampler.py）的单元测试。

使用 PyAV 在临时目录动态合成「黑屏过场 → 静止清晰镜头 → 剧烈变化镜头」测试 MP4，
验证流式惰性产出、黑屏剔除、静止低频保底与剧烈运动峰值补采。
"""

from __future__ import annotations

import inspect
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from anime_meme.core.config import AnalysisPreset, SelectionProfile
from anime_meme.core.exceptions import ConfigError, VideoReadError
from anime_meme.core.video.models import SceneSegment
from anime_meme.core.vision.models import SampleReason, SamplingConfig
from anime_meme.core.vision.sampler import iter_adaptive_frames


def _draw_static_anime_scene(width: int, height: int) -> np.ndarray:
    """绘制清晰静止镜头（模拟平静/三无表情对话画面）。"""
    img = np.full((height, width, 3), (220, 230, 240), dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 55, (250, 225, 210), thickness=-1)
    cv2.circle(img, (width // 2, height // 2), 55, (20, 20, 25), thickness=3)
    cv2.circle(img, (width // 2 - 20, height // 2 - 8), 6, (35, 35, 70), thickness=-1)
    cv2.circle(img, (width // 2 + 20, height // 2 - 8), 6, (35, 35, 70), thickness=-1)
    return img


def _draw_dynamic_burst_frame(width: int, height: int, step: int) -> np.ndarray:
    """绘制剧烈变化镜头（大色块大幅跳变，模拟突然颜艺/大动作爆发）。"""
    if step % 2 == 0:
        img = np.full((height, width, 3), (30, 40, 180), dtype=np.uint8)
        x0 = (step * 45) % (width - 100)
        cv2.rectangle(img, (x0, 20), (x0 + 100, height - 20), (245, 220, 40), thickness=-1)
        cv2.rectangle(img, (x0, 20), (x0 + 100, height - 20), (10, 10, 10), thickness=3)
    else:
        img = np.full((height, width, 3), (235, 215, 60), dtype=np.uint8)
        y0 = (step * 30) % (height - 70)
        cv2.rectangle(img, (30, y0), (width - 30, y0 + 70), (210, 30, 50), thickness=-1)
        cv2.rectangle(img, (30, y0), (width - 30, y0 + 70), (250, 250, 250), thickness=3)
    return img


def _create_hybrid_test_video(
    output_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
) -> Path:
    """合成 7 秒测试 MP4：0~1s 全黑过场，1~4s 静止清晰镜头，4~7s 剧烈动作镜头。"""
    black_frame = np.zeros((height, width, 3), dtype=np.uint8)
    static_frame = _draw_static_anime_scene(width, height)

    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        # 0~1s：全黑过场（10 帧）
        for _ in range(fps * 1):
            frame = av.VideoFrame.from_ndarray(black_frame, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        # 1~4s：静止清晰镜头（30 帧）
        for _ in range(fps * 3):
            frame = av.VideoFrame.from_ndarray(static_frame, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        # 4~7s：剧烈变化镜头（30 帧）
        for idx in range(fps * 3):
            dyn = _draw_dynamic_burst_frame(width, height, idx)
            frame = av.VideoFrame.from_ndarray(dyn, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


def test_iter_adaptive_frames_filters_black_and_balances_static_vs_motion(
    tmp_path: Path,
) -> None:
    """验证流式自适应抽帧：剔除黑屏、静止低频保底、剧烈变化触发峰值补采。"""
    video_path = _create_hybrid_test_video(tmp_path / "hybrid.mp4")

    # 显式传入与合成视频对应的 3 段镜头，隔离切分误差专注验证抽帧行为
    scenes = [
        SceneSegment(scene_index=0, start_sec=0.0, end_sec=1.0, start_frame=0, end_frame=10),
        SceneSegment(scene_index=1, start_sec=1.0, end_sec=4.0, start_frame=10, end_frame=40),
        SceneSegment(scene_index=2, start_sec=4.0, end_sec=7.0, start_frame=40, end_frame=70),
    ]
    cfg = SamplingConfig(
        scan_fps=5.0,
        static_interval_sec=1.5,
        motion_threshold=0.08,
        burst_min_interval_sec=0.35,
    )

    gen = iter_adaptive_frames(video_path, scenes=scenes, config=cfg, keep_rgb=True)
    assert inspect.isgenerator(gen)
    samples = list(gen)

    # 1. 全黑镜头（scene 0）不应有任何帧入选
    scene0_samples = [s for s in samples if s.scene_index == 0]
    assert scene0_samples == []

    # 2. 静止清晰镜头（scene 1，3 秒，间隔 1.5 秒）应有低频保底（首帧 + 约 1~2 个静止间隔帧）
    scene1_samples = [s for s in samples if s.scene_index == 1]
    assert 2 <= len(scene1_samples) <= 3
    assert scene1_samples[0].reason is SampleReason.SCENE_START
    assert any(s.reason is SampleReason.STATIC_INTERVAL for s in scene1_samples[1:])
    assert all(s.quality.passed for s in scene1_samples)

    # 3. 剧烈变化镜头（scene 2，同样 3 秒）应触发大量 MOTION_PEAK，采样数显著高于静止段
    scene2_samples = [s for s in samples if s.scene_index == 2]
    assert len(scene2_samples) > len(scene1_samples) + 2
    assert any(s.reason is SampleReason.MOTION_PEAK for s in scene2_samples)
    assert all(s.rgb is not None and s.rgb.ndim == 3 for s in scene2_samples)


def test_iter_adaptive_frames_links_selection_profile_and_keep_rgb_false(
    tmp_path: Path,
) -> None:
    """验证自动镜头切分、SelectionProfile 联动与 keep_rgb=False 低内存模式。"""
    video_path = _create_hybrid_test_video(tmp_path / "profile_link.mp4")
    profile = SelectionProfile(
        analysis_preset=AnalysisPreset.FAST,
        start_sec=1.0,
        end_sec=4.0,
    )

    samples = list(
        iter_adaptive_frames(
            video_path,
            selection_profile=profile,
            keep_rgb=False,
        )
    )

    assert len(samples) >= 1
    assert all(1.0 - 1e-3 <= s.timestamp_sec <= 4.0 + 1e-3 for s in samples)
    assert all(s.rgb is None for s in samples)


def test_sampling_config_and_sampler_error_handling(tmp_path: Path) -> None:
    """验证非法抽帧配置与缺失视频抛出明确异常。"""
    with pytest.raises(ConfigError):
        SamplingConfig(static_interval_sec=0.5, burst_min_interval_sec=1.0)
    with pytest.raises(ConfigError):
        SamplingConfig.from_analysis_preset("ultra_turbo")
    with pytest.raises(VideoReadError):
        iter_adaptive_frames(tmp_path / "missing.mp4")


def test_short_scene_captures_late_front_face_via_local_motion_and_midpoint(
    tmp_path: Path,
) -> None:
    """模拟 1.2 秒短镜头：前 0.6s 侧脸、后 0.6s 背景不动仅人物转正，验证不再漏正脸。"""
    width, height, fps = 320, 180, 10
    video_path = tmp_path / "turn_to_front.mp4"

    # 前半段：侧脸姿态（背景相同）
    side_img = _draw_static_anime_scene(width, height)
    # 后半段：同一背景下仅中央人脸区域变为明显正脸特征
    front_img = side_img.copy()
    cv2.rectangle(front_img, (118, 46), (202, 134), (25, 35, 65), thickness=-1)
    cv2.circle(front_img, (145, 78), 10, (250, 250, 250), thickness=-1)
    cv2.circle(front_img, (175, 78), 10, (250, 250, 250), thickness=-1)
    cv2.ellipse(front_img, (160, 108), (18, 10), 0, 0, 180, (245, 90, 90), thickness=-1)

    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        for idx in range(12):  # 1.2 秒短镜头
            img = side_img if idx < 6 else front_img
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    scenes = [
        SceneSegment(scene_index=0, start_sec=0.0, end_sec=1.2, start_frame=0, end_frame=12)
    ]
    samples = list(
        iter_adaptive_frames(
            video_path,
            scenes=scenes,
            config=SamplingConfig.from_analysis_preset(AnalysisPreset.BALANCED),
            keep_rgb=True,
        )
    )

    # 必须既抓到前半段稳定帧，也抓到 0.6s 之后的转正画面
    assert len(samples) >= 2
    assert any(s.timestamp_sec >= 0.6 - 1e-3 for s in samples)
    assert any(s.reason is SampleReason.MOTION_PEAK for s in samples)


def test_fade_in_and_fade_out_do_not_spam_motion_peaks(tmp_path: Path) -> None:
    """模拟淡入+正常+淡出转场视频：验证淡出不触发假运动峰值，淡入优先取亮稳后清晰帧。"""
    width, height, fps = 320, 180, 10
    video_path = tmp_path / "fade_transition.mp4"
    base_img = _draw_static_anime_scene(width, height)

    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec_ctx = getattr(stream, "cctx", stream.codec_context)
        codec_ctx.width = width
        codec_ctx.height = height
        codec_ctx.pix_fmt = "yuv420p"

        # 0.0~1.0s：从 0.1 线性淡入到 1.0（10 帧）
        for idx in range(10):
            alpha = 0.1 + 0.09 * idx
            img = np.clip(base_img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        # 1.0~2.0s：正常亮度稳定画面（10 帧）
        for _ in range(10):
            frame = av.VideoFrame.from_ndarray(base_img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        # 2.0~3.5s：从 1.0 线性淡出到 0.05（15 帧）
        for idx in range(15):
            alpha = max(0.05, 1.0 - 0.065 * idx)
            img = np.clip(base_img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    scenes = [
        SceneSegment(scene_index=0, start_sec=0.0, end_sec=3.5, start_frame=0, end_frame=35)
    ]
    samples = list(
        iter_adaptive_frames(
            video_path,
            scenes=scenes,
            config=SamplingConfig.from_analysis_preset(AnalysisPreset.BALANCED),
            keep_rgb=True,
        )
    )

    # 1. 整个纯淡入/淡出过程不应触发任何虚假的 MOTION_PEAK
    assert all(s.reason is not SampleReason.MOTION_PEAK for s in samples)
    # 2. 淡入首帧应跳过最初半黑阶段，等到亮度接近正常后再选中
    assert len(samples) >= 1
    assert samples[0].quality.mean_luma >= 150.0
