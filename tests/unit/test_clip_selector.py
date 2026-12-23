"""高召回动作选段、重叠滑窗与帧级硬切守门单元测试。"""

from __future__ import annotations

import cv2
import numpy as np

from anime_meme.core.vision.clip_selector import (
    _PureShot,
    _extract_pure_shot_clips,
    is_hard_cut,
    split_frames_on_hard_cuts,
)


def _draw_shot_a(arm_shift: int = 0) -> np.ndarray:
    """绘制镜头 A：淡米色教室背景 + 左侧人物 + 右侧浅色窗框。"""
    img = np.full((180, 320, 3), (225, 232, 240), dtype=np.uint8)
    # 左侧大块深蓝衣人物与大头
    cv2.rectangle(img, (25, 95), (125, 180), (35, 65, 150), thickness=-1)
    cv2.circle(img, (75, 68), 34, (248, 220, 200), thickness=-1)
    cv2.circle(img, (75, 68), 34, (30, 30, 45), thickness=2)
    # 手臂局部挥动
    cv2.line(img, (110, 125), (140 + arm_shift, 100 - arm_shift // 2), (248, 220, 200), thickness=8)
    # 右侧浅灰窗户轮廓
    cv2.rectangle(img, (235, 18), (305, 115), (200, 212, 225), thickness=3)
    return img


def _draw_shot_b_same_bg() -> np.ndarray:
    """绘制同背景正反打镜头 B：相同淡米色教室墙面，但人物与大黑板完全换边。"""
    img = np.full((180, 320, 3), (225, 232, 240), dtype=np.uint8)
    # 左侧深绿黑板占据大半左区
    cv2.rectangle(img, (8, 15), (170, 130), (35, 88, 62), thickness=-1)
    cv2.rectangle(img, (8, 15), (170, 130), (140, 95, 55), thickness=4)
    # 右侧另一位红衣人物特写
    cv2.rectangle(img, (195, 88), (305, 180), (185, 55, 70), thickness=-1)
    cv2.circle(img, (250, 62), 36, (250, 225, 208), thickness=-1)
    cv2.circle(img, (250, 62), 36, (40, 25, 25), thickness=2)
    return img


def _draw_shot_c_night() -> np.ndarray:
    """绘制不同色调夜景镜头 C。"""
    img = np.full((180, 320, 3), (24, 34, 68), dtype=np.uint8)
    cv2.circle(img, (240, 45), 22, (250, 240, 170), thickness=-1)
    cv2.rectangle(img, (0, 125), (320, 180), (16, 22, 40), thickness=-1)
    return img


def test_is_hard_cut_catches_reverse_shot_and_ignores_motion_fade_pan() -> None:
    """验证硬切检测能抓住同背景正反打与换景，且不误切挥手、淡暗和平滑摇镜头。"""
    frame_a0 = _draw_shot_a(arm_shift=0)
    frame_a1 = _draw_shot_a(arm_shift=16)
    frame_faded = np.clip(frame_a0.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)

    # 构造带丰富纹理的大画布做真实平滑摇镜头（相邻帧平移 12px）
    rng = np.random.default_rng(42)
    canvas = np.full((180, 400, 3), (210, 220, 230), dtype=np.uint8)
    for _ in range(30):
        x = int(rng.integers(10, 380))
        y = int(rng.integers(10, 165))
        r = int(rng.integers(8, 24))
        color = tuple(int(c) for c in rng.integers(40, 220, size=3))
        cv2.circle(canvas, (x, y), r, color, thickness=-1)
    pan_a = canvas[:, 0:320].copy()
    pan_b = canvas[:, 12:332].copy()

    assert is_hard_cut(frame_a0, frame_a1) is False
    assert is_hard_cut(frame_a0, frame_faded) is False
    assert is_hard_cut(pan_a, pan_b) is False

    # 同背景正反打 & 不同色调换景必须检出硬切
    assert is_hard_cut(frame_a0, _draw_shot_b_same_bg()) is True
    assert is_hard_cut(frame_a0, _draw_shot_c_night()) is True


def test_split_frames_on_hard_cuts_splits_and_trims_boundary() -> None:
    """验证帧序列内暗藏硬切时能自动劈开成两段纯单镜头，并在切点两侧缩回 1 帧。"""
    frames_a = [_draw_shot_a(arm_shift=i * 2) for i in range(10)]
    frames_b = [_draw_shot_b_same_bg() for _ in range(10)]
    all_frames = frames_a + frames_b
    all_ts = [i * 0.1 for i in range(20)]

    segments = split_frames_on_hard_cuts(
        all_frames,
        all_ts,
        trim_edge_frames=1,
        min_frames=4,
    )

    assert len(segments) == 2
    seg1_frames, seg1_ts = segments[0]
    seg2_frames, seg2_ts = segments[1]
    assert len(seg1_frames) == 9
    assert len(seg2_frames) == 9
    # 切点在 index=10（t=1.0s）：前段缩至 t=0.8s，后段从 t=1.1s 开始，零闪帧残影
    assert seg1_ts[-1] < 0.95
    assert seg2_ts[0] > 1.05


def test_short_interactive_shot_kept_whole_without_splitting() -> None:
    """3 秒单镜头内人动一下、停 1.5 秒、动物再动一下，必须整段保留为 1 个完整 GIF。"""
    points = [
        (0.0, 0.0),
        (0.2, 0.09),  # 人动
        (0.4, 0.06),
        (0.8, 0.005),  # 中间短暂停顿
        (1.4, 0.004),
        (2.0, 0.005),
        (2.4, 0.08),  # 动物动
        (2.8, 0.04),
    ]
    shot = _PureShot(
        scene_index=0,
        start_sec=0.0,
        end_sec=3.0,
        points=points,
        cut_at_start=False,
        cut_at_end=False,
    )

    clips = _extract_pure_shot_clips(
        shot,
        min_duration_sec=0.6,
        max_duration_sec=4.0,
        motion_threshold=0.025,
    )

    assert len(clips) == 1
    assert clips[0].start_sec == 0.0
    assert clips[0].end_sec == 3.0


def test_long_shot_generates_overlapping_sliding_windows() -> None:
    """8 秒长镜头按重叠滑窗切分，覆盖全段且相邻 GIF 区间自然有交集。"""
    points = [(i * 0.2, 0.06) for i in range(41)]
    shot = _PureShot(
        scene_index=2,
        start_sec=0.0,
        end_sec=8.0,
        points=points,
        cut_at_start=False,
        cut_at_end=False,
    )

    clips = _extract_pure_shot_clips(
        shot,
        min_duration_sec=0.6,
        max_duration_sec=4.0,
        motion_threshold=0.025,
        overlap_ratio=0.35,
    )

    assert len(clips) >= 3
    assert clips[0].start_sec == 0.0
    assert clips[-1].end_sec == 8.0
    # 验证相邻两段确实存在正向时间交集（不丢过渡动作）
    for idx in range(len(clips) - 1):
        assert clips[idx + 1].start_sec < clips[idx].end_sec
        assert clips[idx].duration_sec <= 4.0 + 1e-6
