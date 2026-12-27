"""外挂软字幕与容器内嵌文本软字幕加载、ASS 特效标签清洗模块。

遵循第一阶段已定优先级：
1. 用户显式指定的外挂字幕（``.ass`` / ``.ssa`` / ``.srt`` / ``.vtt``）；
2. 视频同目录自动发现的同名外挂字幕（优先中文/双语与 ``.ass``）；
3. 视频容器（MKV/MP4）内嵌文本软字幕流（通过 PyAV 探测 + FFmpeg 流式抽取，
   优雅跳过蓝光 PGS / VobSub 位图字幕不报错）。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

import av
import pysubs2

from anime_meme.core.exceptions import SubtitleError
from anime_meme.core.ffmpeg_utils import (
    resolve_ffmpeg_binary,
    subprocess_no_window_kwargs,
)
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.subtitle.models import (
    EmbeddedSubtitleStreamInfo,
    SubtitleCue,
    SubtitleSource,
    SubtitleTrack,
)

logger = get_logger(__name__)

_SUBTITLE_EXT_PRIORITY: tuple[str, ...] = (".ass", ".ssa", ".srt", ".vtt")
_TEXT_SUBTITLE_CODECS: frozenset[str] = frozenset(
    {"ass", "ssa", "subrip", "srt", "mov_text", "webvtt", "text", "utf8"}
)
_PREFERRED_LANG_TOKENS: tuple[str, ...] = (
    "简体",
    "简中",
    "简日",
    "双语",
    "chs",
    "sc",
    "zh-cn",
    "zh_cn",
    "zh-hans",
    "中字",
    "中文",
    "繁体",
    "繁中",
    "繁日",
    "cht",
    "tc",
    "zh-tw",
    "zh-hant",
    "zh",
    "chi",
    "zho",
    "cn",
    "bilingual",
    "jpn",
    "ja",
    "日文",
    "日语",
    "eng",
    "en",
    "英文",
)
# 常见非主对白辅助字幕轨关键词（如屏幕注释、OP/ED 歌词轨，自动选轨时降权避让）
_AUXILIARY_TRACK_TOKENS: tuple[str, ...] = (
    "signs",
    "sign",
    "songs",
    "song",
    "lyric",
    "lyrics",
    "karaoke",
    "commentary",
    "forced",
    "注释",
    "特效",
    "歌词",
    "屏幕",
    "片头",
    "片尾",
)

# ASS 矢量绘图指令检测（如 {\p1}m 0 0 l 100 0{\p0}）
_ASS_DRAWING_RE = re.compile(r"\{[^}]*\\p[1-9][^}]*\}", re.IGNORECASE)
# ASS 花括号特效标签与换行符
_ASS_OVERRIDE_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_WHITESPACE_RE = re.compile(r"\s+")

# OP/ED 歌词、制作人员表、屏幕标识等非对话样式关键词
_IGNORED_STYLE_TOKENS: tuple[str, ...] = (
    "op",
    "ed",
    "opening",
    "ending",
    "song",
    "lyric",
    "lyrics",
    "karaoke",
    "romaji",
    "staff",
    "credit",
    "credits",
    "title",
    "sign",
    "logo",
    "note",
    "comment",
    "screen",
    "eyecatch",
    "歌词",
    "片头",
    "片尾",
    "注释",
    "标题",
    "制作",
    "字幕组",
)
_IGNORED_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[♪♫♬♩]"),
    re.compile(
        r"(字幕组|翻译|校对|时间轴|后期|压制|片源|特效|美工|繁化|总监|作画监督|系列构成|总作画|出品人)"
        r"\s*[:：]"
    ),
)

_FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "gb18030", "big5", "shift_jis")


def clean_subtitle_text(raw_text: str) -> str:
    """清洗 ASS/SRT/HTML 特效标签并规范化空白字符，返回干净纯文本。"""
    if not raw_text:
        return ""
    if _ASS_DRAWING_RE.search(raw_text):
        return ""
    text = raw_text.replace(r"\N", " ").replace(r"\n", " ").replace(r"\h", " ")
    text = _ASS_OVERRIDE_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def is_non_dialogue_cue(text: str, style: str = "") -> bool:
    """判断一条字幕是否属于 OP/ED 歌词、Staff 表或非对话噪声行。"""
    cleaned = text.strip()
    if not cleaned:
        return True

    style_lower = style.strip().lower()
    if style_lower:
        tokens = re.split(r"[^a-z0-9\u4e00-\u9fff]+", style_lower)
        for token in tokens:
            if token in _IGNORED_STYLE_TOKENS:
                return True
        for cn_kw in ("歌词", "片头", "片尾", "注释", "标题", "制作", "字幕组"):
            if cn_kw in style_lower:
                return True

    for pattern in _IGNORED_TEXT_PATTERNS:
        if pattern.search(cleaned):
            return True

    return False


def _estimate_soft_cue_occlusion(text: str) -> float:
    """估算单条软字幕在画面底部所占的相对面积比例（用于维度 A 基础估算）。"""
    char_count = len(text.replace(" ", ""))
    if char_count <= 0:
        return 0.0
    # 估算行数（约 18 个汉字/行）与单行高度占比（约 5.5%）和宽度占比
    lines = max(1, (char_count + 17) // 18)
    width_ratio = min(0.85, max(0.14, (min(char_count, 18) / 18.0) * 0.72))
    height_ratio = min(0.32, lines * 0.058)
    return min(0.60, round(width_ratio * height_ratio, 4))


def _parse_ssa_file(
    ssa: pysubs2.SSAFile,
    *,
    source: SubtitleSource,
    source_path: Path | None = None,
    language: str | None = None,
    title: str | None = None,
    stream_index: int | None = None,
) -> SubtitleTrack:
    """将 ``pysubs2.SSAFile`` 转换为清洗排序后的 ``SubtitleTrack``。"""
    cues: list[SubtitleCue] = []
    ignored = 0

    for event in ssa.events:
        if getattr(event, "is_comment", False):
            ignored += 1
            continue
        start_sec = max(0.0, float(event.start) / 1000.0)
        end_sec = max(start_sec, float(event.end) / 1000.0)
        if end_sec <= start_sec:
            ignored += 1
            continue

        style = str(getattr(event, "style", "") or "")
        cleaned = clean_subtitle_text(str(getattr(event, "text", "") or ""))
        if is_non_dialogue_cue(cleaned, style=style):
            ignored += 1
            continue

        cues.append(
            SubtitleCue(
                start_sec=start_sec,
                end_sec=end_sec,
                text=cleaned,
                style=style,
                source=source,
                estimated_occlusion=_estimate_soft_cue_occlusion(cleaned),
            )
        )

    cues.sort(key=lambda item: (item.start_sec, item.end_sec))
    return SubtitleTrack(
        source=source,
        cues=tuple(cues),
        source_path=source_path,
        language=language,
        title=title,
        stream_index=stream_index,
        ignored_count=ignored,
    )


def load_external_subtitle(subtitle_path: str | Path) -> SubtitleTrack:
    """加载外挂软字幕文件（支持 ``.ass`` / ``.ssa`` / ``.srt`` / ``.vtt`` 与多编码自动回退）。

    Raises:
        SubtitleError: 字幕文件不存在、不可读或格式损坏时抛出。
    """
    path = Path(subtitle_path)
    if not path.exists() or not path.is_file():
        raise SubtitleError(f"外挂字幕文件不存在: {path}")

    last_exc: Exception | None = None
    for enc in _FALLBACK_ENCODINGS:
        try:
            ssa = pysubs2.load(str(path), encoding=enc)
            track = _parse_ssa_file(
                ssa,
                source=SubtitleSource.EXTERNAL,
                source_path=path,
            )
            logger.info(
                "已加载外挂字幕 (%s, 编码=%s): 有效对白 %d 条，过滤非对白 %d 条",
                path.name,
                enc,
                len(track.cues),
                track.ignored_count,
            )
            return track
        except (UnicodeDecodeError, LookupError) as exc:
            last_exc = exc
            continue
        except Exception as exc:
            raise SubtitleError(f"解析外挂字幕文件失败 ({path}): {exc}") from exc

    raise SubtitleError(
        f"无法以常见编码解析外挂字幕文件 ({path}): {last_exc}"
    ) from last_exc


def _subtitle_candidate_rank(path: Path, video_stem: str) -> tuple[int, int, str]:
    """为同目录发现的外挂字幕排序（越靠前优先级越高）。"""
    ext = path.suffix.lower()
    ext_rank = (
        _SUBTITLE_EXT_PRIORITY.index(ext)
        if ext in _SUBTITLE_EXT_PRIORITY
        else len(_SUBTITLE_EXT_PRIORITY)
    )
    rest = path.stem[len(video_stem) :].lower().strip("._- ")
    if not rest:
        lang_rank = 0
    else:
        lang_rank = len(_PREFERRED_LANG_TOKENS) + 1
        for idx, token in enumerate(_PREFERRED_LANG_TOKENS, start=1):
            if token in rest:
                lang_rank = idx
                break
    return (ext_rank, lang_rank, path.name.lower())


def discover_external_subtitle(video_path: str | Path) -> Path | None:
    """在视频同目录下自动寻找同名外挂字幕（如 ``ep01.ass`` / ``ep01.chs.ass`` / ``ep01.srt``）。"""
    vpath = Path(video_path)
    parent = vpath.parent
    if not parent.exists() or not parent.is_dir():
        return None

    stem = vpath.stem
    stem_lower = stem.lower()
    candidates: list[Path] = []
    for entry in parent.iterdir():
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        if ext not in _SUBTITLE_EXT_PRIORITY:
            continue
        entry_stem_lower = entry.stem.lower()
        if entry_stem_lower == stem_lower or (
            entry_stem_lower.startswith(stem_lower)
            and len(entry_stem_lower) > len(stem_lower)
            and entry_stem_lower[len(stem_lower)] in (".", "_", "-", " ")
        ):
            candidates.append(entry)

    if not candidates:
        return None

    candidates.sort(key=lambda p: _subtitle_candidate_rank(p, stem))
    return candidates[0]


def _is_auxiliary_track(stream: EmbeddedSubtitleStreamInfo) -> bool:
    """判断内嵌字幕轨是否为屏幕注释、OP/ED 歌词等辅助非主对白轨。"""
    title_lower = (stream.title or "").strip().lower()
    if not title_lower:
        return False
    tokens = re.split(r"[^a-z0-9\u4e00-\u9fff]+", title_lower)
    for tok in tokens:
        if tok in _AUXILIARY_TRACK_TOKENS:
            return True
    return any(kw in title_lower for kw in ("注释", "特效", "歌词", "屏幕", "片头", "片尾"))


def list_embedded_subtitles(
    video_path: str | Path,
) -> list[EmbeddedSubtitleStreamInfo]:
    """轻量探测视频容器（MKV/MP4）内全部内嵌字幕轨道信息（不解码视频帧）。"""
    vpath = Path(video_path)
    if not vpath.exists() or not vpath.is_file():
        return []

    streams: list[EmbeddedSubtitleStreamInfo] = []
    try:
        with av.open(str(vpath)) as container:
            for rel_idx, stream in enumerate(container.streams.subtitles):
                codec_ctx = getattr(stream, "cctx", stream.codec_context)
                codec_name = str(getattr(codec_ctx, "name", "") or "unknown").lower()
                lang = str(stream.metadata.get("language", "") or "").strip() or None
                title = str(stream.metadata.get("title", "") or "").strip() or None
                disposition = getattr(stream, "disposition", None)
                is_default = bool(getattr(disposition, "default", False))
                streams.append(
                    EmbeddedSubtitleStreamInfo(
                        stream_index=rel_idx,
                        codec=codec_name,
                        is_text=(codec_name in _TEXT_SUBTITLE_CODECS),
                        language=lang,
                        title=title,
                        is_default=is_default,
                    )
                )
    except Exception as exc:
        logger.warning("探测容器内嵌字幕流失败 (%s): %s", vpath.name, exc)
        return []

    return streams


def select_best_embedded_subtitle(
    streams: Sequence[EmbeddedSubtitleStreamInfo],
) -> EmbeddedSubtitleStreamInfo | None:
    """从多条内嵌字幕轨中智能选择最适合中文番剧的主对白文本软字幕轨。

    排序原则：
    1. 仅选文本软字幕（ASS/SSA/SRT/WebVTT 等，跳过蓝光 PGS/VobSub 位图轨）；
    2. 避让屏幕注释/歌词等辅助轨（``Signs & Songs`` / ``注释``）；
    3. 语言与标题优先级：简体中文/简日双语 > 繁体中文 > 日文 > 英文；
    4. 同级优先容器 ``default`` 标记轨与更靠前的轨号。
    """
    text_streams = [item for item in streams if item.is_text]
    if not text_streams:
        return None

    def _rank(item: EmbeddedSubtitleStreamInfo) -> tuple[int, int, int, int]:
        aux_penalty = 1 if _is_auxiliary_track(item) else 0
        combined_meta = f"{(item.title or '').lower()} {(item.language or '').lower()}".strip()
        lang_rank = len(_PREFERRED_LANG_TOKENS) + 1
        for idx, token in enumerate(_PREFERRED_LANG_TOKENS):
            if token in combined_meta:
                lang_rank = idx
                break
        default_rank = 0 if item.is_default else 1
        return (aux_penalty, lang_rank, default_rank, item.stream_index)

    return min(text_streams, key=_rank)


def extract_embedded_subtitle(
    video_path: str | Path,
    *,
    stream_index: int | None = None,
) -> SubtitleTrack | None:
    """从 MKV/MP4 容器抽取指定或智能优选的内嵌文本软字幕流（不解码视频帧）。

    Args:
        video_path: 视频文件路径。
        stream_index: 可选 0-based 字幕轨序号（对应 ``anime-meme subtitles`` 列出的轨号）；
            为 None 时自动优选中文主对白软字幕轨。

    Raises:
        SubtitleError: 当用户显式指定了越界轨号或选到了蓝光 PGS/VobSub 位图字幕轨时抛出。
    """
    vpath = Path(video_path)
    if not vpath.exists() or not vpath.is_file():
        return None

    if stream_index is not None and (isinstance(stream_index, bool) or stream_index < 0):
        raise SubtitleError(f"--subtitle-track 必须为非负整数（0-based），当前值: {stream_index!r}")

    streams = list_embedded_subtitles(vpath)
    if not streams:
        if stream_index is not None:
            raise SubtitleError(f"视频 {vpath.name} 不包含任何内嵌字幕轨。")
        return None

    chosen: EmbeddedSubtitleStreamInfo | None
    if stream_index is not None:
        if stream_index >= len(streams):
            summary = ", ".join(
                f"#{s.stream_index}({s.title or s.language or s.codec})" for s in streams
            )
            raise SubtitleError(
                f"内嵌字幕轨 #{stream_index} 不存在（共 {len(streams)} 条：{summary}）。"
                f"请先运行 `anime-meme subtitles \"{vpath}\"` 查看可用轨号。"
            )
        chosen = streams[stream_index]
        if not chosen.is_text:
            text_indices = [f"#{s.stream_index}" for s in streams if s.is_text]
            hint = (
                f"可用文本软字幕轨: {', '.join(text_indices)}"
                if text_indices
                else "该视频仅含位图字幕轨，可改用外挂 --subtitle 或 --detect-hard-subtitle / --use-ocr"
            )
            raise SubtitleError(
                f"内嵌字幕轨 #{stream_index} 为非文本位图格式（codec={chosen.codec}，"
                f"如蓝光 PGS/VobSub），无法直接作为文本字幕解析；{hint}。"
            )
    else:
        chosen = select_best_embedded_subtitle(streams)
        if chosen is None:
            logger.info(
                "视频 %s 检测到 %d 条内嵌字幕轨，但均为位图格式（如蓝光 PGS/VobSub），跳过文本软字幕提取。",
                vpath.name,
                len(streams),
            )
            return None

    rel_idx = chosen.stream_index
    ffmpeg_bin = resolve_ffmpeg_binary()
    if ffmpeg_bin is None:
        logger.warning("未找到 ffmpeg，无法抽取容器内嵌字幕轨 0:s:%d", rel_idx)
        return None

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(vpath),
        "-map",
        f"0:s:{rel_idx}",
        "-f",
        "ass",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            check=False,
            capture_output=True,
            timeout=30,
            **subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("抽取内嵌字幕流 0:s:%d 失败: %s", rel_idx, exc)
        return None

    if proc.returncode != 0 or not proc.stdout:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        if stream_index is not None:
            raise SubtitleError(f"FFmpeg 抽取内嵌字幕轨 #{rel_idx} 失败: {stderr_msg}")
        logger.warning("FFmpeg 抽取内嵌字幕轨 0:s:%d 返回非零状态: %s", rel_idx, stderr_msg)
        return None

    raw_ass = proc.stdout.decode("utf-8-sig", errors="replace")
    try:
        ssa = pysubs2.SSAFile.from_string(raw_ass, format_="ass")
    except Exception as exc:
        if stream_index is not None:
            raise SubtitleError(f"解析内嵌 ASS 字幕轨 #{rel_idx} 失败: {exc}") from exc
        logger.warning("解析内嵌 ASS 字幕流失败 (%s): %s", vpath.name, exc)
        return None

    track = _parse_ssa_file(
        ssa,
        source=SubtitleSource.EMBEDDED,
        source_path=vpath,
        language=chosen.language,
        title=chosen.title,
        stream_index=rel_idx,
    )
    logger.info(
        "已抽取内嵌软字幕 (%s, 轨=#%d, 标题=%s, 语言=%s): 有效对白 %d 条",
        vpath.name,
        rel_idx,
        chosen.title or "-",
        chosen.language or "unknown",
        len(track.cues),
    )
    return track


def load_subtitle_for_video(
    video_path: str | Path,
    *,
    external_subtitle_path: str | Path | None = None,
    embedded_stream_index: int | None = None,
    auto_discover_external: bool = True,
    allow_embedded: bool = True,
) -> SubtitleTrack | None:
    """按「显式外挂 > 显式内嵌轨 > 同目录外挂 > 智能内嵌软字幕」优先级为视频加载软字幕轨道。"""
    if external_subtitle_path is not None:
        return load_external_subtitle(external_subtitle_path)

    if embedded_stream_index is not None:
        return extract_embedded_subtitle(video_path, stream_index=embedded_stream_index)

    if auto_discover_external:
        discovered = discover_external_subtitle(video_path)
        if discovered is not None:
            try:
                return load_external_subtitle(discovered)
            except SubtitleError as exc:
                logger.warning("自动发现的外挂字幕解析失败，尝试回退内嵌字幕: %s", exc)

    if allow_embedded:
        return extract_embedded_subtitle(video_path)

    return None
