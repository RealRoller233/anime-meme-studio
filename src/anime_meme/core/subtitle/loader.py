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
import shutil
import subprocess
from pathlib import Path

import av
import pysubs2

from anime_meme.core.exceptions import SubtitleError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.subtitle.models import SubtitleCue, SubtitleSource, SubtitleTrack

logger = get_logger(__name__)

_SUBTITLE_EXT_PRIORITY: tuple[str, ...] = (".ass", ".ssa", ".srt", ".vtt")
_TEXT_SUBTITLE_CODECS: frozenset[str] = frozenset(
    {"ass", "ssa", "subrip", "srt", "mov_text", "webvtt", "text", "utf8"}
)
_PREFERRED_LANG_TOKENS: tuple[str, ...] = (
    "chs",
    "sc",
    "zh-cn",
    "zh_cn",
    "zh-hans",
    "zh",
    "chi",
    "zho",
    "cn",
    "cht",
    "tc",
    "zh-tw",
    "bilingual",
    "jpn",
    "ja",
    "eng",
    "en",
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


def _pick_best_embedded_text_stream(
    video_path: Path,
    stream_index: int | None = None,
) -> tuple[int, str | None] | None:
    """用 PyAV 轻量探测视频容器内嵌文本字幕轨，返回 ``(相对字幕轨序号, 语言标签)``。"""
    try:
        with av.open(str(video_path)) as container:
            sub_streams = list(container.streams.subtitles)
            if not sub_streams:
                return None

            text_candidates: list[tuple[int, int, str | None]] = []
            for rel_idx, stream in enumerate(sub_streams):
                codec_ctx = getattr(stream, "cctx", stream.codec_context)
                codec_name = str(getattr(codec_ctx, "name", "") or "").lower()
                if codec_name not in _TEXT_SUBTITLE_CODECS:
                    logger.info(
                        "跳过视频内嵌非文本字幕轨 #%d (codec=%s，如蓝光 PGS/VobSub 位图字幕)",
                        rel_idx,
                        codec_name or "unknown",
                    )
                    continue

                lang = str(stream.metadata.get("language", "") or "").lower() or None
                title = str(stream.metadata.get("title", "") or "").lower()
                if stream_index is not None and rel_idx == stream_index:
                    return (rel_idx, lang)

                lang_rank = len(_PREFERRED_LANG_TOKENS) + 1
                combined_meta = f"{lang or ''} {title}".strip()
                for idx, token in enumerate(_PREFERRED_LANG_TOKENS):
                    if token in combined_meta:
                        lang_rank = idx
                        break
                text_candidates.append((lang_rank, rel_idx, lang))

            if stream_index is not None:
                return None
            if not text_candidates:
                return None
            text_candidates.sort(key=lambda item: (item[0], item[1]))
            _, best_idx, best_lang = text_candidates[0]
            return (best_idx, best_lang)
    except Exception as exc:
        logger.warning("探测容器内嵌字幕流失败 (%s): %s", video_path.name, exc)
        return None


def extract_embedded_subtitle(
    video_path: str | Path,
    *,
    stream_index: int | None = None,
) -> SubtitleTrack | None:
    """从 MKV/MP4 容器抽取内嵌文本软字幕流（不解码视频帧，速度极快）。"""
    vpath = Path(video_path)
    if not vpath.exists() or not vpath.is_file():
        return None

    picked = _pick_best_embedded_text_stream(vpath, stream_index=stream_index)
    if picked is None:
        return None

    rel_idx, lang = picked
    ffmpeg_bin = shutil.which("ffmpeg")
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
            check=False,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("抽取内嵌字幕流 0:s:%d 失败: %s", rel_idx, exc)
        return None

    if proc.returncode != 0 or not proc.stdout:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        logger.warning("FFmpeg 抽取内嵌字幕轨 0:s:%d 返回非零状态: %s", rel_idx, stderr_msg)
        return None

    raw_ass = proc.stdout.decode("utf-8-sig", errors="replace")
    try:
        ssa = pysubs2.SSAFile.from_string(raw_ass, format_="ass")
    except Exception as exc:
        logger.warning("解析内嵌 ASS 字幕流失败 (%s): %s", vpath.name, exc)
        return None

    track = _parse_ssa_file(
        ssa,
        source=SubtitleSource.EMBEDDED,
        source_path=vpath,
        language=lang,
    )
    logger.info(
        "已抽取内嵌软字幕 (%s, 轨=0:s:%d, 语言=%s): 有效对白 %d 条",
        vpath.name,
        rel_idx,
        lang or "unknown",
        len(track.cues),
    )
    return track


def load_subtitle_for_video(
    video_path: str | Path,
    *,
    external_subtitle_path: str | Path | None = None,
    auto_discover_external: bool = True,
    allow_embedded: bool = True,
) -> SubtitleTrack | None:
    """按「显式外挂 > 同目录外挂 > 容器内嵌软字幕」优先级为视频加载软字幕轨道。"""
    if external_subtitle_path is not None:
        return load_external_subtitle(external_subtitle_path)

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
