"""开源 ONNX 动漫视觉模型注册表与纯标准库直连流式下载管理器。

统一管理模型清单（含开源协议、仓库来源、预计体积）及本地模型存放路径。
完全基于 Python 标准库 ``urllib.request`` 流式分块下载（零 ``huggingface-hub`` / ``uv``
运行时依赖），原生兼容 Windows 独立包、macOS ``.app``、Arch Linux ``PKGBUILD`` 及各 Linux
发行版安装包，支持实时下载进度汇报、镜像站切换与 ``.part`` 原子落盘防损坏。

属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from anime_meme import __version__
from anime_meme.core.app_paths import resolve_effective_models_dir
from anime_meme.core.exceptions import ConfigError, DependencyError
from anime_meme.core.logging_setup import get_logger
from anime_meme.core.progress import ProgressCallback, ProgressTracker

logger = get_logger(__name__)

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
CN_MIRROR_HF_ENDPOINT = "https://hf-mirror.com"
_DOWNLOAD_CHUNK_BYTES = 256 * 1024  # 256 KB 流式分块


@dataclass(frozen=True)
class ModelSpec:
    """单个开源 ONNX 模型的元数据声明。

    Attributes:
        key: 项目内唯一模型标识（如 ``"anime_face"``）。
        display_name: 人类可读的中文名称。
        license_name: 开源协议名称（仅允许 MIT / BSD / Apache-2.0 等宽松协议）。
        repo_id: HuggingFace 开源仓库 ID。
        files: 需要下载的仓库内相对文件路径元组。
        approx_size_mb: 预估下载总大小（MB）。
        description: 模型用途简介。
    """

    key: str
    display_name: str
    license_name: str
    repo_id: str
    files: tuple[str, ...]
    approx_size_mb: int
    description: str


@dataclass(frozen=True)
class ModelStatus:
    """模型在本地磁盘的就绪状态摘要。"""

    spec: ModelSpec
    local_dir: Path
    installed: bool
    missing_files: tuple[str, ...]


BUILTIN_MODELS: dict[str, ModelSpec] = {
    "anime_face": ModelSpec(
        key="anime_face",
        display_name="动漫正脸检测 (face_detect_v1.4_s)",
        license_name="MIT",
        repo_id="deepghs/anime_face_detection",
        files=("face_detect_v1.4_s/model.onnx",),
        approx_size_mb=30,
        description="检测清晰动漫人脸边界框，用于正脸优先筛选与脸部居中定位。",
    ),
    "anime_head": ModelSpec(
        key="anime_head",
        display_name="动漫人头检测 (head_detect_v2.0_s)",
        license_name="MIT",
        repo_id="deepghs/anime_head_detection",
        files=("head_detect_v2.0_s/model.onnx",),
        approx_size_mb=30,
        description="稳健定位动漫人物头部区域（含侧脸/背影），辅助防切头裁剪。",
    ),
    "wd_vit_tagger_v3": ModelSpec(
        key="wd_vit_tagger_v3",
        display_name="动漫多标签识别 (WD-ViT-Tagger-v3)",
        license_name="Apache-2.0",
        repo_id="SmilingWolf/wd-vit-tagger-v3",
        files=("model.onnx", "selected_tags.csv"),
        approx_size_mb=350,
        description="识别人物 / 动物 / 风景主体类别及表情标签，支持多选主体过滤。",
    ),
    "ccip": ModelSpec(
        key="ccip",
        display_name="动漫角色跨镜头特征聚类 (CCIP-CAFormer-24)",
        license_name="OpenRAIL",
        repo_id="deepghs/ccip_onnx",
        files=(
            "ccip-caformer-24-randaug-pruned/model_feat.onnx",
            "ccip-caformer-24-randaug-pruned/model_metrics.onnx",
        ),
        approx_size_mb=85,
        description="提取单人动漫角色 768 维视觉特征并计算角色相似度，支持无监督聚类与参考图按人名筛选。",
    ),
}


def get_model_spec(key: str) -> ModelSpec:
    """根据模型标识获取内置模型规格定义，未知标识抛出 ConfigError。"""
    normalized = key.strip()
    if normalized not in BUILTIN_MODELS:
        valid = ", ".join(BUILTIN_MODELS.keys())
        raise ConfigError(f"未注册的模型标识 {key!r}，可选值: {valid}")
    return BUILTIN_MODELS[normalized]


def build_model_file_url(
    repo_id: str,
    remote_file: str,
    *,
    endpoint: str | None = None,
) -> str:
    """构造 HuggingFace 或镜像站的直连文件下载 URL（``/resolve/main/...``）。"""
    raw_base = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).strip()
    base = (raw_base or DEFAULT_HF_ENDPOINT).rstrip("/")
    quoted_file = urllib.parse.quote(remote_file.lstrip("/"), safe="/")
    return f"{base}/{repo_id}/resolve/main/{quoted_file}"


def _build_ssl_context() -> ssl.SSLContext:
    """优先加载 certifi 根证书（兼容 Windows/macOS 冻结包），缺失时回退系统证书。"""
    try:
        import certifi  # type: ignore[import-not-found]

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _download_file_streaming(
    url: str,
    dest_path: Path,
    *,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    on_bytes: callable | None = None,  # type: ignore[valid-type]
) -> None:
    """使用纯标准库流式下载单个文件到 ``.part`` 临时文件并原子替换目标文件。"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    ssl_ctx = _build_ssl_context()
    last_exc: Exception | None = None

    for attempt in range(1, max(1, int(max_retries)) + 1):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": f"AnimeMemeStudio/{__version__}",
                "Accept": "*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                raw_len = resp.headers.get("Content-Length")
                total_bytes = int(raw_len) if (raw_len and raw_len.isdigit()) else 0
                downloaded = 0

                with part_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if on_bytes is not None:
                            on_bytes(downloaded, total_bytes)

                if downloaded == 0:
                    raise OSError("服务器返回空文件（0 字节）")
                if total_bytes > 0 and downloaded < total_bytes:
                    raise OSError(
                        f"下载不完整：已接收 {downloaded} / {total_bytes} 字节"
                    )

            os.replace(part_path, dest_path)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries:
                wait_sec = float(attempt)
                logger.warning(
                    "下载失败 (%s)，第 %d/%d 次重试（%.0fs 后）: %s",
                    dest_path.name,
                    attempt,
                    max_retries,
                    wait_sec,
                    exc,
                )
                time.sleep(wait_sec)

    assert last_exc is not None
    raise last_exc


class ModelManager:
    """本地模型目录检查与纯标准库直连流式下载管理器。"""

    def __init__(self, models_dir: str | Path | None = None) -> None:
        if models_dir is None:
            self._models_dir = resolve_effective_models_dir()
        else:
            self._models_dir = resolve_effective_models_dir(models_dir)

    @property
    def models_dir(self) -> Path:
        """返回本地模型根目录。"""
        return self._models_dir

    def model_dir(self, key: str) -> Path:
        """返回指定模型的本地子目录路径。"""
        spec = get_model_spec(key)
        return self._models_dir / spec.key

    def local_file_paths(self, key: str) -> dict[str, Path]:
        """返回指定模型各文件的本地预期路径映射（文件名 basename -> 本地路径）。"""
        spec = get_model_spec(key)
        base_dir = self._models_dir / spec.key
        return {
            Path(remote_file).name: base_dir / Path(remote_file).name
            for remote_file in spec.files
        }

    def check_status(self, key: str) -> ModelStatus:
        """检查单个模型在本地是否完整存在。"""
        spec = get_model_spec(key)
        paths = self.local_file_paths(key)
        missing = tuple(
            name
            for name, path in paths.items()
            if not (path.exists() and path.is_file() and path.stat().st_size > 0)
        )
        return ModelStatus(
            spec=spec,
            local_dir=self.model_dir(key),
            installed=(len(missing) == 0),
            missing_files=missing,
        )

    def list_statuses(self) -> list[ModelStatus]:
        """返回全部内置模型的本地就绪状态列表。"""
        return [self.check_status(key) for key in BUILTIN_MODELS]

    def get_model_file(self, key: str, filename: str = "model.onnx") -> Path:
        """获取已下载到本地的模型文件路径；若缺失则抛出带下载指引的 DependencyError。"""
        spec = get_model_spec(key)
        paths = self.local_file_paths(key)
        if filename not in paths:
            raise ConfigError(
                f"模型 {spec.key} 不包含文件 {filename!r}，可用文件: {', '.join(paths.keys())}"
            )
        target = paths[filename]
        if not (target.exists() and target.is_file() and target.stat().st_size > 0):
            raise DependencyError(
                f"缺少本地模型文件 {target}（{spec.display_name}，约 {spec.approx_size_mb} MB）。"
                f"请在桌面端「环境与模型管理」页点击下载，或在命令行运行 `anime-meme models download --model {spec.key}`。"
            )
        return target

    def download_model(
        self,
        key: str,
        *,
        endpoint: str | None = None,
        force: bool = False,
        progress_callback: ProgressCallback | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 3,
    ) -> list[Path]:
        """使用纯标准库 HTTPS 流式下载模型文件到本地模型目录（无需 huggingface-hub 或 uv）。

        Args:
            key: 模型标识（如 ``"anime_face"``）。
            endpoint: 可选镜像地址（如 ``"https://hf-mirror.com"``）；
                未提供时自动尊重环境变量 ``HF_ENDPOINT``，默认走 HuggingFace 官方源。
            force: 若为 True，即使本地已存在也重新下载覆盖。
            progress_callback: 可选实时下载进度回调（接收 ``ProgressEvent``）。
            timeout_sec: 单次 HTTP 读超时（秒）。
            max_retries: 网络瞬断时的最大重试次数。

        Returns:
            list[Path]: 下载完成后的本地文件路径列表。

        Raises:
            DependencyError: 网络连接失败、权限不足或写入失败时抛出。
        """
        spec = get_model_spec(key)
        target_dir = self.model_dir(key)
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DependencyError(
                f"无法创建模型目录 {target_dir}: {exc}。请在「环境与模型管理」页选择一个当前用户有写入权限的模型目录。"
            ) from exc

        stage_weights = [
            (f"file_{idx}", f"下载 {spec.key}/{Path(rf).name}", 1.0)
            for idx, rf in enumerate(spec.files)
        ]
        tracker = ProgressTracker(progress_callback, stage_weights=stage_weights)

        downloaded_paths: list[Path] = []
        for idx, remote_file in enumerate(spec.files):
            stage_key = f"file_{idx}"
            local_name = Path(remote_file).name
            dest_path = target_dir / local_name

            if not force and dest_path.exists() and dest_path.is_file() and dest_path.stat().st_size > 0:
                logger.info("模型文件已存在，跳过下载: %s", dest_path)
                tracker.update(stage_key, 1, 1, message="本地已存在，跳过", force=True)
                downloaded_paths.append(dest_path)
                continue

            url = build_model_file_url(spec.repo_id, remote_file, endpoint=endpoint)
            logger.info("正在流式下载模型 %s -> %s", spec.key, url)
            tracker.update(stage_key, 0, 100, message=f"正在连接 {url.split('/')[2]} ...", force=True)

            def _on_bytes(done_b: int, total_b: int, _sk: str = stage_key, _name: str = local_name) -> None:
                done_mb = done_b / (1024 * 1024)
                if total_b > 0:
                    total_mb = total_b / (1024 * 1024)
                    tracker.update(
                        _sk,
                        done_b,
                        total_b,
                        message=f"{_name} ({done_mb:.1f} / {total_mb:.1f} MB)",
                    )
                else:
                    tracker.update(
                        _sk,
                        min(95, int(done_mb)),
                        100,
                        message=f"{_name} (已下载 {done_mb:.1f} MB)",
                    )

            try:
                _download_file_streaming(
                    url,
                    dest_path,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                    on_bytes=_on_bytes,
                )
            except Exception as exc:
                raise DependencyError(
                    f"下载模型 {spec.key} ({local_name}) 失败: {exc}。\n"
                    f"提示：如网络访问 HuggingFace 受限，请在「镜像站」选择或填入 {CN_MIRROR_HF_ENDPOINT} 后重试。"
                ) from exc

            tracker.update(stage_key, 1, 1, message=f"{local_name} 下载完成", force=True)
            downloaded_paths.append(dest_path)
            logger.info("模型文件已就绪: %s", dest_path)

        tracker.finish(f"模型 {spec.key} 已就绪")
        return downloaded_paths
