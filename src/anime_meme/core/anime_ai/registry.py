"""开源 ONNX 动漫视觉模型注册表与本地管理器。

统一管理模型清单（含开源协议、仓库来源、预计体积）及本地 ``models/`` 存放路径。
所有模型默认**不会**在分析阶段自动联网下载，必须由用户显式调用下载命令获取。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import importlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from anime_meme.core.exceptions import ConfigError, DependencyError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)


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


class ModelManager:
    """本地 ``models/`` 模型目录检查与显式下载管理器。"""

    def __init__(self, models_dir: str | Path = "models") -> None:
        self._models_dir = Path(models_dir)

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
        return {Path(remote_file).name: base_dir / Path(remote_file).name for remote_file in spec.files}

    def check_status(self, key: str) -> ModelStatus:
        """检查单个模型在本地是否完整存在。"""
        spec = get_model_spec(key)
        paths = self.local_file_paths(key)
        missing = tuple(
            name for name, path in paths.items() if not (path.exists() and path.is_file())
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
        if not (target.exists() and target.is_file()):
            raise DependencyError(
                f"缺少本地模型文件 {target}（{spec.display_name}，约 {spec.approx_size_mb} MB）。"
                f"请先运行 `.venv/bin/anime-meme models download --model {spec.key}` 下载后再启用 AI 模式。"
            )
        return target

    def download_model(
        self,
        key: str,
        *,
        endpoint: str | None = None,
        force: bool = False,
    ) -> list[Path]:
        """显式从 HuggingFace（或指定镜像站）下载模型文件到本地 ``models/`` 目录。

        Args:
            key: 模型标识（如 ``"anime_face"``）。
            endpoint: 可选镜像地址（如 ``"https://hf-mirror.com"``）；
                未提供时自动尊重环境变量 ``HF_ENDPOINT``。
            force: 若为 True，即使本地已存在也重新下载覆盖。

        Returns:
            list[Path]: 下载完成后的本地文件路径列表。

        Raises:
            DependencyError: 缺少 ``huggingface_hub`` 或网络下载失败时抛出。
        """
        spec = get_model_spec(key)
        try:
            hf_hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise DependencyError(
                "未安装 huggingface-hub，无法下载模型，请先执行 uv pip install -e '.[dev]'。"
            ) from exc

        target_dir = self.model_dir(key)
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or None

        downloaded_paths: list[Path] = []
        for remote_file in spec.files:
            local_name = Path(remote_file).name
            dest_path = target_dir / local_name
            if not force and dest_path.exists() and dest_path.is_file():
                logger.info("模型文件已存在，跳过下载: %s", dest_path)
                downloaded_paths.append(dest_path)
                continue

            logger.info(
                "正在下载模型 %s -> %s (repo=%s)...",
                spec.key,
                remote_file,
                spec.repo_id,
            )
            try:
                cached = hf_hub.hf_hub_download(
                    repo_id=spec.repo_id,
                    filename=remote_file,
                    endpoint=resolved_endpoint,
                )
                shutil.copy2(cached, dest_path)
            except Exception as exc:
                raise DependencyError(
                    f"下载模型 {spec.key} ({remote_file}) 失败: {exc}。"
                    "若处于网络受限环境，可通过 --mirror https://hf-mirror.com 或设置 HF_ENDPOINT 重试。"
                ) from exc

            downloaded_paths.append(dest_path)
            logger.info("模型文件已就绪: %s", dest_path)

        return downloaded_paths
