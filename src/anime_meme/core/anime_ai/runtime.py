"""跨平台 ONNX Runtime 推理会话与硬件后端（Provider）统一封装。

按 ``DevicePreference`` 自动选择可用的硬件加速后端（CUDA / DirectML / CoreML），
在无独显或驱动不可用时平滑回退到 ``CPUExecutionProvider``，严禁硬编码绑定 CUDA。
属于纯 Python 核心层，严禁导入 PySide6。
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from anime_meme.core.config import DevicePreference
from anime_meme.core.exceptions import ConfigError, DependencyError
from anime_meme.core.logging_setup import get_logger

logger = get_logger(__name__)

CPU_PROVIDER = "CPUExecutionProvider"

_PROVIDER_PRIORITY: dict[DevicePreference, tuple[str, ...]] = {
    DevicePreference.AUTO: (
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        CPU_PROVIDER,
    ),
    DevicePreference.CUDA: ("CUDAExecutionProvider", CPU_PROVIDER),
    DevicePreference.DML: ("DmlExecutionProvider", CPU_PROVIDER),
    DevicePreference.COREML: ("CoreMLExecutionProvider", CPU_PROVIDER),
    DevicePreference.CPU: (CPU_PROVIDER,),
}


def _import_onnxruntime() -> Any:
    """按需导入 onnxruntime，缺失时抛出清晰的 DependencyError。"""
    try:
        return importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise DependencyError(
            "未安装 onnxruntime，请先在项目虚拟环境中安装依赖（uv pip install -e '.[dev]'）。"
        ) from exc


def _parse_device_preference(
    preference: DevicePreference | str,
) -> DevicePreference:
    """校验并规范化推理设备偏好枚举。"""
    if isinstance(preference, DevicePreference):
        return preference
    if isinstance(preference, str):
        try:
            return DevicePreference(preference.strip().lower())
        except ValueError as exc:
            valid = ", ".join(item.value for item in DevicePreference)
            raise ConfigError(
                f"不支持的设备偏好 {preference!r}，可选值: {valid}"
            ) from exc
    raise ConfigError(
        f"device_preference 必须为 DevicePreference 或字符串，实际为 {type(preference).__name__}"
    )


def resolve_providers(
    device_preference: DevicePreference | str = DevicePreference.AUTO,
    *,
    available_providers: Sequence[str] | None = None,
) -> list[str]:
    """根据用户设备偏好与当前环境可用后端，解析最终传入 ONNX Runtime 的 Provider 列表。

    Args:
        device_preference: 期望的硬件偏好（auto / cpu / cuda / dml / coreml）。
        available_providers: 可选外部注入的可用后端列表（用于单元测试离线模拟）；
            为 None 时自动查询本机 ``onnxruntime.get_available_providers()``。

    Returns:
        list[str]: 按优先级排序且当前环境真实可用的执行后端列表，始终保底 CPU。

    Raises:
        ConfigError: ``device_preference`` 非法时抛出。
        DependencyError: 未安装 onnxruntime 或无任何可用后端时抛出。
    """
    pref = _parse_device_preference(device_preference)
    if available_providers is None:
        ort = _import_onnxruntime()
        available = [str(item) for item in ort.get_available_providers()]
    else:
        available = [str(item) for item in available_providers]

    if not available:
        raise DependencyError("ONNX Runtime 未报告任何可用执行后端（Provider）。")

    available_set = set(available)
    priority = _PROVIDER_PRIORITY[pref]
    selected = [provider for provider in priority if provider in available_set]

    # 当用户明确指定 GPU 后端但本机未安装对应 Provider 时，记录警告并优雅回退 CPU
    if pref not in (DevicePreference.AUTO, DevicePreference.CPU):
        desired_gpu = priority[0]
        if desired_gpu not in available_set:
            logger.warning(
                "请求的推理后端 %s 当前不可用（可用列表: %s），自动回退至 CPU 模式。",
                desired_gpu,
                ", ".join(available),
            )

    if not selected:
        if CPU_PROVIDER in available_set:
            selected = [CPU_PROVIDER]
        else:
            selected = [available[0]]

    logger.debug("ONNX 推理后端解析完成 (pref=%s): %s", pref.value, selected)
    return selected


class OnnxSessionWrapper:
    """轻量 ONNX Runtime 推理会话封装，统一错误处理与输入输出元信息查询。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device_preference: DevicePreference | str = DevicePreference.AUTO,
        intra_op_num_threads: int = 0,
    ) -> None:
        path = Path(model_path)
        if not path.exists() or not path.is_file():
            raise DependencyError(f"ONNX 模型文件不存在: {path}")

        ort = _import_onnxruntime()
        providers = resolve_providers(device_preference)

        sess_options = ort.SessionOptions()
        graph_opt = getattr(ort, "GraphOptimizationLevel", None)
        if graph_opt is not None and hasattr(graph_opt, "ORT_ENABLE_ALL"):
            sess_options.graph_optimization_level = graph_opt.ORT_ENABLE_ALL
        if intra_op_num_threads > 0:
            sess_options.intra_op_num_threads = intra_op_num_threads

        try:
            self._session = ort.InferenceSession(
                str(path),
                sess_options=sess_options,
                providers=providers,
            )
        except Exception as exc:
            # 若 GPU Provider 初始化失败（如驱动/CUDA库版本不匹配），自动降级为纯 CPU 重试一次
            if providers != [CPU_PROVIDER]:
                logger.warning(
                    "使用 %s 初始化模型 %s 失败 (%s)，自动降级为纯 CPU 重试。",
                    providers,
                    path.name,
                    exc,
                )
                try:
                    self._session = ort.InferenceSession(
                        str(path),
                        sess_options=sess_options,
                        providers=[CPU_PROVIDER],
                    )
                except Exception as cpu_exc:
                    raise DependencyError(
                        f"无法加载 ONNX 模型 {path}: {cpu_exc}"
                    ) from cpu_exc
            else:
                raise DependencyError(f"无法加载 ONNX 模型 {path}: {exc}") from exc

        self._model_path = path
        self._input_metas = list(self._session.get_inputs())
        self._output_metas = list(self._session.get_outputs())
        logger.info(
            "ONNX 模型已加载: %s (providers=%s)",
            path.name,
            self.active_providers,
        )

    @property
    def model_path(self) -> Path:
        """返回已加载的本地模型路径。"""
        return self._model_path

    @property
    def input_names(self) -> list[str]:
        """返回模型输入张量名称列表。"""
        return [meta.name for meta in self._input_metas]

    @property
    def input_shapes(self) -> list[list[Any]]:
        """返回模型输入张量形状列表。"""
        return [list(meta.shape) for meta in self._input_metas]

    @property
    def supports_dynamic_batch(self) -> bool:
        """判断模型第 0 维（Batch 维）是否支持动态批处理（如 ``None`` / ``'batch'`` / ``-1``）。"""
        return session_supports_dynamic_batch(self)

    @property
    def output_names(self) -> list[str]:
        """返回模型输出张量名称列表。"""
        return [meta.name for meta in self._output_metas]

    @property
    def active_providers(self) -> list[str]:
        """返回当前会话实际启用的执行后端列表。"""
        return [str(p) for p in self._session.get_providers()]

    def run(self, inputs: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        """执行一次前向推理并返回所有输出张量。"""
        try:
            outputs = self._session.run(self.output_names, dict(inputs))
        except Exception as exc:
            raise DependencyError(
                f"ONNX 模型推理执行失败 ({self._model_path.name}): {exc}"
            ) from exc
        return [np.asarray(out) for out in outputs]


def session_supports_dynamic_batch(session: Any) -> bool:
    """检查任意 ONNX 推理会话输入第 0 维是否支持动态 Batch（Batch > 1）。"""
    shapes = getattr(session, "input_shapes", None)
    if not shapes or not shapes[0]:
        return False
    dim0 = shapes[0][0]
    if dim0 is None or isinstance(dim0, str):
        return True
    if isinstance(dim0, int) and dim0 <= 0:
        return True
    return False
