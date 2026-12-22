"""统一日志初始化与获取模块。

基于 Python 标准库 ``logging`` 实现跨平台控制台与轮转文件日志，
不依赖任何第三方库或 GUI 框架。
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from anime_meme.core.exceptions import ConfigError

ROOT_LOGGER_NAME = "anime_meme"
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_VALID_LEVEL_NAMES: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def parse_log_level(level: str | int) -> int:
    """将日志级别名称或整数解析为标准 ``logging`` 数值级别。

    Args:
        level: 日志级别字符串（如 ``"INFO"``、``"debug"``）或标准整型级别。

    Returns:
        int: 对应的标准日志级别数值。

    Raises:
        ConfigError: 当传入非法级别或不支持的类型时抛出。
    """
    if isinstance(level, bool):
        raise ConfigError(f"日志级别不能为布尔值: {level!r}")

    if isinstance(level, int):
        if level in _VALID_LEVEL_NAMES.values():
            return level
        raise ConfigError(f"不支持的整型日志级别: {level}")

    if isinstance(level, str):
        normalized = level.strip().upper()
        if normalized in _VALID_LEVEL_NAMES:
            return _VALID_LEVEL_NAMES[normalized]
        raise ConfigError(
            f"不支持的日志级别 {level!r}，可选值: {', '.join(_VALID_LEVEL_NAMES)}"
        )

    raise ConfigError(f"日志级别类型无效: {type(level).__name__}")


def _clear_handlers(logger: logging.Logger) -> None:
    """安全关闭并移除指定日志器上已有的全部处理器，防止重复输出和句柄泄漏。"""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def setup_logging(
    level: str | int = "INFO",
    log_file: str | Path | None = None,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """初始化并返回项目统一根日志器（幂等操作，重复调用不产生重复输出）。

    Args:
        level: 最低输出日志级别，支持字符串（如 ``"INFO"``）或标准整型级别。
        log_file: 可选日志文件路径；若指定，将启用按体积切分的轮转文件日志。
        max_bytes: 单个轮转日志文件最大字节数，默认 5 MiB。
        backup_count: 保留的历史轮转日志文件份数，默认 3 份。

    Returns:
        logging.Logger: 已配置完成的 ``anime_meme`` 根日志器。

    Raises:
        ConfigError: 当日志级别或轮转参数不合法时抛出。
    """
    numeric_level = parse_log_level(level)

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ConfigError(f"max_bytes 必须为正整数，当前值: {max_bytes!r}")
    if (
        isinstance(backup_count, bool)
        or not isinstance(backup_count, int)
        or backup_count < 0
    ):
        raise ConfigError(f"backup_count 必须为非负整数，当前值: {backup_count!r}")

    logger = logging.getLogger(ROOT_LOGGER_NAME)
    _clear_handlers(logger)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    console_handler = logging.StreamHandler(stream=sys.stderr)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """获取归属于项目统一命名空间的子日志器。

    Args:
        name: 模块名称（推荐传入 ``__name__``，也可传入短名如 ``"video"``）。

    Returns:
        logging.Logger: 对应的日志器实例。
    """
    if name == ROOT_LOGGER_NAME or name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
