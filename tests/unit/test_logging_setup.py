"""统一日志模块的单元测试。"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from anime_meme.core.exceptions import ConfigError
from anime_meme.core.logging_setup import (
    ROOT_LOGGER_NAME,
    get_logger,
    parse_log_level,
    setup_logging,
)


def test_parse_log_level_valid_and_invalid() -> None:
    """验证合法字符串/整型级别可正常解析，非法值抛出 ConfigError。"""
    assert parse_log_level("debug") == logging.DEBUG
    assert parse_log_level("INFO") == logging.INFO
    assert parse_log_level(logging.WARNING) == logging.WARNING

    with pytest.raises(ConfigError):
        parse_log_level("VERBOSE")
    with pytest.raises(ConfigError):
        parse_log_level(True)
    with pytest.raises(ConfigError):
        parse_log_level(999)


def test_setup_logging_is_idempotent() -> None:
    """重复调用 setup_logging 不应叠加重复的处理器。"""
    logger1 = setup_logging(level="INFO")
    logger2 = setup_logging(level="DEBUG")

    assert logger1 is logger2
    assert logger2.name == ROOT_LOGGER_NAME
    assert logger2.level == logging.DEBUG
    assert len(logger2.handlers) == 1
    assert logger2.propagate is False


def test_setup_logging_writes_to_file(tmp_path: Path) -> None:
    """指定 log_file 时应自动创建目录并写入 UTF-8 日志。"""
    log_path = tmp_path / "logs" / "app.log"
    root_logger = setup_logging(level="INFO", log_file=log_path)

    child = get_logger("video.reader")
    assert child.name == f"{ROOT_LOGGER_NAME}.video.reader"
    child.info("测试日志写入成功")

    for handler in root_logger.handlers:
        handler.flush()

    content = log_path.read_text(encoding="utf-8")
    assert "测试日志写入成功" in content
    assert "anime_meme.video.reader" in content

    # 清理文件句柄，避免影响后续测试
    setup_logging(level="INFO", log_file=None)


def test_setup_logging_invalid_rotation_params() -> None:
    """轮转大小或备份数为非法值时应抛出 ConfigError。"""
    with pytest.raises(ConfigError):
        setup_logging(max_bytes=0)
    with pytest.raises(ConfigError):
        setup_logging(backup_count=-1)
