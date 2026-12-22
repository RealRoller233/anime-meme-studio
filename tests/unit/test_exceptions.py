"""核心异常体系的单元测试。"""

from __future__ import annotations

import pytest

from anime_meme.core.exceptions import (
    AnimeMemeError,
    ConfigError,
    DependencyError,
    ExportError,
    SubtitleError,
    VideoReadError,
)


@pytest.mark.parametrize(
    "exc_cls",
    [ConfigError, DependencyError, VideoReadError, SubtitleError, ExportError],
)
def test_custom_exceptions_inherit_from_base(exc_cls: type[AnimeMemeError]) -> None:
    """所有细分异常都应继承自 AnimeMemeError 并保留中文错误消息。"""
    err = exc_cls("测试错误消息")

    assert isinstance(err, AnimeMemeError)
    assert isinstance(err, Exception)
    assert str(err) == "测试错误消息"
