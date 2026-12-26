"""PySide6 跨平台桌面图形界面子包。

架构约束：
- 仅本子包允许导入 ``PySide6``；``core/``、``storage/`` 与 ``services/`` 始终保持纯 Python。
- 界面逻辑通过后台 ``QThread`` 调用核心引擎与服务，绝不阻塞主事件循环。
"""

from anime_meme.ui.library_state import (
    LibraryFilterState,
    LibrarySnapshot,
    ReprocessAssetSpec,
    ReprocessResult,
    execute_reprocess_asset,
    format_asset_card_caption,
    format_asset_detail_text,
    load_library_snapshot,
)
from anime_meme.ui.state import (
    ExtractMode,
    ExtractTaskSpec,
    execute_extract_task,
    format_embedded_track_label,
)

__all__ = [
    "ExtractMode",
    "ExtractTaskSpec",
    "LibraryFilterState",
    "LibrarySnapshot",
    "ReprocessAssetSpec",
    "ReprocessResult",
    "execute_extract_task",
    "execute_reprocess_asset",
    "format_asset_card_caption",
    "format_asset_detail_text",
    "format_embedded_track_label",
    "load_library_snapshot",
]
