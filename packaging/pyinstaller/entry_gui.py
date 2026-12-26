"""PyInstaller 跨平台桌面打包入口脚本。"""

from __future__ import annotations

import sys

from anime_meme.ui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
