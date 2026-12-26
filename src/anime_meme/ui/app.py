"""Anime Meme Studio 跨平台桌面 GUI 启动入口（``anime-meme-gui``）。"""

from __future__ import annotations

import sys


def main() -> int:
    """启动 PySide6 桌面图形界面；未安装 ``PySide6`` 时打印清晰安装指引。"""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            "[提示] 当前虚拟环境尚未安装 PySide6 桌面界面依赖。\n"
            '请先运行：uv pip install --python .venv/bin/python -e ".[dev,gui]"',
            file=sys.stderr,
        )
        return 1

    from anime_meme.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Anime Meme Studio")
    app.setOrganizationName("anime-meme-studio")
    window = MainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
