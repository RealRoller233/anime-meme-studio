"""支持通过 ``python -m anime_meme`` 直接调用命令行工具。"""

from anime_meme.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
