# -*- mode: python ; coding: utf-8 -*-
"""Anime Meme Studio 跨平台 PyInstaller (--onedir) 统一打包配置。

用法（在项目根目录执行）：
    pyinstaller --clean --noconfirm packaging/pyinstaller/anime-meme-studio.spec

说明：
- 采用 --onedir 目录模式：启动快、Windows 杀毒软件误报远低于 --onefile；
- 严禁将本地 models/ 模型权重或测试视频/数据库打包进安装包（模型首次按需下载）。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve().parents[1]
ENTRY_SCRIPT = PROJECT_ROOT / "packaging" / "pyinstaller" / "entry_gui.py"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default_config.yaml"
LICENSE_FILE = PROJECT_ROOT / "LICENSE"

datas = []
if DEFAULT_CONFIG.exists():
    datas.append((str(DEFAULT_CONFIG), "configs"))
if LICENSE_FILE.exists():
    datas.append((str(LICENSE_FILE), "."))

binaries = []
hiddenimports = [
    "anime_meme.cli",
    "anime_meme.core.app_paths",
    "anime_meme.core.updater",
    "anime_meme.ui.app",
    "anime_meme.ui.main_window",
    "anime_meme.ui.extract_tab",
    "anime_meme.ui.library_tab",
    "anime_meme.ui.models_tab",
    "anime_meme.ui.help_tab",
]

for pkg in ("onnxruntime", "av", "cv2", "scenedetect", "pysubs2", "certifi"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

for pkg in ("anime_meme", "av", "scenedetect"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(PROJECT_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "_pytest",
        "tkinter",
        "matplotlib",
        "IPython",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="anime-meme-gui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="anime-meme-studio",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Anime Meme Studio.app",
        icon=None,
        bundle_identifier="io.github.realroller233.animememestudio",
        info_plist={
            "CFBundleShortVersionString": "0.2.0",
            "CFBundleVersion": "0.2.0",
            "NSHighResolutionCapable": True,
        },
    )
