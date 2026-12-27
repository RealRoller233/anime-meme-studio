# 跨平台打包与正式发版指南（Windows / macOS / Arch / Ubuntu / Fedora）

本软件源码与发行包遵循 **GNU GPLv3 (`GPL-3.0-or-later`)** 开源发布；所有打包产物均**不内嵌** AI 模型权重（首次运行按需下载）。

---

## 一、一键触发 GitHub Actions 三端自动打包发版（最推荐）

当你完成所有功能测试、准备发布新版本（例如 `v0.2.0`）时，只需 3 步：

1. 同步更新以下 4 处的版本号并合并到 `main`：
   - `pyproject.toml` 中的 `version`
   - `src/anime_meme/__init__.py` 中的 `__version__`
   - `packaging/arch/PKGBUILD` 中的 `pkgver`
   - `packaging/pyinstaller/anime-meme-studio.spec` 中的 macOS `CFBundleShortVersionString`
2. 在本地拉取最新 `main`，打版本标签并推送（由你本人审查后执行）：
   ```bash
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin v0.2.0
   ```
3. GitHub Actions（[release.yml](../.github/workflows/release.yml)）会自动先跑全量 `pytest`，通过后在 Windows / macOS / Linux 三端并行打包并生成 **Release 草稿（Draft）**，包含：
   - **Windows**：`anime-meme-studio-<ver>-windows-x64-portable.zip`
   - **macOS**：`AnimeMemeStudio-<ver>-macos-<arch>.dmg`
   - **Ubuntu / Debian**：`anime-meme-studio_<ver>_amd64.deb`
   - **Fedora / RHEL**：`anime-meme-studio-<ver>-1.*.x86_64.rpm`
   - **Linux 通用**：`anime-meme-studio-<ver>-linux-x86_64.tar.gz`（如已安装 `appimagetool` 同步产出 `.AppImage`）
   - **Arch Linux**：`PKGBUILD`（源码原生版，100% 仅依赖官方仓库）与 `PKGBUILD-bin`（预编译二进制版）
   - **校验清单**：`SHA256SUMS.txt`

你在 GitHub Releases 页面检查草稿无误、补充中文更新说明后点击 **Publish release** 即可正式对外发布，旧版本用户的「检查更新」功能会自动发现该新版本。

---

## 二、各平台本地手动打包说明

### 1. Arch Linux（源码版与二进制版均 100% 脱离 AUR/yay，直接 `makepkg -si`）
```bash
# 方式 A（源码原生版，体积 < 1 MB，直接复用系统 python-onnxruntime-cuda / pyside6）：
cd packaging/arch
makepkg -si         # 全部 depends 均来自 Arch 官方仓库，无需提前用 yay 装任何 AUR 包

# 方式 B（预编译二进制版，仅依赖官方仓库 ffmpeg，无需 PyPI 联网）：
cd packaging/arch
makepkg -p PKGBUILD-bin -si
```

### 2. Ubuntu / Debian / Fedora（Linux 二进制包）
```bash
# 在项目虚拟环境中安装 GUI 与 PyInstaller
uv pip install --python .venv/bin/python -e ".[gui]" pyinstaller

# 1. 生成 PyInstaller 目录产物
.venv/bin/pyinstaller --clean --noconfirm packaging/pyinstaller/anime-meme-studio.spec

# 2. 按当前系统可用工具生成 .tar.gz / .deb / .AppImage / .rpm
bash packaging/linux/build_linux_packages.sh 0.1.0
```
- Ubuntu / Debian 安装：`sudo apt install ./dist/release/anime-meme-studio_0.1.0_amd64.deb`
- Fedora 安装：`sudo dnf install ./dist/release/anime-meme-studio-0.1.0-1.*.rpm`

### 3. Windows（PowerShell）
```powershell
uv pip install --python .venv/Scripts/python.exe -e ".[gui]" pyinstaller
.\packaging\windows\build_windows.ps1 -Version 0.1.0
```
- 若本机已安装 Inno Setup（`iscc`），脚本会自动额外生成图形化安装向导 `.exe`；
- Windows 用户运行软件后，如未把 `ffmpeg.exe` 配进环境变量，可在 **「环境与模型管理」** 页直接点击 **「浏览...」** 指定本地 `ffmpeg.exe`。

### 4. macOS
```bash
uv pip install --python .venv/bin/python -e ".[gui]" pyinstaller
bash packaging/macos/build_dmg.sh 0.1.0
```
- 生成的 `.dmg` 打开后将 `Anime Meme Studio.app` 拖入 `Applications` 即可使用（建议通过 Homebrew 安装 `brew install ffmpeg`，或在「环境与模型管理」页指定路径）。
