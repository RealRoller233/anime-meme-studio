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
   - **Arch Linux**：`PKGBUILD`（源码原生版）与 `PKGBUILD-bin`（零缺包预编译二进制版，推荐日常安装）
   - **校验清单**：`SHA256SUMS.txt`

你在 GitHub Releases 页面检查草稿无误、补充中文更新说明后点击 **Publish release** 即可正式对外发布，旧版本用户的「检查更新」功能会自动发现该新版本。

---

## 二、各平台本地手动打包说明

### 1. Arch Linux（推荐 `PKGBUILD-bin` 零缺包一键安装，另附源码版 `PKGBUILD`）
```bash
# 方式 A（推荐，仅依赖官方仓库 ffmpeg，无需从 AUR 编 Python 依赖）：
cd packaging/arch
makepkg -p PKGBUILD-bin -si

# 方式 B（源码原生版，需系统/AUR 已具备全部 Python 依赖）：
sudo pacman -S --needed base-devel python-build python-installer python-wheel python-setuptools ffmpeg pyside6
cd packaging/arch
updpkgsums          # 将 PKGBUILD 中的 SKIP 替换为正式源码包 SHA256
makepkg -si         # 构建并安装到系统（自动注册桌面应用菜单快捷方式）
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
