#!/usr/bin/env bash
# macOS .app 与 .dmg 镜像构建脚本
# 用法（在项目根目录执行）：
#   bash packaging/macos/build_dmg.sh 0.1.0
set -euo pipefail

VERSION="${1:-0.1.0}"
ARCH="$(uname -m)"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP_BUNDLE="${ROOT_DIR}/dist/Anime Meme Studio.app"
OUT_DIR="${ROOT_DIR}/dist/release"

cd "${ROOT_DIR}"
pyinstaller --clean --noconfirm packaging/pyinstaller/anime-meme-studio.spec

if [[ ! -d "${APP_BUNDLE}" ]]; then
  echo "错误：未找到 macOS 应用包 ${APP_BUNDLE}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
DMG_STAGE="${ROOT_DIR}/build/dmg-stage"
rm -rf "${DMG_STAGE}"
mkdir -p "${DMG_STAGE}"
cp -R "${APP_BUNDLE}" "${DMG_STAGE}/"
ln -s /Applications "${DMG_STAGE}/Applications"

DMG_PATH="${OUT_DIR}/AnimeMemeStudio-${VERSION}-macos-${ARCH}.dmg"
rm -f "${DMG_PATH}"
hdiutil create \
  -volname "Anime Meme Studio" \
  -srcfolder "${DMG_STAGE}" \
  -ov \
  -format UDZO \
  "${DMG_PATH}"

echo "[OK] macOS DMG 镜像已生成: ${DMG_PATH}"
