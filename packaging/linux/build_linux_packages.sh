#!/usr/bin/env bash
# Linux 多发行版二进制打包脚本（便携 tar.gz + Ubuntu/Debian .deb + 通用 AppImage + Fedora .rpm）
#
# 前置：已先执行 pyinstaller --clean --noconfirm packaging/pyinstaller/anime-meme-studio.spec
# 用法：
#   bash packaging/linux/build_linux_packages.sh 0.1.0
set -euo pipefail

VERSION="${1:-0.1.0}"
ARCH="x86_64"
DEB_ARCH="amd64"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUNDLE_DIR="${ROOT_DIR}/dist/anime-meme-studio"
OUT_DIR="${ROOT_DIR}/dist/release"

if [[ ! -d "${BUNDLE_DIR}" ]]; then
  echo "错误：未找到 PyInstaller 产物目录 ${BUNDLE_DIR}，请先执行 PyInstaller 打包。" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

# 1. 通用 Linux 便携压缩包 (.tar.gz)
TAR_PATH="${OUT_DIR}/anime-meme-studio-${VERSION}-linux-${ARCH}.tar.gz"
tar -C "${ROOT_DIR}/dist" -czf "${TAR_PATH}" anime-meme-studio
echo "[OK] 便携包已生成: ${TAR_PATH}"

# 2. Ubuntu / Debian .deb 包（依赖系统 dpkg-deb）
if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_STAGE="${ROOT_DIR}/build/deb-stage"
  rm -rf "${DEB_STAGE}"
  mkdir -p "${DEB_STAGE}/DEBIAN" \
           "${DEB_STAGE}/opt/anime-meme-studio" \
           "${DEB_STAGE}/usr/bin" \
           "${DEB_STAGE}/usr/share/applications" \
           "${DEB_STAGE}/usr/share/doc/anime-meme-studio"

  cp -a "${BUNDLE_DIR}/." "${DEB_STAGE}/opt/anime-meme-studio/"
  ln -sf /opt/anime-meme-studio/anime-meme-gui "${DEB_STAGE}/usr/bin/anime-meme-gui"
  install -Dm644 "${ROOT_DIR}/packaging/linux/anime-meme-studio.desktop" \
    "${DEB_STAGE}/usr/share/applications/anime-meme-studio.desktop"
  install -Dm644 "${ROOT_DIR}/LICENSE" \
    "${DEB_STAGE}/usr/share/doc/anime-meme-studio/copyright"

  cat > "${DEB_STAGE}/DEBIAN/control" <<EOF
Package: anime-meme-studio
Version: ${VERSION}
Section: video
Priority: optional
Architecture: ${DEB_ARCH}
Depends: ffmpeg
Maintainer: RealRoller233 <https://github.com/RealRoller233/anime-meme-studio>
Homepage: https://github.com/RealRoller233/anime-meme-studio
Description: Cross-platform AI anime meme generator studio
 Automatically extracts anime static memes and dynamic GIFs with adjustable
 expression intensity, subtitle filtering, 3-layer GIF cropping, and CCIP
 character clustering.
EOF

  DEB_PATH="${OUT_DIR}/anime-meme-studio_${VERSION}_${DEB_ARCH}.deb"
  dpkg-deb --build --root-owner-group "${DEB_STAGE}" "${DEB_PATH}"
  echo "[OK] Ubuntu/Debian .deb 包已生成: ${DEB_PATH}"
else
  echo "[跳过] 未检测到 dpkg-deb，跳过 .deb 构建。"
fi

# 3. 通用 Linux AppImage（依赖系统安装 appimagetool）
if command -v appimagetool >/dev/null 2>&1; then
  APPDIR="${ROOT_DIR}/build/AnimeMemeStudio.AppDir"
  rm -rf "${APPDIR}"
  mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/lib/anime-meme-studio"
  cp -a "${BUNDLE_DIR}/." "${APPDIR}/usr/lib/anime-meme-studio/"
  install -Dm644 "${ROOT_DIR}/packaging/linux/anime-meme-studio.desktop" \
    "${APPDIR}/anime-meme-studio.desktop"
  cat > "${APPDIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "${0}")")"
exec "${HERE}/usr/lib/anime-meme-studio/anime-meme-gui" "$@"
EOF
  chmod +x "${APPDIR}/AppRun"
  # AppImage 需要一个图标文件，生成轻量 SVG 占位图标以免缺少图标报错
  cat > "${APPDIR}/anime-meme-studio.svg" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <rect width="256" height="256" rx="48" fill="#2b5cff"/>
  <text x="128" y="156" font-size="112" text-anchor="middle" fill="#ffffff" font-family="sans-serif">AM</text>
</svg>
EOF
  if ! grep -q '^Icon=' "${APPDIR}/anime-meme-studio.desktop"; then
    echo "Icon=anime-meme-studio" >> "${APPDIR}/anime-meme-studio.desktop"
  fi
  APPIMAGE_PATH="${OUT_DIR}/AnimeMemeStudio-${VERSION}-${ARCH}.AppImage"
  ARCH="${ARCH}" appimagetool --no-appstream "${APPDIR}" "${APPIMAGE_PATH}"
  echo "[OK] 通用 AppImage 已生成: ${APPIMAGE_PATH}"
else
  echo "[跳过] 未检测到 appimagetool，跳过 AppImage 构建。"
fi

# 4. Fedora / RHEL .rpm 包（依赖 rpmbuild）
if command -v rpmbuild >/dev/null 2>&1; then
  RPM_TOP="${ROOT_DIR}/build/rpmbuild"
  rm -rf "${RPM_TOP}"
  mkdir -p "${RPM_TOP}"/{BUILD,RPMS,SOURCES,SPECS,SRPMS,TMP}
  cp -a "${BUNDLE_DIR}" "${RPM_TOP}/SOURCES/anime-meme-studio"
  cp "${ROOT_DIR}/packaging/linux/anime-meme-studio.desktop" "${RPM_TOP}/SOURCES/"
  cp "${ROOT_DIR}/LICENSE" "${RPM_TOP}/SOURCES/"
  cp "${ROOT_DIR}/packaging/linux/anime-meme-studio.rpm.spec" "${RPM_TOP}/SPECS/"
  rpmbuild -bb \
    --define "_topdir ${RPM_TOP}" \
    --define "_tmppath ${RPM_TOP}/TMP" \
    --define "app_version ${VERSION}" \
    "${RPM_TOP}/SPECS/anime-meme-studio.rpm.spec"
  find "${RPM_TOP}/RPMS" -name '*.rpm' -exec cp {} "${OUT_DIR}/" \;
  echo "[OK] Fedora/RHEL .rpm 包已生成至: ${OUT_DIR}"
else
  echo "[跳过] 未检测到 rpmbuild，跳过 .rpm 构建。"
fi
