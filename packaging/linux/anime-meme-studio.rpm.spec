%global debug_package %{nil}
%global __os_install_post %{nil}
%define _build_id_links none
%define _binary_payload w2.zstdio

Name:           anime-meme-studio
Version:        %{?app_version}%{!?app_version:0.1.0}
Release:        1%{?dist}
Summary:        Cross-platform AI anime meme generator studio
License:        GPL-3.0-or-later
URL:            https://github.com/RealRoller233/anime-meme-studio

Requires:       ffmpeg
AutoReqProv:    no

%description
Cross-platform desktop application for automatically extracting anime static
memes and dynamic GIFs with expression exaggeration preference, dual-dimension
subtitle filtering, multi-subject selection, 3-layer GIF motion cropping, and
CCIP character clustering.

%install
rm -rf %{buildroot}
mkdir -p %{buildroot}/opt/anime-meme-studio
mkdir -p %{buildroot}/usr/bin
mkdir -p %{buildroot}/usr/share/applications
mkdir -p %{buildroot}/usr/share/licenses/%{name}

cp -a %{_sourcedir}/anime-meme-studio/* %{buildroot}/opt/anime-meme-studio/
ln -sf /opt/anime-meme-studio/anime-meme-gui %{buildroot}/usr/bin/anime-meme-gui
install -Dm644 %{_sourcedir}/anime-meme-studio.desktop %{buildroot}/usr/share/applications/anime-meme-studio.desktop
install -Dm644 %{_sourcedir}/LICENSE %{buildroot}/usr/share/licenses/%{name}/LICENSE

%files
/opt/anime-meme-studio
/usr/bin/anime-meme-gui
/usr/share/applications/anime-meme-studio.desktop
%license /usr/share/licenses/%{name}/LICENSE
