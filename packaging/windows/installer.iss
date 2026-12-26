; Anime Meme Studio Windows Inno Setup 安装包脚本（GPL-3.0-or-later）
#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif

[Setup]
AppName=Anime Meme Studio
AppVersion={#MyAppVersion}
AppPublisher=RealRoller233
AppPublisherURL=https://github.com/RealRoller233/anime-meme-studio
DefaultDirName={autopf}\Anime Meme Studio
DefaultGroupName=Anime Meme Studio
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist\release
OutputBaseFilename=AnimeMemeStudio-{#MyAppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "..\..\dist\anime-meme-studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Anime Meme Studio"; Filename: "{app}\anime-meme-gui.exe"
Name: "{autodesktop}\Anime Meme Studio"; Filename: "{app}\anime-meme-gui.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\anime-meme-gui.exe"; Description: "Launch Anime Meme Studio"; Flags: nowait postinstall skipifsilent
