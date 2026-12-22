; Inno Setup script (optional) - builds Render3D-Setup.exe from dist\Render3D.
; Requires Inno Setup 6: iscc packaging\render3d.iss
; Note: install into a folder WITHOUT Vietnamese characters/spaces if you also keep tools there.
#define MyAppVersion "1.0.0"
[Setup]
AppId={{6C1B8E0B-7A4D-4F3C-9B1E-3D2F7A9C1E55}
AppName=Render3D
AppVersion={#MyAppVersion}
AppPublisher=Render3D
DefaultDirName=C:\Render3D
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=Render3D-{#MyAppVersion}-Setup
SetupIconFile=..\render3d\resources\render3d.ico
Compression=lzma2/max
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest

[Files]
Source: "..\dist\Render3D\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Render3D"; Filename: "{app}\Render3D.exe"
Name: "{autodesktop}\Render3D"; Filename: "{app}\Render3D.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Run]
Filename: "{app}\Render3D.exe"; Description: "Start Render3D"; Flags: nowait postinstall skipifsilent
