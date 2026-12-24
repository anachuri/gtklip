; Inno Setup script for gtklip. Build dist/windows/gtklip first with scripts/package-windows.sh.
#define MyAppName "gtklip"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "anachuri"
#define MyAppURL "https://github.com/anachuri/gtklip"
#define MyAppExeName "gtklip.exe"

[Setup]
AppId={{7E6F2A31-9B4C-4D2A-A5E1-1F0E2C3B4A5D}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
DefaultDirName={autopf}\gtklip
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\..\dist\windows
OutputBaseFilename=gtklip-{#MyAppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "Crear un ícono en el escritorio"; GroupDescription: "Íconos adicionales:"; Flags: unchecked

[Files]
Source: "..\..\dist\windows\gtklip\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Abrir gtklip"; Flags: nowait postinstall skipifsilent
