[Setup]
AppId=LocalMind.Desktop
AppName=LocalMind
AppVersion={#AppVersion}
AppPublisher=LocalMind
DefaultDirName={localappdata}\Programs\LocalMind
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
AllowNoIcons=yes
WizardStyle=modern
Compression=zip/3
SetupIconFile={#Logo}
UninstallDisplayIcon={app}\LocalMind.exe
OutputDir={#Output}
OutputBaseFilename=LocalMind-{#AppVersion}-Setup-x64
CloseApplications=yes
RestartApplications=no

[Messages]
SetupWindowTitle=安装 %1
WelcomeLabel1=安装 [name]
SelectDirLabel3=选择 [name] 的安装目录。索引保存位置将在首次启动时单独设置。
ButtonNext=下一步(&N)
ButtonBack=上一步(&B)
ButtonCancel=取消
ButtonInstall=安装(&I)
ButtonFinish=完成
WizardSelectDir=安装位置
SelectDirDesc=将 LocalMind 安装到哪个文件夹？
SelectDirBrowseLabel=如需更改位置，请点击“浏览”。
ButtonBrowse=浏览(&B)…
WizardSelectTasks=快捷方式
SelectTasksDesc=选择要创建的快捷方式。
SelectTasksLabel2=安装时的附加选项：
ReadyLabel2a=点击“安装”开始，或返回上一步修改设置。
ReadyLabel2b=点击“安装”开始。
ReadyLabel1=现在可以将 [name] 安装到这台电脑。
WizardReady=准备安装
WizardInstalling=正在安装
FinishedHeadingLabel=安装完成
FinishedLabelNoIcons=[name] 已安装。点击“完成”退出。

[Files]
Source: "{#Package}\*"; DestDir: "{app}"; Excludes: "\runtime\Lib\site-packages\Scripts\*,\runtime\Lib\site-packages\bin\*,direct_url.json"; Flags: recursesubdirs ignoreversion

[Tasks]
Name: desktop; Description: "创建桌面快捷方式"; Flags: unchecked

[Icons]
Name: "{userprograms}\LocalMind"; Filename: "{app}\LocalMind.exe"; AppUserModelID: "LocalMind.Desktop"
Name: "{userdesktop}\LocalMind"; Filename: "{app}\LocalMind.exe"; AppUserModelID: "LocalMind.Desktop"; Tasks: desktop

[Run]
Filename: "{app}\LocalMind.exe"; Description: "打开 LocalMind"; Flags: nowait postinstall skipifsilent

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if Length(ExpandConstant('{app}')) > {#MaxRoot} then
    Result := '安装路径太长，请返回选择一个较短的目录。索引可以单独放在其他位置。';
end;
