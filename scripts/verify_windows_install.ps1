param([Parameter(Mandatory)][string]$Installer)
$ErrorActionPreference = 'Stop'
$installerPath = (Resolve-Path -LiteralPath $Installer).Path
$key = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\LocalMind.Desktop_is1'
$protected = @("HKCU:\$key", "HKLM:\$key", "HKCU:\$($key.Replace('Software\','Software\WOW6432Node\'))",
    (Join-Path ([Environment]::GetFolderPath('Programs')) 'LocalMind.lnk'),
    (Join-Path ([Environment]::GetFolderPath('Desktop')) 'LocalMind.lnk'))
foreach ($item in $protected) {
    if (Test-Path -LiteralPath $item) { throw "Existing installation or shortcut found. Use a clean test account." }
}
$test = Join-Path ([IO.Path]::GetTempPath()) ('lm-setup-' + [Guid]::NewGuid().ToString('N'))
$app = Join-Path $test 'program'
New-Item -ItemType Directory -Path $test | Out-Null
$previous = @{}
foreach ($name in ('LOCALAPPDATA','QT_QPA_PLATFORM','HF_HUB_OFFLINE','PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','LM_TEST_LIBRARY')) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
function Run-Checked($exe, $arguments) {
    $process = Start-Process -FilePath $exe -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru
    if ($process.ExitCode -ne 0) { throw "$exe exited with $($process.ExitCode)" }
}
try {
    Run-Checked $installerPath "/VERYSILENT /CURRENTUSER /NOICONS /NOCLOSEAPPLICATIONS /NORESTART /SUPPRESSMSGBOXES /DIR=`"$app`" /LOG=`"$test\install.log`""
    $launcher = Join-Path $app 'LocalMind.exe'
    $packagedIcon = Join-Path $app 'runtime\Lib\site-packages\localmind\desktop\assets\localmind.ico'
    $sourceIcon = Join-Path $PSScriptRoot '..\src\localmind\desktop\assets\localmind.ico'
    if ((Get-FileHash $packagedIcon).Hash -ne (Get-FileHash $sourceIcon).Hash) { throw 'Unexpected installed icon' }
    $env:LOCALAPPDATA = Join-Path $test 'profile'
    $env:QT_QPA_PLATFORM = 'offscreen'
    $env:HF_HUB_OFFLINE = '1'
    $env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
    $env:LM_TEST_LIBRARY = Join-Path $test 'library'
    Run-Checked $launcher '--smoke-test'
    & "$app\runtime\python.exe" -B -c "import os; from localmind.desktop.onboarding import create_library; create_library(os.environ['LM_TEST_LIBRARY'], {'smoke_marker':'preserved'}).close()"
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the test library' }
    $database = Join-Path $env:LM_TEST_LIBRARY 'localmind.db'
    $before = (Get-FileHash $database).Hash
} finally {
    foreach ($name in $previous.Keys) { [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process') }
    $uninstaller = Join-Path $app 'unins000.exe'
    if (Test-Path -LiteralPath $uninstaller) {
        Run-Checked $uninstaller "/VERYSILENT /NORESTART /SUPPRESSMSGBOXES /LOG=`"$test\uninstall.log`""
    }
}
if ((Test-Path -LiteralPath $launcher) -or (Get-FileHash $database).Hash -ne $before) { throw 'Uninstall check failed' }
foreach ($item in $protected) {
    if (Test-Path -LiteralPath $item) { throw "Installer left a registration or shortcut: $item" }
}
Write-Output "Installed and launched the packaged app. Uninstall removed the program, leaving the test library intact. Logs: $test"
