@echo off
setlocal
pushd "%~dp0.."

set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%SystemRoot%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
if not exist "%CSC%" (
    echo [ERROR] .NET Framework csc.exe not found.
    popd
    exit /b 1
)

"%CSC%" /nologo /target:winexe /optimize+ /codepage:65001 /win32icon:desktop\app.ico /r:System.Windows.Forms.dll /out:MiniMindLab.exe desktop\MiniMindLab.cs
if errorlevel 1 (
    echo [ERROR] Build failed.
    popd
    exit /b 1
)

echo [OK] Built MiniMindLab.exe
popd
exit /b 0
