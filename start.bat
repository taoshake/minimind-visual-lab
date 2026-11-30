@rem 用本机 Python 启动学习实验室，等服务就绪后打开浏览器。
@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "LAB_PYTHON="
set "LAB_PY_ARGS="
call :try_python "%LOCALAPPDATA%\Python\bin\python.exe"
call :try_python "py.exe" "-3"
call :try_python "python.exe"
call :try_python "python3.exe"
if not defined LAB_PYTHON (
    echo 找不到 Python 3。双击本文件旁的 index.html 即可打开实验室。
    goto :failed
)

rem 先检查固定端口，避免将浏览器打开到另一个已运行的服务。
"%LAB_PYTHON%" %LAB_PY_ARGS% -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1); s.bind(('127.0.0.1', 8765)); s.close()" >nul 2>&1
if errorlevel 1 (
    echo 无法使用本机端口 8765。可以双击 index.html，或关闭占用端口的程序后重试。
    goto :failed
)

echo 正在打开 http://127.0.0.1:8765/index.html
echo 在这个窗口按 Ctrl+C 即可停止本地服务。
rem 浏览器使用系统默认程序。等到端口接受连接后再打开，避免首次访问过早。
start "" /b "%LAB_PYTHON%" %LAB_PY_ARGS% -c "import socket,time,webbrowser; ready=any((time.sleep(0.1) or socket.socket().connect_ex(('127.0.0.1', 8765)) == 0) for _ in range(50)); ready and webbrowser.open('http://127.0.0.1:8765/index.html')"
"%LAB_PYTHON%" %LAB_PY_ARGS% -m http.server 8765 --bind 127.0.0.1
if errorlevel 1 goto :failed
popd
exit /b 0

:try_python
if defined LAB_PYTHON exit /b 0
"%~1" %~2 -c "import sys; sys.exit(sys.version_info[0] != 3)" >nul 2>&1
if errorlevel 1 exit /b 0
set "LAB_PYTHON=%~1"
set "LAB_PY_ARGS=%~2"
exit /b 0

:failed
popd
pause
exit /b 1
