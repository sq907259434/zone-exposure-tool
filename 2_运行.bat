@echo off
title 区域曝光工具（关掉此窗口即停止）
cd /d "%~dp0"

set PY=py
%PY% --version >nul 2>nul || set PY=python
%PY% --version >nul 2>nul || (
  echo 没有找到 Python，请先双击「1_安装.bat」。
  pause
  exit /b
)

echo 正在启动，浏览器会自动打开界面……
echo 如果没自动打开，把下面显示的地址复制到浏览器里。
echo 关闭这个黑色窗口就会停止服务。
echo.
%PY% app.py
if errorlevel 1 (
  echo.
  echo 启动失败，请把上面的文字截图发给我。
  pause
)
