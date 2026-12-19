@echo off
title 区域曝光工具 - 安装
echo ==========================================
echo   区域曝光工具 - 一键安装（只需要做一次）
echo ==========================================
echo.

set PY=py
%PY% --version >nul 2>nul || set PY=python
%PY% --version >nul 2>nul || goto nopython

echo 当前 Python：
%PY% --version
echo.
echo 注意：AI 识别组件要求 Python 3.10 ~ 3.12。
echo       如果是 3.13 或更高，装 AI 组件大概率失败，请先装 3.12。
echo.

echo [1/2] 安装基础组件（步骤 1 只需要这些）……
%PY% -m pip install --upgrade pillow numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
  echo 镜像源没成功，换官方源再试一次……
  %PY% -m pip install --upgrade pillow numpy
)
if errorlevel 1 goto fail

echo.
echo [2/2] 安装 AI 识别组件（步骤 2 / 3 需要，约 300~600MB，请耐心等）……
%PY% -m pip install torch transformers -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
  echo 镜像源里没找到匹配的安装包，换官方源再试一次（会慢一些）……
  %PY% -m pip install torch transformers
)
if errorlevel 1 goto fail_ai

echo.
echo 全部安装完成！现在可以双击「2_运行.bat」了。
echo 提示：界面右上角显示「AI 已就绪」说明装好了。
pause
exit /b

:nopython
echo 没有找到 Python。
echo 请先安装 Python 3.12：https://www.python.org/downloads/
echo 安装时务必勾选最下面的 "Add python.exe to PATH"，装完重新双击本文件。
pause
exit /b

:fail
echo.
echo 基础组件安装失败，请把上面的红色报错截图发给我。
pause
exit /b

:fail_ai
echo.
echo AI 组件安装失败。
echo   1) 先把上面最后几行报错截图；
echo   2) 如果是 Python 3.13 及以上，请改装 3.12 再双击本文件；
echo   3) 步骤 1（区域分布）不依赖 AI，现在就能用。
echo 也可以在界面里点「安装 AI 组件」重试（有实时日志）。
pause
exit /b
