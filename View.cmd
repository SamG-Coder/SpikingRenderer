@echo off
cd /d "%~dp0"
build\SpikingRenderer.exe view --angle 126 --zoom 0.95 --exposure 0.78 --color tensor %*
if errorlevel 1 pause
