@echo off
cd /d "%~dp0"
build\SpikingRenderer.exe view --dir out/adaptive --allocation spatial8 --color tensor --width 1500 --height 600 --angle 126 --zoom 0.95 --exposure 0.82 %*
if errorlevel 1 pause
