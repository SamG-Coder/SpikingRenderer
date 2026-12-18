@echo off
cd /d "%~dp0"
build\SpikingRenderer.exe view --dir out/dual --compare 1 --width 1440 --height 560 --color tensor --angle 126 --zoom 0.9 --exposure 0.72 %*
if errorlevel 1 pause
