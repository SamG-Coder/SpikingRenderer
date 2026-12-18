@echo off
cd /d "%~dp0"
build\SpikingRenderer.exe view --dir out/hierarchy --allocation bits --width 1500 --height 620 --color tensor --angle 126 --zoom 0.82 --exposure 0.84 %*
if errorlevel 1 pause
