@echo off
cd /d "%~dp0"
build\SpikingRenderer.exe view --dir docs/results/dynamic/32 --debug context --time 0 --width 1440 --height 900 --zoom 1.05 %*
if errorlevel 1 pause
