@echo off
cd /d "%~dp0"
build\SpikingRenderer.exe view --dir docs/results/debug/32 --debug flow --time 0 --width 1600 --height 990 --zoom 0.9 %*
if errorlevel 1 pause
