@echo off
rem Double-click to open DELTA Simulator and DELTA Home (simulation/delta_desktop.sh in WSL).
rem Runs from this file's own folder, in your default WSL distribution, wherever the repository is.
wsl --cd "%~dp0" --exec bash -lc "bash ./delta_desktop.sh"
