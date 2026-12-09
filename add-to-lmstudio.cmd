@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0add-to-lmstudio.ps1"
if not "%1"=="nopause" pause
