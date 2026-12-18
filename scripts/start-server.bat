@echo off
rem Starts llama-server with the settings shared by every quantization.
rem Usage: start-server.bat <model file in models\> <model name for the API>
setlocal

set "ROOT=%~dp0.."
set "SERVER=%ROOT%\llama.cpp\llama-server.exe"
set "MODEL=%ROOT%\models\%~1"

rem Total context is shared by the slots: 16384 / 4 = 4096 tokens per caller.
set "SLOTS=4"
set "CONTEXT=16384"
set "PORT=8080"

if "%~2"=="" echo Run serve-q8.bat, serve-q4.bat or serve-q3.bat instead. & exit /b 1
if not exist "%SERVER%" echo Not found: "%SERVER%" & exit /b 1
if not exist "%MODEL%" echo Not found: "%MODEL%" & exit /b 1

rem --gpu-layers all : put every layer in VRAM
rem --fit off        : use these settings as written, never auto-adjust them to fit VRAM
rem --metrics        : expose counters at /metrics
"%SERVER%" --model "%MODEL%" --alias %~2 --gpu-layers all --fit off --ctx-size %CONTEXT% --parallel %SLOTS% --host 127.0.0.1 --port %PORT% --metrics
