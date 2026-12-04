@echo off
cd /d d:\CodingTrash\ESP32-AI-01
title PLE TinyLM - OpenAI-compatible API

echo ============================================
echo  PLE TinyLM  local API + web page
echo  phone / tablet / other PC: open the URL
echo  printed below (same WiFi)
echo ============================================
echo.

rem Required on driver 531.97 + torch cu126: EAGER module loading fails with
rem cudaErrorDevicesUnavailable (46) and poisons the context. LAZY loads the
rem sm_89 SASS on demand and works. Removable after a driver upgrade.
set CUDA_MODULE_LOADING=LAZY

.venv\Scripts\python.exe scripts\serve_openai.py --port 8000

echo.
echo server stopped
pause
