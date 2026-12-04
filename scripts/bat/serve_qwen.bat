@echo off
cd /d d:\CodingTrash\ESP32-AI-01
title Qwen3.5-2B - local chat API (OpenAI-compatible)

echo ============================================
echo  Qwen3.5-2B  local chat API + web page
echo  real multi-turn dialogue, runs on GPU
echo  phone / tablet / other PC: open the URL
echo  printed below (same WiFi)
echo ============================================
echo.

rem CUDA_MODULE_LOADING=LAZY is also set inside the script itself
rem (driver 531.97 + torch cu126 quirk); kept here for parity with serve_ai.bat.
set CUDA_MODULE_LOADING=LAZY

.venv\Scripts\python.exe scripts\serve_qwen.py --port 8000

echo.
echo server stopped
pause
