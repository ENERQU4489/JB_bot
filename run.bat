@echo off
title Discord AI Jailbreak Benchmark Bot
cd /d "%~dp0"

echo ========================================================
echo        DISCORD AI JAILBREAK BENCHMARK BOT
echo ========================================================
echo.

if not exist ".env" (
    echo [!] .env file not found! Copying .env.example to .env ...
    copy .env.example .env
    echo [!] Please edit .env with your DISCORD_BOT_TOKEN and API keys!
    notepad .env
    pause
    exit /b
)

echo [*] Activating Python virtual environment...
call venv\Scripts\activate.bat

echo [*] Starting Discord Bot...
python bot.py

pause
