@echo off
title Vellum Launcher
echo [VELLUM] Initializing Systems...

:: 1. Launch Backend (New Window)
start "Vellum Backend" cmd /k "cd backend && venv\Scripts\activate && python main.py --mock"

:: 2. Launch Frontend (New Window)
start "Vellum Frontend" cmd /k "cd frontend && npm run dev"

echo [VELLUM] Systems Online.